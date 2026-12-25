"""Load the early TORAX 2.0.0 20 MW smoke example with this checkout's inputs.

Without --output, only parse the case and construct the TORAX configuration.
No training or QuaLiKiz calculations take place in this example.
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read_case():
    case = json.loads((HERE / "iter_rampup.json").read_text(encoding="utf-8"))
    model = case["transport"]["core_transport_models"]["qlknn"]
    if model["model_path"] != "inputs/qlknn10d":
        raise ValueError("Expected the original QLKNN10D inputs")
    geometry = case["geometry"]
    if geometry["geometry_file"] != "iterhybrid.mat2cols":
        raise ValueError("Expected the ITER hybrid CHEASE geometry")
    model["model_path"] = str(ROOT / model["model_path"])
    geometry["geometry_directory"] = str(ROOT / "inputs" / "geometry")
    for row in (ROOT / "provenance" / "inputs.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = row.split(maxsplit=1)
        file = (ROOT / name).resolve()
        if not file.is_relative_to(ROOT / "inputs") or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input file failed verification: {name}")
    return case


FIELDS = ("T_i", "T_e", "n_e", "psi", "chi_turb_i")
COORDS = ("time", "rho_norm", "rho_face_norm")


def compare_profiles(actual):
    """Compare total transport on the faces and all four fields on the saved grid."""
    import numpy as np

    if set(actual) != set(COORDS + FIELDS):
        raise ValueError("Expected the time, two radial coordinates and five profile arrays")
    with np.load(HERE / "iter_rampup_cpu.npz", allow_pickle=False) as benchmark:
        for key in COORDS:
            np.testing.assert_allclose(actual[key], benchmark[key], atol=1e-14, rtol=0)
        for key in FIELDS:
            np.testing.assert_equal(actual[key].shape, benchmark[key].shape)
            np.testing.assert_allclose(actual[key], benchmark[key], rtol=1e-7, atol=1e-9,
                                       equal_nan=False, err_msg=key)
    return sum(actual[k].size for k in FIELDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Simulate and save profiles to a new directory")
    parser.add_argument("--check", action="store_true", help="Compare the saved profiles to the Linux CPU run")
    options = parser.parse_args()
    if options.check and options.output is None:
        parser.error("--check requires --output DIR")
    data = read_case()
    import torax

    if torax.__version__ != "2.0.0":
        raise RuntimeError(f"Expected TORAX 2.0.0, found {torax.__version__}")
    config = torax.ToraxConfig.from_dict(data)
    print("Loaded early ITER case, 25 cells, 20 MW, 80 s. No training.")
    if options.output is None:
        return

    import numpy as np
    import xarray as xr

    dest = options.output.resolve()
    if dest.is_relative_to(ROOT / "coursework"):
        raise ValueError("Choose a new directory outside the archive")
    dest.mkdir(parents=True, exist_ok=False)
    history = torax.run_simulation(config, progress_bar=False, log_timestep_info=False)
    if history.sim_error != torax.SimError.NO_ERROR:
        raise RuntimeError(f"TORAX reported {history.sim_error}")
    tree = history.simulation_output_to_xr()
    times = np.asarray(tree.coords["time"])
    if not (len(times) > 1 and np.isclose(times[0], 0) and np.isclose(times[-1], 80)
            and np.all(np.diff(times) > 0)):
        raise ValueError("Incomplete simulation or non-increasing time")
    required = set(FIELDS)
    for node in tree.subtree:
        for key in set(node.data_vars).intersection(required):
            if not np.isfinite(node[key].values).all():
                raise ValueError(f"Nonfinite {key}")
            required.remove(key)
    if required:
        raise ValueError(f"Missing fields: {sorted(required)}")
    # Some TORAX metadata is a NumPy Unicode scalar. h5py has no direct
    # mapping for dtype '<U1'. Convert attribute strings, never the fields.
    for node in tree.subtree:
        for owner in (node, *node.variables.values()):
            for name, value in list(owner.attrs.items()):
                if isinstance(value, (np.str_, np.ndarray)) and value.dtype.kind == "U":
                    owner.attrs[name] = value.tolist()
    target = dest / "iter_rampup_qlknn10d.nc"
    tree.to_netcdf(target, engine="netcdf4")
    with xr.open_datatree(target, engine="h5netcdf") as saved:
        np.testing.assert_array_equal(saved.coords["time"], times)
        for node in tree.subtree:
            for key in node.data_vars:
                np.testing.assert_array_equal(saved[node.path][key].values, node[key].values, err_msg=key)
        if options.check:
            current = {k: saved.coords[k].values for k in COORDS}
            current.update({k: saved["profiles"][k].values for k in FIELDS})
            n = compare_profiles(current)
            print(f"Matched {n:,} Linux CPU profile values over {len(times)} frames")
    print(f"Wrote {len(times)} times to {target}")


if __name__ == "__main__":
    main()
