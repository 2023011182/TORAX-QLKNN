"""Export additional spectral evaluations from a boundary diagnostic run.

The file contains four new local flux evaluations, never reference profiles.
The simulation's original exported coefficients and fluxes remain unchanged.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from verify import ROOT, digest, require

CHECK = ROOT / "inputs/diagnostics/22MW_fine.json"
FIELDS = ("efi_GB_main_ion", "efe_GB", "pfe_GB")
PROFILE = "Recomputed boundary spectra, not original run outputs. No profile data."


def extract(run, target):
    run, target = run.resolve(), target.resolve()
    require(not target.exists() and not target.is_relative_to(ROOT / "coursework"), "New destination needed")
    meta = json.loads((run / "comparison.json").read_bytes())
    require(meta["driver_sha256"] and meta["live_boundaries"], "Use a live boundary diagnostic")
    nodes = meta["live_boundaries"]
    home = run / "qlk_reference"
    require(digest(home / "src/qlk_repeat") == meta["driver_sha256"], "MPI driver changed")
    outputs = home / "results" / f"full{meta['power_MW']}"
    scans = sorted(outputs.glob("call*.npz"))
    require(len(scans) == len(nodes), "Missing or repeated MPI scans")
    values, rho = [], None
    for i, file in enumerate(scans, 1):
        require(file.name == f"call{i:05d}.npz", "Unexpected spectrum order")
        with np.load(file, allow_pickle=False) as z:
            require(int(z["mode"]) == 1, "Expected full contour")
            mask = (z["rho"] > 0.25) & (z["rho"] <= 0.95)
            if rho is None:
                rho = z["rho"][mask]
            np.testing.assert_array_equal(rho, z["rho"][mask])
            trace = np.stack([z["efi_GB"][:, 0], z["efe_GB"], z["pfe_GB"]])[:, mask]
            require(trace.shape == (3, 17) and np.isfinite(trace).all(), f"Invalid fluxes at {i}")
            values.append(trace.tolist())
    output = {"description": PROFILE, "channels": list(FIELDS), "source": "TORAX 2.0.0 + QuaLiKiz 2.8.7",
              "power_MW": meta["power_MW"], "grid": meta["grid"], "boundaries": nodes,
              "input_grid_sha256": meta["input_grid_sha256"], "driver_sha256": meta["driver_sha256"],
              "rho_face": rho.tolist(), "flux_GB": values}
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print("Exported", len(nodes), "boundary scans at", target, digest(target))


def read_check(path, grid, nodes):
    if path.resolve() == CHECK.resolve():
        require(digest(path) == "264687e634ce1daacec60f12881382e77856506b73797d8acf0ee4bcf5c71320",
                "The distributed boundary diagnostic changed")
    row = json.loads(path.read_bytes())
    require(row["description"] == PROFILE and row["boundaries"] == nodes and list(FIELDS) == row["channels"],
            "Unexpected boundary scan order or channels")
    require(row["input_grid_sha256"] == digest(grid), "Different reference grid")
    rho, flux = np.asarray(row["rho_face"]), np.asarray(row["flux_GB"])
    require(rho.shape == (17,) and np.isfinite(rho).all() and np.all(np.diff(rho) > 0), "Invalid radial grid")
    require(flux.shape == (len(nodes), 3, 17) and np.isfinite(flux).all(), "Invalid flux inputs")
    return np.array([r["time_s"] for r in nodes]), rho, flux


def compare_check():
    from recorded_transport import paired_boundaries
    case = ROOT / "coursework/qlk_reference/deliverables/22MW"
    source = case / "fine_all_steps.npz"
    with np.load(source, allow_pickle=False) as z:
        nodes = paired_boundaries(case, "fine", z["t_s"])
    times, rho, flux = read_check(CHECK, source, nodes)
    require(len(times) == 4, "Expected four extra spectra")
    with np.load(case / "physical_fluxes.npz", allow_pickle=False) as z:
        indices = np.searchsorted(z["half_t_s"], times)
        np.testing.assert_array_equal(times, z["half_t_s"][indices])
        np.testing.assert_array_equal(rho, z["rho_face"])
        earlier = z["half_flux_GB"][indices]
    return {"file_sha256": digest(CHECK), "times_s": times.tolist(), "channels": list(FIELDS),
            "description": PROFILE, "max_abs_delta_GB_per_time_and_channel":
            np.abs(flux - earlier).max(axis=2).tolist()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", nargs=2, type=Path, metavar=("RUN", "JSON"), help="Write recalculated fluxes")
    args = p.parse_args()
    if args.export:
        extract(*args.export)
    else:
        print(json.dumps(compare_check(), indent=2, allow_nan=False))
