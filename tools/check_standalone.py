"""Recheck the 17 MW, t=6 s, 26-face standalone diagnostic (17 active faces)."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from check_qualikiz import PROGRAM, REFERENCE, TOOLS, VENDOR, WORK, engines, executable, require_mpi
from verify import ROOT, digest, require, verify_manifest

COLD = ROOT / "provenance/standalone17"
REPORT = WORK / "qlk_gridfinal17/results/full17/stock/6/audit.json"
CHANNELS = ("efi_GB", "efe_GB", "pfe_GB")


def fingerprint(values):
    import hashlib
    encoded = json.dumps(values, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def replay_index():
    import csv
    path = REFERENCE / "deliverables/diagnostics/independent_flux_reviews/replay_comparison.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    records = {(int(r["MW"]), int(r["time_s"])): r for r in rows}
    require(len(rows) == 287 and set(records) == {(p, t) for p in range(17, 24) for t in range(0, 81, 2)},
            "Missing or repeated independent scan record")
    return records


def read_flux(path):
    columns = []
    for name in CHANNELS:
        z = np.loadtxt(path / f"{name}.dat")
        require(z.shape == ((26, 2) if name == "efi_GB" else (26,)), f"Wrong shape: {name}")
        columns.append(z[:, 0] if name == "efi_GB" else z)
    return np.stack(columns)


def checks(rebuilt=None):
    meta = json.loads(REPORT.read_bytes())
    require(meta["time_s"] == 6.0 and meta["source_input"] == 901, "Unexpected spectrum")
    require(digest(VENDOR / "bin" / PROGRAM) == meta["standalone_binary_sha256"], "Changed original binary")
    scan = json.loads((COLD / "parameters.json").read_bytes())["scan_dict"]
    rho = np.asarray(scan["rho"])
    keep = (rho > .25) & (rho <= .95)
    require(len(scan) == 20 and rho.shape == (26,) and keep.sum() == 17, "Unexpected scan shape")
    with np.load(REFERENCE / "deliverables/17MW/physical_fluxes.npz", allow_pickle=False) as z:
        t, = np.flatnonzero(z["half_t_s"] == 6)
        require(z["half_spectrum_id"][t] == 901, "Wrong frame")
        np.testing.assert_array_equal(z["rho_face"], rho[keep])
        reference = z["half_flux_GB"][t]
    # The original digests include the impurity ion column, which is present
    # in the standalone files but absent from the reduced trajectory archive.
    row = replay_index()[17, 6]
    require(row["source"] == "901" and fingerprint(scan) == row["input_sha256"], "Changed standalone inputs")
    full = {k: np.loadtxt(COLD / f"{k}.dat")[keep].tolist() for k in CHANNELS}
    require(fingerprint(full) == row["independent_flux_sha256"], "Changed standalone flux")
    full["efe_GB"] = reference[1].tolist()
    require(fingerprint(full) == row["saved_flux_sha256"], "Cannot recover original coupled flux digest")
    original = read_flux(COLD)[:, keep]
    delta = np.abs(original-reference)
    np.testing.assert_array_equal(delta.max(axis=1), [meta["max_absolute_difference_GB"][k] for k in CHANNELS])
    chan, idx = np.nonzero(delta)
    require(len(chan) == 1 and chan[0] == 1 and not meta["all_identical"], "Recorded discrepancy changed")
    i = idx.item()
    report = {"input_channels": len(scan), "faces": len(rho), "active": int(keep.sum()),
              "changed_channel": CHANNELS[chan[0]], "rho": float(rho[keep][i]),
              "original": float(reference[1, i]), "standalone": float(original[1, i]),
              "absolute_delta": float(delta[1, i]), "relative_percent": float(100*delta[1, i]/abs(reference[1, i]))}
    if rebuilt is not None:
        fresh = rebuilt[:, keep]
        require(np.isfinite(fresh).all(), "Non-finite output")
        for key, target in (("standalone", original), ("coupled", reference)):
            report[f"fresh_max_abs_delta_vs_{key}"] = dict(zip(CHANNELS, np.abs(fresh-target).max(axis=1).tolist()))
    return report


def run(out, build, cores):
    require_mpi(cores)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(TOOLS))
    from qualikiz_tools.qualikiz_io.inputfiles import QuaLiKizPlan
    from qualikiz_tools.qualikiz_io.qualikizrun import QuaLiKizRun
    plan = QuaLiKizPlan.from_json(str(COLD / "parameters.json"))
    require(plan["xpoint_base"]["meta"]["simple_mpi_only"], "Expected the standalone MPI plan")
    out = out.resolve()
    require(not out.exists() and not out.is_relative_to(ROOT / "coursework"), "Choose a fresh directory")
    out.mkdir(parents=True)
    binary, _ = engines(build)
    with TemporaryDirectory(dir=out) as parent:
        root = Path(parent)
        path = executable(binary, root / "QuaLiKiz")
        case = QuaLiKizRun(parent_dir=parent, binaryrelpath=str(path),
                           name="scan", qualikiz_plan=plan, verbose=False)
        case.prepare()
        case.generate_input()
        folder = root / "scan"
        with (out / "standalone.log").open("xb") as stream:
            subprocess.run(["mpirun", "--bind-to", "none", "-np", str(cores), str(path)], check=True,
                           cwd=folder, timeout=480, stdout=stream, stderr=subprocess.STDOUT)
        values = read_flux(folder / "output")
        for channel in CHANNELS:
            name = channel + ".dat"
            (out / name).write_bytes((folder / "output" / name).read_bytes())
    result = checks(values)
    result.update(mpi_ranks=cores, binary_sha256=digest(binary), input_sha256=digest(COLD / "parameters.json"))
    (out / "comparison.json").write_text(json.dumps(result, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, metavar="OUT", help="Run a new standalone calculation on Linux")
    parser.add_argument("--build", type=Path, default=Path("reproduced/build"))
    parser.add_argument("--cores", type=int, default=2)
    args = parser.parse_args()
    verify_manifest()
    summary = run(args.run, args.build, args.cores) if args.run else checks()
    print(json.dumps(summary, allow_nan=False, indent=2))
