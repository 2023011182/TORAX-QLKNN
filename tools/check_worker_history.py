"""Compare three evaluation orders at the same 20 MW QuaLiKiz input.

Run with no arguments to inspect the archived live runs. To repeat the
spectrum experiment, supply --build and a new output directory via --run.
"""
import argparse
import atexit
from copy import deepcopy
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory

import numpy as np

from check_qualikiz import require_mpi
from check_scans import INPUTS
from recheck_fluxes import CHANNELS, DELIVERY, get_plan_builder
from replay_reference import FIELDS, prepare_driver
from run_stage import isolated_torax
from verify import ROOT, digest, require, verify_manifest

HOME = ROOT / "provenance/reference/live20"
SOURCE = DELIVERY / "20MW"
SEQUENCES = {"full": (0, 1, 2, 3, 4), "restart": (0, 3, 4), "fresh": (4,)}
NAMES = list(SEQUENCES)


def read_control():
    with np.load(HOME / "worker_history.npz", allow_pickle=False) as f:
        record = {name: f[name] for name in f.files}
    np.testing.assert_array_equal(record["names"], INPUTS)
    np.testing.assert_array_equal(record["channels"], CHANNELS)
    idx = list(SEQUENCES["restart"])
    require(record["inputs"].shape == (5, 20, 17) and record["flux"].shape == (5, 3, 17),
            "Bad inputs or flux channels")
    for k, value in record.items():
        if value.dtype.kind != "U":
            require(np.isfinite(value).all(), f"Nonfinite {k}")
    np.testing.assert_array_equal(record["inputs"][idx], record["restart_inputs"])
    np.testing.assert_array_equal(record["flux"][idx[:2]], record["restart_flux"][:2])
    diff = record["flux"][4] - record["restart_flux"][2]
    faces = np.flatnonzero(np.any(diff != 0, axis=0))
    np.testing.assert_array_equal(faces, [1])
    rho = record["inputs"][4, INPUTS.index("rho"), 1]
    np.testing.assert_allclose(rho, 0.32, rtol=0, atol=1e-15)
    with np.load(SOURCE / "coarse_all_steps.npz", allow_pickle=False) as ref:
        np.testing.assert_array_equal(record["t_s"], ref["t_s"][:8])
        for k in FIELDS:
            np.testing.assert_array_equal(record[k], ref[k][:8])
            np.testing.assert_array_equal(record["restart_" + k][:5], ref[k][:5])
    relative = {}
    for k in FIELDS:
        x = record[k][5]
        relative[k] = float(np.linalg.norm(record["restart_" + k][5]-x)/np.linalg.norm(x))
    require(relative["T_i_keV"] > 1e-7, "Unexpected persistent-worker control")
    summary = {"exact_continuous_steps": 7, "time_s": float(record["t_s"][4]), "rho": float(rho),
               "max_abs_flux_GB_delta": dict(zip(CHANNELS, np.max(abs(diff), axis=1).tolist())),
               "relative_l2_at_step_5": relative}
    return record, summary


def check_probe(folder):
    ctrl, result = read_control()
    info = json.loads((folder / "order.json").read_bytes())
    require(info["sequences"] == {n: list(v) for n, v in SEQUENCES.items()}
            and info["source_sha256"] == digest(HOME / "worker_history.npz")
            and info["result_sha256"] == digest(folder / "flux.npz"), "Incorrect input order or results")
    files = info["input_hashes"]
    require(set(files) == set(NAMES) and files["full"] and
            all(files[n] == files["full"] for n in NAMES), "Different final input binaries")
    with np.load(folder / "flux.npz", allow_pickle=False) as f:
        require(set(f.files) == set(NAMES), "Incorrect runs")
        for name in NAMES:
            require(f[name].shape == (len(SEQUENCES[name]), 3, 17) and np.isfinite(f[name]).all(),
                    "Incomplete recalculation")
        result["binary_input_files"] = len(files["full"])
        result["exact_control"] = {"full": np.array_equal(f["full"], ctrl["flux"]),
                                   "restart": np.array_equal(f["restart"], ctrl["restart_flux"])}
        result["max_abs_vs_full"] = {n: np.max(abs(f[n][-1] - f["full"][-1]), axis=1).tolist()
                                     for n in ("restart", "fresh")}
    return result


def execute(args):
    require_mpi(args.cores)
    require(not sys.flags.optimize and args.build is not None, "Provide a build and run without -O")
    verify_manifest()
    ctrl, _ = read_control()
    out = args.run.resolve()
    require(not out.is_relative_to(ROOT) and not ROOT.is_relative_to(out), "Use a new external directory")
    out.mkdir(parents=True)
    args.power = 20
    args.recorded_flux = args.recorded_transport = args.use_archived = False
    histories, hashes = {}, {}
    with TemporaryDirectory(dir=out) as tmp, isolated_torax(out, trainable=False):
        conf = prepare_driver(Path(tmp), args, SOURCE)
        driver = digest(Path(tmp) / "qlk_reference/src/qlk_repeat")
        import advance_series as engine
        builder = get_plan_builder(engine, conf)
        with (SOURCE / "torax_states_2s.pkl").open("rb") as f:
            base = builder(pickle.load(f)["states"][0])
        require(set(base["scan_dict"]) == set(INPUTS), "Wrong physical input set")
        for name, indices in SEQUENCES.items():
            worker = engine.Worker(args.cores)
            spectra = []
            try:
                for i in indices:
                    plan = deepcopy(base)
                    for j, key in enumerate(INPUTS):
                        plan["scan_dict"][key] = ctrl["inputs"][i, j].copy()
                    y = worker.evaluate(plan, maxruns=1)
                    require(worker.mode == 1, "Expected a full contour search")
                    spectra.append(np.stack([y["efi_GB"][:, 0], y["efe_GB"], y["pfe_GB"]]))
                histories[name] = np.stack(spectra)
                hashes[name] = {p.name: digest(p) for p in sorted((worker.root / "input").glob("*.bin"))}
                require(len(hashes[name]) >= 20, "Missing binary input files")
                print(f"Evaluated {name} in order {indices}", flush=True)
            finally:
                atexit.unregister(worker.close)
                worker.close()
    np.savez_compressed(out / "flux.npz", **histories)
    info = {"cores": args.cores, "driver_sha256": driver, "sequences": SEQUENCES,
            "source_sha256": digest(HOME / "worker_history.npz"), "result_sha256": digest(out / "flux.npz"),
            "input_hashes": hashes}
    with (out / "order.json").open("x", encoding="utf-8") as f:
        json.dump(info, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cores", type=int, default=2)
    parser.add_argument("--build", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run", type=Path)
    group.add_argument("--check", type=Path)
    options = parser.parse_args()
    if options.run:
        execute(options)
    folder = options.run or options.check
    print(json.dumps(check_probe(folder) if folder else read_control()[1], indent=2, allow_nan=False))
