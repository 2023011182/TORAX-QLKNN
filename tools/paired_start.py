"""Repeat the first 2 milliseconds in the original coarse/fine call order.

Only the accepted times and invocation indices determine the schedule.
State and flux targets are accessed for comparison after integration.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from check_qualikiz import require_mpi
from check_replays import FIELDS, LIMIT, archive
from check_scans import INPUTS
from replay_reference import prepare_driver, snapshot
from run_stage import isolated_torax
from verify import ROOT, digest, require, verify_manifest

GRIDS = {"coarse": "base", "fine": "half"}
DEFAULT = ROOT / "provenance/reference/start"
BUNDLED = (17, 20)  # Optional paired starts only. All powers have separate-grid starts.


def schedule(power):
    """Identify each call by its original spectrum ID, with shared t=0."""
    plan = {}
    flux = archive(power, "fine").parent / "physical_fluxes.npz"
    with np.load(flux, allow_pickle=False) as z:
        for grid, label in GRIDS.items():
            with np.load(archive(power, grid), allow_pickle=False) as g:
                t = g["t_s"]
            end = np.searchsorted(t, .002)
            require(end == (5 if grid == "coarse" else 10) and t[end] == .002, "Unexpected start grid")
            np.testing.assert_array_equal(t[:end+1], z[label + "_t_s"][:end+1])
            ids = z[label + "_spectrum_id"][:end+1]
            require(ids[0] == 1 and np.all(np.diff(ids) > 0), "Expected shared initial spectrum")
            for j, code in enumerate(ids[1:], start=1):
                plan[int(code)] = (grid, j, float(t[j]))
    require(sorted(plan) == list(range(2, 17)), "Cannot infer an unbroken call sequence")
    return [plan[i] for i in sorted(plan)]


def integrate(args, out):
    from absl import flags
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["paired_start"])
    order = schedule(args.power)
    case = archive(args.power, "fine").parent
    args.recorded_flux = args.recorded_transport = args.use_archived = False
    with isolated_torax(out, trainable=False):
        config = prepare_driver(out, args, case)
        import advance_series as engine
        engine.root.mkdir()
        rg = engine.rg
        rg.jax.config.update("jax_disable_jit", False)
        rg.jax.config.update("jax_enable_x64", True)
        rg.qtm.QualikizTransportModel._run_qualikiz = engine.alg.realflux
        worker = engine.p.w = engine.Worker(args.cores)
        try:
            initial, post, step = rg.prepare_simulation(rg.torax.ToraxConfig.from_dict(config))
            engine.step = step
            engine.fn = rg.jax.jit(lambda x, y, h: step(x, y, max_dt=h))
            current = {g: rg.jax.device_get((initial, post, None, None)) for g in GRIDS}
            values = {g: [snapshot(initial)] for g in GRIDS}
            residual = []
            for seq, (grid, index, time) in enumerate(order, 2):
                require(index == len(values[grid]), "Non-sequential solver step")
                new = engine.one(current[grid], time, grid, "paired_start")
                require(worker.mode == 1 and worker.count == seq and float(new[0].t) == time,
                        "Expected one new full-contour evaluation in recorded order")
                current[grid] = rg.jax.device_get(new)
                values[grid].append(snapshot(new[0]))
                residual.append(max(new[3]["res"]))
                print(f"Spectrum {seq}/16, {grid} step {index} at {time:g} s", flush=True)
        finally:
            worker.close()
    inputs, spectra = [], []
    for seq in range(1, 17):
        with np.load(engine.root / f"call{seq:05}.npz", allow_pickle=False) as z:
            active = (z["rho"] > .25) & (z["rho"] <= .95)
            require(int(z["mode"]) == 1 and active.sum() == 17, "Invalid MPI output")
            inputs.append(np.stack([z[k][active] for k in INPUTS]))
            spectra.append(np.stack([z["efi_GB"][active, 0], z["efe_GB"][active], z["pfe_GB"][active]]))
    raw = {"power": args.power, "cores": args.cores, "driver": digest(out / "qlk_reference/src/qlk_repeat"),
           "residual": residual, "branch": [r[0] for r in order], "step": [r[1] for r in order],
           "time": [r[2] for r in order], "inputs": np.stack(inputs), "flux": np.stack(spectra)}
    for g in GRIDS:
        raw.update({g + "_" + k: np.stack(v) for k, v in zip(FIELDS, zip(*values[g]))})
    path = out / f"paired_{args.power}MW.npz"
    np.savez_compressed(path, **raw)
    return path


def check(path):
    with np.load(path, allow_pickle=False) as got:
        power = int(got["power"])
        order = schedule(power)
        for j, key in enumerate(("branch", "step", "time")):
            np.testing.assert_array_equal(got[key], [r[j] for r in order])
        r = got["residual"]
        require(r.shape == (15,) and np.all((r >= 0) & (r <= 1e-8)), "Unexpected linear residual")
        require(got["inputs"].shape == (16, 20, 17) and got["flux"].shape == (16, 3, 17)
                and np.isfinite(got["inputs"]).all() and np.isfinite(got["flux"]).all(), "Invalid scan")
        report = {"power": power, "driver": got["driver"].item(), "cores": int(got["cores"]),
                  "max_residual": float(r.max()), "profiles": {}}
        target = np.empty_like(got["flux"])
        with np.load(archive(power, "fine").parent / "physical_fluxes.npz", allow_pickle=False) as z:
            for g, label in GRIDS.items():
                end = sum(grid == g for grid, _, _ in order) + 1
                target[z[label + "_spectrum_id"][:end]-1] = z[label + "_flux_GB"][:end]
                errors = {}
                with np.load(archive(power, g), allow_pickle=False) as grid:
                    for k in FIELDS:
                        x, y = got[g + "_" + k], grid[k][:end]
                        require(x.shape == y.shape and np.isfinite(x).all(), f"Unexpected {g} {k}")
                        np.testing.assert_array_equal(x[0], y[0])
                        e = np.linalg.norm(x-y, axis=1) / np.maximum(np.linalg.norm(y, axis=1), 1e-30)
                        errors[k] = float(e.max())
                report["profiles"][g] = {"steps": end-1, "max_relative_l2": errors,
                                         "passed": max(errors.values()) <= LIMIT}
        report["different_spectrum_ids"] = (1+np.flatnonzero(np.any(got["flux"] != target, axis=(1, 2)))).tolist()
        return report


def execute(args):
    require_mpi(args.cores)
    require(args.build is not None and not sys.flags.optimize, "Supply --build and run without -O")
    verify_manifest()
    out = args.run.resolve()
    require(not out.is_relative_to(ROOT) and not ROOT.is_relative_to(out), "Use a new external directory")
    out.mkdir(parents=True)
    return check(integrate(args, out))


def verify_starts():
    """Compare both bundled paired starts to their corresponding separate-grid runs."""
    from check_replays import CASES, DEFAULT as REPLAYS

    portable = json.loads((ROOT / "provenance/reproduction.json").read_bytes())["build"]
    host = json.loads((DEFAULT / "optimized-build.json").read_bytes())
    details, matched, count, exact = {}, [], 0, 0
    with np.load(REPLAYS / "live.npz", allow_pickle=False) as isolated:
        for power in BUNDLED:
            path = DEFAULT / f"paired_{power}MW.npz"
            report = check(path)
            require(report["power"] == power and report["driver"] == portable["binaries"]["qlk_repeat"]
                    and report["cores"] == 2, "Unexpected executable or MPI count")
            with np.load(path, allow_pickle=False) as pair:
                for g, entry in report["profiles"].items():
                    end = min(entry["steps"], 7) + 1
                    row = CASES.index((power, g))
                    differences = []
                    for k in FIELDS:
                        a, b = pair[g + "_" + k][:end], isolated[k][row, :end]
                        differences.append(float(np.max(abs(a-b))))
                        count += a.size
                        exact += int(np.count_nonzero(a == b))
                    if not any(differences):
                        matched.append(f"{power}/{g}")
            details[str(power)] = report
    variants = {}
    for name, info, cores in (("optimized", host, 2), ("ranks14", portable, 14)):
        path = DEFAULT / f"{name}_17MW.npz"
        report = check(path)
        require(report["power"] == 17 and report["driver"] == info["binaries"]["qlk_repeat"]
                and report["cores"] == cores, "Unexpected alternate run")
        with np.load(path, allow_pickle=False) as v, np.load(DEFAULT / "paired_17MW.npz", allow_pickle=False) as ref:
            np.testing.assert_array_equal(v["inputs"][:6], ref["inputs"][:6])
            report["same_profiles_as_two_ranks"] = all(np.array_equal(v[g+"_"+k], ref[g+"_"+k])
                                                       for g in GRIDS for k in FIELDS)
        variants[name] = report
    return {"paired": details, "variants": variants, "total": len(details) * len(GRIDS),
            "passed": sum(c["passed"] for rec in details.values() for c in rec["profiles"].values()),
            "same_as_separate": matched, "shared_profile_values": count, "identical_profile_values": exact}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run", type=Path)
    group.add_argument("--suite", action="store_true", help="Compare bundled 17 and 20 MW starts and 17 MW controls")
    group.add_argument("--check", type=Path)
    parser.add_argument("--power", type=int, choices=range(17, 24), default=17)
    parser.add_argument("--cores", type=int, default=2)
    parser.add_argument("--build", type=Path)
    options = parser.parse_args()
    if options.suite:
        result = verify_starts()
    elif options.run:
        result = execute(options)
    else:
        if not options.check and options.power not in BUNDLED:
            parser.error("Paired starts are bundled at 17 and 20 MW. For another power use --run with --build, "
                         "or supply a saved file with --check.")
        result = check(options.check or DEFAULT / f"paired_{options.power}MW.npz")
    print(json.dumps(result, indent=2, allow_nan=False))
