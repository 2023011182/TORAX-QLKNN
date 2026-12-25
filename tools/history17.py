"""Re-evaluate the superseded fine-time-grid segment of the 17 MW sensitivity test.

This is a separate 66--72 s calculation. It is never a splice into the accepted
trajectory. It cannot produce the original file checksums or an 80 s score.
"""
import argparse
import csv
import json
from itertools import groupby
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory

import numpy as np

from check_qualikiz import REFERENCE, require_mpi
from replay_reference import FIELDS, prepare_driver, snapshot, solve
from run_stage import isolated_torax
from verify import ROOT, digest, require, verify_manifest

CASE = REFERENCE / "deliverables/17MW"
GRID = CASE / "fine_all_steps.npz"
STATES = CASE / "torax_states_2s.pkl"
HISTORY = ROOT / "coursework/qlk_gridcheck17/evidence/exact_time_repetition"
ROWS = HISTORY / "matched.csv"
TRACES = ROOT / "coursework/qlk_experiments/metrics/history_sensitivity_17.json"
KEYS = ("x", "y", "F", "h")


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


def schedule():
    """Identify the old accepted grid from the original trial labels and checks."""
    require(digest(ROWS) == read(HISTORY / "summary.json")["rows"], "Changed matched records")
    log = read(TRACES)
    require(log["proof_new"]["66"] == log["proof_old"]["66"], "No common checkpoint")
    with ROWS.open(encoding="utf-8", newline="") as file:
        lines = [row for row in csv.DictReader(file) if row["region"] == "full"]
    require(len(lines) == 237 and float(lines[0]["old_t"]) == 66, "Check grid study")
    last, blocks = 66., []
    for trial, batch in groupby(lines[1:], key=lambda r: r["old_trial"]):
        tag, n, _ = trial.split("_")
        end, steps = float(tag), 2 * int(n)
        require(last < end <= 72 and 1 <= steps <= 300, "Invalid accepted trial")
        times = np.linspace(last, end, steps + 1)[1:]
        for row in batch:
            t = float(row["old_t"])
            require(abs(float(row["old_h"]) - (end-last)/steps) < 1e-11
                    and np.min(np.abs(times - t)) < 1e-10, "Wrong trial width or time")
        blocks.append((trial, times))
        last = end
    times = np.r_[66., np.concatenate([steps for _, steps in blocks])]
    with np.load(GRID, allow_pickle=False) as z:
        common = np.intersect1d(times.round(10), z["t_s"].round(10))
    np.testing.assert_array_equal(common, [float(r["t"]) for r in lines])
    require(len(blocks) == 41 and len(times) == 1629 and last == 72., "Incomplete old grid")
    return blocks


def options(args, recorded):
    return argparse.Namespace(power=17, grid="fine", cores=args.cores, build=args.build, use_archived=False,
                              recorded_transport=recorded, recorded_flux=False, boundaries=[], sampled_flux=None,
                              boundary_file=None, refresh_boundaries=False, export_frames=False)


def prepare(out, args):
    """Rebuild the SBDF2 memory at 66 s with the accepted coefficient record."""
    blocks = schedule()
    require(not out.exists(), "Choose a new output directory")
    out.mkdir(parents=True)
    opts = options(args, True)
    with np.load(GRID, allow_pickle=False) as z:
        times = z["t_s"][z["t_s"] <= 66.]
    require(times[-1] == 66, "Missing common anchor")
    with TemporaryDirectory(dir=out) as temp, isolated_torax(out, trainable=False):
        config = prepare_driver(Path(temp), opts, CASE)
        fields, count, residual, _, memory = solve(out, config, times, opts)
    discrepancies = {}
    with np.load(GRID, allow_pickle=False) as z:
        for key, y in fields.items():
            ref = z[key][:len(times)]
            rel = np.linalg.norm(y-ref, axis=1) / np.maximum(np.linalg.norm(ref, axis=1), 1e-30)
            discrepancies[key] = float(rel.max())
    require(max(discrepancies.values()) < 1e-7 and residual <= 1e-8, "Common history mismatch")
    require(len(memory) == 4 and float(memory[3]) == times[-1]-times[-2], "Wrong SBDF memory")
    path = out / "sbdf66.npz"
    np.savez_compressed(path, **dict(zip(KEYS, memory)))
    meta = dict(common_end_s=66, common_steps=len(times)-1, max_relative_l2=discrepancies,
                max_residual=residual, memory_sha256=digest(path), initial_package_sha256=digest(STATES),
                log_sha256=digest(ROWS), grid_sha256=digest(GRID),
                n_fine_steps=sum(len(t) for _, t in blocks), trials=[k for k, _ in blocks])
    write(out / "prefix.json", meta)
    print("Verified common 66 s grid and reconstructed SBDF history.", discrepancies)


def previous(out, plan):
    """Accept contiguous, complete, locally generated interval checkpoints only."""
    meta = read(out / "prefix.json")
    require(meta["common_end_s"] == 66 and meta["memory_sha256"] == digest(out / "sbdf66.npz")
            and meta["initial_package_sha256"] == digest(STATES) and meta["grid_sha256"] == digest(GRID)
            and meta["log_sha256"] == digest(ROWS) and meta["trials"] == [k for k, _ in plan],
            "Changed prefix or grid")
    paths = []
    prev = digest(out / "prefix.json")
    for n, (trial, times) in enumerate(plan):
        block = out / f"block_{n:02d}"
        if not block.exists():
            continue
        done = read(block / "complete.json")
        require(n == len(paths) and done["trial"] == trial and done["previous"] == prev
                and done["end_s"] == times[-1] and done["maximum_residual"] <= 1e-8
                and digest(block / "profiles.npz") == done["profiles_sha256"]
                and digest(block / "checkpoint.pkl") == done["checkpoint_sha256"],
                "Non-contiguous history or changed checkpoint")
        paths.append(block)
        prev = digest(block / "complete.json")
    return paths, prev


def initial(out, paths):
    if paths:
        with (paths[-1] / "checkpoint.pkl").open("rb") as stream:
            return pickle.load(stream)
    # Confirmed shared anchor, followed by an uninterrupted calculation.
    # The four memory arrays were rebuilt by the prefix integration.
    with STATES.open("rb") as stream:
        original = pickle.load(stream)
    with np.load(out / "sbdf66.npz", allow_pickle=False) as a:
        memory = tuple(a[k] for k in KEYS)
    return original["states"][33], original["posts"][33], memory, None


def advance(out, args):
    import time
    from tempfile import mkdtemp
    require_mpi(args.cores)
    plan = schedule()
    paths, parent = previous(out, plan)
    if not any(t[-1] <= args.until for _, t in plan[len(paths):]):
        print("Requested segment already completed")
        return
    directory = Path(mkdtemp(prefix="calls_", dir=out))
    with isolated_torax(directory, trainable=False):
        cfg = prepare_driver(directory, options(args, False), CASE)
        from absl import flags
        import advance_series as engine
        if not flags.FLAGS.is_parsed():
            flags.FLAGS(["history17"])
        engine.root.mkdir()
        rg = engine.rg
        engine.p.w = engine.Worker(args.cores)
        binary = digest(directory / "qlk_reference/src/qlk_repeat")
        if paths:
            require(read(paths[-1] / "complete.json")["driver_sha256"] == binary,
                    "Use the same locally built executable to resume")
        rg.qtm.QualikizTransportModel._run_qualikiz = engine.alg.realflux
        rg.jax.config.update("jax_disable_jit", False)
        try:
            _, _, step = rg.prepare_simulation(rg.torax.ToraxConfig.from_dict(cfg))
            engine.step = step
            engine.fn = rg.jax.jit(lambda x, y, h: step(x, y, max_dt=h))
            current = initial(out, paths)
            t0 = plan[len(paths)-1][1][-1] if paths else 66.
            require(float(current[0].t) == t0, "Wrong starting state")
            start = time.monotonic()
            num = sum(len(t) for _, t in plan[:len(paths)])
            print(f"Resuming at {t0:g} s with {num} accepted steps", flush=True)
            for i in range(len(paths), len(plan)):
                trial, times = plan[i]
                if times[-1] > args.until:
                    break
                values, maximum = [], 0.
                for target in times:
                    current = engine.one(current, float(target), "half", trial)
                    require(float(current[0].t) == target and engine.p.w.mode == 1,
                            "Wrong time or non-contour solve")
                    values.append(snapshot(current[0]))
                    maximum = max(maximum, *current[3]["res"])
                    num += 1
                    print(f"17 MW previous grid {num}/1628 t={target:.10f} s "
                          f"elapsed={time.monotonic()-start:.1f} s residual={maximum:.3g}", flush=True)
                part = Path(mkdtemp(prefix="partial_", dir=out))
                with (part / "checkpoint.pkl").open("xb") as f:
                    pickle.dump(rg.jax.device_get(current), f, protocol=5)
                fields = {k: np.stack(v) for k, v in zip(FIELDS, zip(*values))}
                np.savez_compressed(part / "profiles.npz", t_s=times, **fields)
                write(part / "complete.json", {
                    "trial": trial, "end_s": float(times[-1]), "previous": parent,
                    "maximum_residual": maximum, "driver_sha256": binary, "mpi_ranks": args.cores,
                    "checkpoint_sha256": digest(part / "checkpoint.pkl"),
                    "profiles_sha256": digest(part / "profiles.npz")})
                parent = digest(part / "complete.json")
                part.rename(out / f"block_{i:02d}")
                print("Saved", trial, flush=True)
        finally:
            engine.p.w.close()


def compare_profiles(times, profiles):
    """Measure drift from original recorded observables, without inferring missing states."""
    from check_supplement import NAMES, PCT
    require(len(times) == len(profiles) and profiles.shape[1:] == (25, 3)
            and np.isfinite(profiles).all() and profiles.min() > 0, "Unexpected numerical history")
    old = dict(zip(times.round(10), profiles))
    with np.load(GRID, allow_pickle=False) as ref:
        rho, vol = ref["rho"], ref["volume_m3"][0]
        stacked = np.stack([ref[k] for k in NAMES], axis=-1)
        new = dict(zip(ref["t_s"].round(10), stacked))
    np.testing.assert_array_equal(old[66.], new[66.])
    with ROWS.open(encoding="utf-8", newline="") as stream:
        table = [r for r in csv.DictReader(stream) if float(r["t"]) <= times[-1]]
    differences = []
    for row in table:
        t = float(row["t"])
        a, b = old[t], new[t]
        mask = rho > 0 if row["region"] == "full" else (rho >= .25) & (rho < .90)
        weights = (vol*mask)[:, None]
        pct = 100 * np.sqrt((weights*(b-a)**2).sum(axis=0) / (weights*b**2).sum(axis=0))
        expected = np.array([float(row[k]) for k in PCT])
        differences.append(np.abs(pct-expected))
    limits = read(TRACES)
    rules = read(TRACES.parents[1] / "checks/training_windows.json")
    scale, weight = np.asarray(rules["scales"]), np.asarray(rules["weight"])
    targets = [t for t in (68, 70, 72) if t <= times[-1]]
    result = {"scope": "Independent rerun of the superseded fine sequence only. Never a new accepted reference.",
              "through_s": float(times[-1]), "fine_steps": len(times)-1,
              "matched_region_time_rows": len(table), "max_abs_difference_percentage_points":
                  dict(zip(PCT, np.max(differences, axis=0).tolist())),
              "evaluated_times_s": targets, "models": {}}
    if targets:
        anchors = np.stack([old[t] for t in targets])
        for key, item in limits["scores"].items():
            source = TRACES.parent / f"profiles_{key}_17.npz"
            require(digest(source) == item["source"], "Unexpected forecast file")
            with np.load(source, allow_pickle=False) as data:
                forecast = data["prediction"][np.array(targets)//2]
            scores = (weight[None, :, None]*((forecast-anchors)/scale)**2).sum(axis=1).mean(axis=1)
            original = np.asarray(item["old"]["final3"][:len(targets)])
            result["models"][key] = {"independent": scores.tolist(), "archived": original.tolist(),
                                     "maximum_abs_delta": float(np.abs(scores-original).max()),
                                     "close": bool(np.allclose(scores, original, rtol=1e-10, atol=1e-12))}
    return result


def check(out, dest):
    """Read only the NPZ arrays from completed blocks. Keep the raw files intact."""
    plan = schedule()
    paths, final = previous(out, plan)
    require(paths and not dest.exists() and not dest.is_relative_to(ROOT / "coursework"),
            "A completed interval and new report directory are required")
    with np.load(CASE / "reference_2s.npz", allow_pickle=False) as z:
        values = {key: [z[key][33:34]] for key in FIELDS}
    t = [np.asarray([66.])]
    for (_, expected), block in zip(plan, paths):
        with np.load(block / "profiles.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["t_s"], expected)
            t.append(z["t_s"])
            for k in FIELDS:
                values[k].append(z[k])
    series = {k: np.concatenate(parts) for k, parts in values.items()}
    times = np.concatenate(t)
    report = compare_profiles(times, np.stack([series[k] for k in FIELDS[:3]], axis=-1))
    report["chain_head_sha256"] = final
    report["prefix"] = read(out / "prefix.json")
    report["highest_residual"] = max(read(p / "complete.json")["maximum_residual"] for p in paths)
    dest.mkdir(parents=True)
    np.savez_compressed(dest / "independent_fine.npz", t_s=times, **series)
    if times[-1] == 72:
        idx = np.searchsorted(times, [68., 70., 72.])
        np.testing.assert_array_equal(times[idx], [68., 70., 72.])
        selected = dest / "independent_anchors.npz"
        np.savez_compressed(selected, t_s=times[idx], **{k: series[k][idx] for k in FIELDS[:3]})
        from check_supplement import history
        try:
            history(selected)
            report["passes_original_score_checks"] = True
        except AssertionError:
            report["passes_original_score_checks"] = False
    write(dest / "comparison.json", report)
    print("Through", times[-1], "s, matched records", len(paths), "intervals.")
    print("Maximum change in reported profile differences (percentage points)",
          report["max_abs_difference_percentage_points"])
    if report["models"]:
        print("Scores within original tolerance:", sum(d["close"] for d in report["models"].values()),
              "of", len(report["models"]))


def check_saved(folder=ROOT / "provenance/independent17"):
    """Independently rescore stored historical arrays. Never unpickle a restart."""
    report = read(folder / "comparison.json")
    prefix = report["prefix"]
    plan = schedule()
    require(prefix["initial_package_sha256"] == digest(STATES)
            and prefix["log_sha256"] == digest(ROWS) and prefix["grid_sha256"] == digest(GRID)
            and prefix["trials"] == [name for name, _ in plan]
            and 0 <= report["highest_residual"] <= 1e-8, "Unexpected independent run")
    ends = [t[-1] for _, t in plan]
    require(report["through_s"] in ends, "Unknown end of independent run")
    expected = np.r_[66., np.concatenate([s for _, s in plan[:ends.index(report["through_s"]) + 1]])]
    with np.load(folder / "independent_fine.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["t_s"], expected)
        for k in FIELDS:
            require(z[k].shape == (len(expected), 26 if k == "q_face" else 25)
                    and np.isfinite(z[k]).all(), f"Invalid independent profile: {k}")
        profiles = np.stack([z[k] for k in FIELDS[:3]], axis=-1)
    new = compare_profiles(expected, profiles)
    for field in ("through_s", "fine_steps", "matched_region_time_rows", "evaluated_times_s"):
        require(new[field] == report[field], f"Wrong independent history field: {field}")
    for field, val in new["max_abs_difference_percentage_points"].items():
        np.testing.assert_allclose(val, report["max_abs_difference_percentage_points"][field],
                                   rtol=1e-10, atol=1e-12)
    require(new["models"].keys() == report["models"].keys(), "Incomplete model coverage")
    for path, vals in new["models"].items():
        recorded = report["models"][path]
        for k in ("archived", "independent", "maximum_abs_delta"):
            np.testing.assert_allclose(vals[k], recorded[k], rtol=1e-10, atol=1e-12)
        require(vals["close"] == recorded["close"], f"Mismatch flag changed for {path}")
    if expected[-1] == 72:
        from check_supplement import history
        selected = folder / "independent_anchors.npz"
        target = new["evaluated_times_s"]
        with np.load(selected, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["t_s"], target)
            for i, k in enumerate(FIELDS[:3]):
                np.testing.assert_array_equal(z[k], profiles[np.searchsorted(expected, target), :, i])
        # Keep evidence of disagreements, including when all reported scores are close
        # but the differences between the two reference profiles still fail a check.
        history()
        try:
            history(selected)
            passed = True
        except AssertionError:
            passed = False
        require(report["passes_original_score_checks"] == passed, "Original score check flag changed")
        new["passes_original_score_checks"] = passed
    return new


def original(home, out):
    """Convert the three superseded intervals only if all six hashes match."""
    import hashlib
    from check_supplement import history

    require(home.is_dir() and not out.exists() and not out.is_relative_to(ROOT),
            "Use an existing source and a new external output directory")
    proof = read(TRACES)["proof_old"]
    times = (68, 70, 72)
    intervals = {}
    for t in times:
        files = home / f"check_{t}.json", home / f"interval_{t}.pkl"
        require(all(p.is_file() and not p.is_symlink() for p in files), f"Missing original files at {t} s")
        values = [p.read_bytes() for p in files]
        require([hashlib.sha256(b).hexdigest() for b in values] == proof[str(t)],
                f"Original file hashes differ at {t} s")
        intervals[t] = values

    frames = []
    for t, (header, payload) in intervals.items():
        check = json.loads(header)
        require(check["passed"] and check["t"] == check["checked_through_s"] == t
                and max(check["maxdiff"]) < .01 and check["maxres"] <= 1e-8, "Rejected interval")
        state, _, _, log = pickle.loads(payload)["half"][-1]
        require(float(state.t) == log["t"] == t and log["branch"] == "half" and log["trial"] == check["trial"],
                "Different trial or endpoint")
        frames.append(snapshot(state)[:3])
    arrays = dict(zip(FIELDS[:3], np.stack(frames, axis=1)))
    with TemporaryDirectory() as tmp:
        archive = Path(tmp) / "earlier_17MW.npz"
        np.savez_compressed(archive, t_s=np.array(times, dtype=float), **arrays)
        result = history(archive)
        out.mkdir(parents=True, exist_ok=False)
        with (out / archive.name).open("xb") as f:
            f.write(archive.read_bytes())
    print(json.dumps(result, indent=2))


def main(args):
    require(not sys.flags.optimize, "Run without -O")
    verify_manifest()
    if args.stage == "saved":
        report = check_saved(args.output.resolve()) if args.output else check_saved()
        print(json.dumps(report, allow_nan=False, indent=2))
        return
    if args.stage == "grid":
        blocks = schedule()
        print(len(blocks), "intervals,", sum(len(s) for _, s in blocks), "fine steps from 66 to 72 s")
        return
    require(args.output is not None, "Specify the working directory")
    if args.stage == "check":
        require(args.report is not None, "Specify a new --report directory")
        check(args.output.resolve(), args.report.resolve())
        return
    require(sys.platform == "linux", "Use Linux")
    out = args.output.resolve()
    require(not out.is_relative_to(ROOT) and not ROOT.is_relative_to(out), "Use a new external directory")
    sys.dont_write_bytecode = True
    if args.stage == "original":
        require(args.report is not None, "Choose --report for the extracted historical arrays")
        original(out, args.report.resolve())
    elif args.stage == "prepare":
        prepare(out, args)
    elif args.stage == "run":
        advance(out, args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("grid", "prepare", "run", "check", "saved", "original"))
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("--until", type=int, choices=(68, 70, 72), default=72)
    p.add_argument("--report", type=Path, help="New directory for the check or original stage")
    p.add_argument("--cores", type=int, default=2)
    p.add_argument("--build", type=Path, default=Path("reproduced/build"))
    main(p.parse_args())
