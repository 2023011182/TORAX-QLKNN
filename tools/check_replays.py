"""Check full recorded replays or the first seven coupled steps for each of 14 grids."""
import argparse
import json
from pathlib import Path

import numpy as np

from rebuild_tables import csv_text
from replay_reference import FIELDS, REFERENCE
from verify import ROOT, digest, require

DEFAULT = ROOT / "provenance/reference"
LIMIT = 1e-7
CASES = [(p, grid) for p in range(17, 24) for grid in ("coarse", "fine")]


def archive(power, grid):
    return REFERENCE / f"deliverables/{power}MW/{grid}_all_steps.npz"


def first_exceedance(times, series):
    indices = np.flatnonzero(series > LIMIT)
    return float(times[indices[0]]) if len(indices) else None


def inspect(run, mode):
    report = json.loads((run / "comparison.json").read_bytes())
    key = report["power_MW"], report["grid"]
    require(key in CASES and report["mode"] == "recorded " + mode, f"Wrong replay mode or case: {run}")
    path = archive(*key)
    require(report["input_grid_sha256"] == digest(path), f"Changed grid: {key}")
    if mode == "flux":
        require(report["flux_file_sha256"] == digest(path.parent / "physical_fluxes.npz"), f"Changed flux: {key}")
    with np.load(path, allow_pickle=False) as reference, np.load(run / "states.npz", allow_pickle=False) as y:
        t = reference["t_s"]
        np.testing.assert_array_equal(y["t_s"], t)
        n = len(t)
        require(t[-1] == report["end_s"] == 80 and report["total_steps_for_80s"] ==
                report["integrated_steps"] == n-1 and report["transport_inputs"] == n and
                0 <= report["max_residual"] <= 1e-8, f"Invalid replay: {key}")
        errors = []
        for field in FIELDS:
            a, b = y[field], reference[field]
            require(a.shape == b.shape and np.isfinite(a).all(), f"Bad replay output: {field}")
            rel = np.linalg.norm(a-b, axis=1) / np.maximum(1e-30, np.linalg.norm(b, axis=1))
            np.testing.assert_allclose(rel.max(), report["max_relative_l2"][field], rtol=1e-11, atol=1e-15)
            errors.append(rel)
    require(report["close_at_1e_minus_7"] == (np.max(errors) <= LIMIT), f"Incorrect pass flag: {key}")
    return key, np.column_stack(errors), report["max_residual"]


def summarize(traces):
    require(set(traces) == {f"{k}_{p}_{g}" for p, g in CASES for k in ("l2", "residual")}, "Missing grid")
    rows, passed, total = [], [], 0
    for p, g in CASES:
        with np.load(archive(p, g), allow_pickle=False) as z:
            times = z["t_s"]
        e = traces[f"l2_{p}_{g}"]
        residual = float(traces[f"residual_{p}_{g}"].item())
        require(e.shape == (len(times), len(FIELDS)) and np.isfinite(e).all() and e.min() >= 0
                and 0 <= residual <= 1e-8, "Invalid error series")
        total += len(times)-1
        if np.max(e) <= LIMIT:
            passed.append(f"{p}/{g}")
        for j, field in enumerate(FIELDS):
            curve = e[:, j]
            peak = int(np.argmax(curve))
            rows.append([p, g, field, len(times)-1, residual, float(curve[peak]), float(times[peak]),
                         first_exceedance(times, curve), int(curve[peak] <= LIMIT)])
    require(total == 70881, "Unexpected number of integration steps")
    worst = max(rows, key=lambda r: r[5])
    result = {"passed": len(passed), "total": len(CASES), "steps": total,
              "outside_tolerance": [f"{p}/{g}" for p, g in CASES if f"{p}/{g}" not in passed],
              "largest_relative_l2": worst[5], "worst_case": worst[:3], "peak_time_s": worst[6]}
    text = csv_text("MW grid field steps max_residual max_relative_l2 peak_s first_above_1e-7_s passed", rows)
    return result, text


def live_summary(records):
    """Compare freshly coupled profiles at the start of every power and grid."""
    rows, matched, exact, count = [], [], [], 0
    require(set(records) == {"driver", "grid_hashes", "residual", "t_s", *FIELDS}, "Bad live fields")
    for field in ("grid_hashes", "residual", "t_s", *FIELDS):
        require(len(records[field]) == len(CASES), f"Bad grid count: {field}")
    require(len(records["driver"].item()) == 64, "Missing driver hash")
    for i, (p, g) in enumerate(CASES):
        src = archive(p, g)
        residual = float(records["residual"][i])
        require(digest(src) == records["grid_hashes"][i] and 0 <= residual <= 1e-8, "Unexpected grid or residual")
        errors = []
        with np.load(src, allow_pickle=False) as ref:
            t = ref["t_s"][:8]
            np.testing.assert_array_equal(records["t_s"][i], t)
            for k in FIELDS:
                a, b = records[k][i], ref[k][:8]
                require(a.shape == b.shape and np.isfinite(a).all(), f"Unexpected {k}")
                np.testing.assert_array_equal(a[0], b[0])
                errors.append(float(np.max(np.linalg.norm(a-b, axis=1) / np.maximum(np.linalg.norm(b, axis=1), 1e-30))))
                count += a.size
        if max(errors) == 0:
            exact.append(f"{p}/{g}")
        if max(errors) <= LIMIT:
            matched.append(f"{p}/{g}")
        rows.append([p, g, len(t)-1, float(t[-1]), residual, *errors, int(max(errors) <= LIMIT)])
    summary = {"total": len(rows), "exact": len(exact), "passed": len(matched), "steps": sum(r[2] for r in rows),
               "outside_tolerance": [f"{p}/{g}" for p, g in CASES if f"{p}/{g}" not in matched],
               "largest_relative_l2": max(max(r[5:-1]) for r in rows), "profile_values": count,
               "driver_sha256": records["driver"].item()}
    header = "MW grid steps end_s max_residual " + " ".join("max_rel_L2_" + k for k in FIELDS) + " passed"
    return summary, csv_text(header, rows)


def collect_live(runs):
    require(len(runs) == len(CASES), "Provide all fourteen seven-step runs")
    pending = {}
    for path in runs:
        report = json.loads((path / "comparison.json").read_bytes())
        key = report["power_MW"], report["grid"]
        require(key in CASES and key not in pending and report["mode"] == "live QuaLiKiz"
                and report["integrated_steps"] == 7 and report["transport_inputs"] >= 8
                and report["flux_file_sha256"] is None and report["boundary_file_sha256"] is None,
                f"Expected a distinct fully coupled seven-step run at {path}")
        pending[key] = path, report
    drivers = {r["driver_sha256"] for _, r in pending.values()}
    require(len(drivers) == 1 and None not in drivers, "Use the same live solver for all runs")
    values = {k: [] for k in ("t_s", "grid_hashes", "residual", *FIELDS)}
    for key in CASES:
        path, r = pending[key]
        values["grid_hashes"].append(r["input_grid_sha256"])
        values["residual"].append(r["max_residual"])
        with np.load(path / "states.npz", allow_pickle=False) as state:
            require(state["t_s"][-1] == r["end_s"], "Wrong end time")
            for k in ("t_s", *FIELDS):
                values[k].append(state[k])
    return {"driver": np.asarray(drivers.pop()), **{k: np.stack(v) for k, v in values.items()}}


def collect(mode, runs, out):
    if mode == "live":
        traces = collect_live(runs)
        result, csv = live_summary(traces)
    else:
        traces = {}
        for path in runs:
            (p, g), errors, residual = inspect(path, mode)
            require(f"l2_{p}_{g}" not in traces, f"Repeated replay: {p}/{g}")
            traces[f"l2_{p}_{g}"] = errors
            traces[f"residual_{p}_{g}"] = np.asarray(residual)
        result, csv = summarize(traces)
    require(not out.resolve().is_relative_to(ROOT / "coursework"), "Keep original records unchanged")
    out.mkdir(parents=True, exist_ok=False)
    with (out / f"{mode}.npz").open("xb") as stream:
        np.savez_compressed(stream, **traces)
    with (out / f"{mode}.csv").open("x", encoding="utf-8", newline="") as f:
        f.write(csv)
    return result


def check(mode, directory=DEFAULT):
    with np.load(directory / f"{mode}.npz", allow_pickle=False) as traces:
        result, csv = live_summary(traces) if mode == "live" else summarize(traces)
    require((directory / f"{mode}.csv").read_text(encoding="utf-8") == csv, "Incorrect error summary")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("transport", "flux", "live"))
    parser.add_argument("runs", type=Path, nargs="*", help="One run per grid, 7 steps for live or 80 s otherwise")
    parser.add_argument("--output", type=Path, help="New directory, used only when collecting fresh runs")
    args = parser.parse_args()
    if args.runs:
        require(args.output is not None, "Use --output with run directories")
        collect(args.mode, args.runs, args.output)
    print(json.dumps(check(args.mode, args.output or DEFAULT), indent=2))
