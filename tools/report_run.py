"""Compute the six manuscript tables from a completed local pipeline run."""
import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from audit_experiment import audit_grid, data, POWERS, LABELS
from compare_run import extended, FIXED
from prepare_training import confirm_selection, EXP
from rebuild_tables import compute, csv_text, HEADERS, ORDER, profile_stats
from render_feedback import render
from verify import digest, require, ROOT, verify_manifest


def compare_cells(tables):
    """Count data cells at publication precision. Report elapsed times separately."""
    require(set(tables) == set(HEADERS), "Expected the six paper tables")
    changes = []
    totals = {}
    for key, header in HEADERS.items():
        with (ROOT / "results/paper" / (key + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            paper = list(csv.reader(f))
        actual = list(csv.reader(io.StringIO(tables[key])))
        fields = header.split()
        require(len(actual) == len(paper) and actual[0] == paper[0] == fields, f"{key}: table layout")
        counts = {"rows": len(paper)-1, "checked_cells": 0, "changed_cells": 0, "timing_changes": 0}
        for row, (new, ref) in enumerate(zip(actual[1:], paper[1:]), 1):
            require(len(new) == len(ref) == len(fields), f"{key}: incomplete row {row}")
            for field, a, b in zip(fields, new, ref):
                timing = field == "runtime_ms"
                if not timing:
                    counts["checked_cells"] += 1
                if a != b:
                    counts["timing_changes" if timing else "changed_cells"] += 1
                    changes.append([key, row, field, b, a, "timing" if timing else "result"])
        totals[key] = counts
    return totals, changes


def build(run, output):
    run, output = run.resolve(strict=True), output.resolve()
    require(not output.exists() and not output.is_relative_to(ROOT / "coursework"),
            "Use a new output directory outside coursework")
    records = verify_manifest()
    confirm_selection(run)
    ex = run / EXP
    report = data(run / "comparison.json")
    lock = digest(ex / "checks/locked_models.json")
    require(report["new_model_lock"] == lock, "Run comparison and selected models differ")
    # Reuse only the accepted targets released into this completed work directory.
    for power in range(17, 24):
        for name in ("coarse_all_steps.npz", "fine_all_steps.npz", "validation.json", "reference_2s.npz"):
            relative = f"qlk_reference/deliverables/{power}MW/{name}"
            require(digest(run / relative) == records[relative], f"Reference changed: {relative}")
    grid = audit_grid(run)
    values = extended(ex, FIXED, grid)
    means = {key: float(np.mean([values[key, p][-1] for p in POWERS])) for key in ORDER}
    for key, value in means.items():
        np.testing.assert_allclose(value, report["fixed"]["mean_scores"][key], rtol=1e-12, atol=1e-14)
    rows, traces = compute(run, grid)
    require(len(traces) == 960 and np.all(np.isfinite([float(x[-1]) for x in traces])),
            "Missing or invalid frame scores")
    tables = {key: csv_text(header, rows[key]) for key, header in HEADERS.items()}
    totals, changes = compare_cells(tables)
    summary = {
        "lock_sha256": lock,
        "primary_completed": sum(line[3] != "" for line in rows["test_16_by_power"]),
        "point_relative_gain_percent": 100 * (1 - means["point_multi"]/means["point_single"]),
        "table_differences_excluding_timing": sum(x["changed_cells"] for x in totals.values()),
        "published_precision": totals,
        "numerical_and_selection_checks_pass": report["matched"],
    }
    require(summary["primary_completed"] == report["primary_completed"], "Incorrect completion count")
    files = {f"tables/{key}.csv": text for key, text in tables.items()}
    files["differences.csv"] = csv_text("table row column paper run type", changes)
    files["per_frame.csv"] = csv_text("power_mw path time_s score", traces)
    files["feedback.svg"] = render(traces)
    files["summary.json"] = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    output.mkdir(parents=True)
    (output / "tables").mkdir()
    for file, payload in files.items():
        with (output / file).open("x", encoding="utf-8", newline="") as stream:
            stream.write(payload)
    return summary


def check_saved(folder, grid, record):
    """Audit the two CPU exports without requiring TORAX or unpickling a run."""
    target = folder / "paper-tables"
    summary = data(target / "summary.json")
    tables = {key: (target / "tables" / f"{key}.csv").read_text(encoding="utf-8") for key in HEADERS}
    totals, changes = compare_cells(tables)
    require(totals == summary["published_precision"] and
            csv_text("table row column paper run type", changes) ==
            (target / "differences.csv").read_text(encoding="utf-8"), "Table change log differs")
    count = sum(v["changed_cells"] for v in totals.values())
    require(summary["table_differences_excluding_timing"] == count
            and summary["lock_sha256"] == record["new_model_lock"]
            and summary["primary_completed"] == record["primary_completed"]
            and summary["numerical_and_selection_checks_pass"] == record["matched"],
            "The table summary and experimental record do not agree")
    ref, volumes, keep, scale = grid
    with (target / "per_frame.csv").open(encoding="utf-8", newline="") as f:
        frame_rows = list(csv.DictReader(f))
    frames = {(int(r["power_mw"]), r["path"], int(r["time_s"])): float(r["score"]) for r in frame_rows}
    require(len(frames) == len(frame_rows) == 960, "Unexpected run table frame count")
    scores, averages = {}, []
    with np.load(folder / "predictions.npz", allow_pickle=False) as z:
        for path in ORDER:
            terms = []
            for p in POWERS:
                rmse, trace = profile_stats(z[f"fixed__{path}__{p}"], ref[p], volumes[p], keep, scale)
                np.testing.assert_allclose([frames[p, LABELS[path], s] for s in range(2, 81, 2)],
                                           trace, rtol=1e-12, atol=1e-14)
                scores[path, p] = trace
                terms.append([*rmse, trace.mean()])
            m = np.mean(terms, axis=0)
            averages.append([LABELS[path], "3/3", *(f"{a:.5f}" for a in m[:3]), f"{m[3]:.6f}"])
    require(csv_text(HEADERS["test_128_mean"], averages) == tables["test_128_mean"],
            "Fixed-weight mean table does not follow from the profiles")
    gain = 100 * (1 - np.mean([scores["point_multi", p] for p in POWERS]) /
                  np.mean([scores["point_single", p] for p in POWERS]))
    np.testing.assert_allclose(gain, summary["point_relative_gain_percent"], rtol=1e-11, atol=1e-12)
    d = np.stack([scores["point_single", p] - scores["point_multi", p] for p in POWERS])
    bins = []
    for name, series in [*zip(POWERS, d), ("Pooled", d)]:
        blocks = series.reshape(-1, 4, 10).mean(axis=(0, 2))
        bins.append([name, *(f"{1000*x:.4f}" for x in blocks), f"{(series>0).sum()}/{series.size}"])
    require(csv_text(HEADERS["feedback_20s"], bins) == tables["feedback_20s"],
            "The four time bins do not match the profiles")
    return {"different_except_timing": count, "by_table": totals, "frames": len(frames)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="A complete frozen or retrain directory with comparison.json")
    p.add_argument("--output", type=Path, help="Default: a new paper-tables directory in the run")
    p.add_argument("--strict", action="store_true", help="Fail on any non-timing cell change at printed precision")
    args = p.parse_args()
    destination = args.output or args.run / "paper-tables"
    result = build(args.run, destination)
    changed = result["table_differences_excluding_timing"]
    print(f"Relative gain: {result['point_relative_gain_percent']:.6f}%, "
          f"{changed} non-timing cells differ. Inspect {destination / 'differences.csv'}")
    require(not args.strict or changed == 0, "Tables differ at printed precision")
