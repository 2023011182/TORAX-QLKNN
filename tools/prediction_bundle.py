"""Pack the numerical predictions of a completed pipeline run and re-score them.

Use only non-object NumPy arrays. Keep each primary trajectory trimmed at its
true stopping time. The published reference fields and point IDs are not copied.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from audit_experiment import LABELS, POWERS, audit_grid, data
from compare_run import FIXED, RETEST, ORDER, close, primary
from prepare_training import EXP, SOURCE
from rebuild_tables import profile_stats
from verify import digest, require, verify_manifest


MODES = {"primary": "metrics", "fixed": FIXED, "reselected": RETEST}
ORIGINAL = SOURCE / EXP


def trajectories():
    for mode, directory in MODES.items():
        for key in ORDER:
            for mw in POWERS:
                yield mode, key, mw, f"{mode}__{key}__{mw}", f"{directory}/profiles_{key}_{mw}.npz"


def pack(run, destination, grid):
    ex = run / EXP
    require(digest(ex / "checks/locked_models.json") == data(run / "comparison.json")["new_model_lock"],
            "Predictions belong to a different training run")
    records = primary(ex)
    saved = {}
    for mode, key, mw, label, relative in trajectories():
        with np.load(ex / relative, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["reference"], grid[0][mw])
            x = z["prediction"]
            if mode == "primary":
                row = records[key, mw]
                end = row["valid_until_s"]
                require(row["completed"] == (end == 80), "Incorrect primary completion")
                np.testing.assert_array_equal(z["t_s"], np.arange(0, end + 1, 2))
            else:
                end = 80
            require(x.shape == (end // 2 + 1, 25, 3) and x.dtype.kind == "f" and np.isfinite(x).all(),
                    f"Invalid forecast: {label}")
            saved[label] = x
    name = "metrics/point_outputs.npz"
    require(digest(ex / name) == data(ex / "metrics/point_metrics.json")["predictions"], "Point outputs changed")
    with np.load(ex / name, allow_pickle=False) as new, np.load(ORIGINAL / name, allow_pickle=False) as old:
        for k in ("row_id", "common"):
            np.testing.assert_array_equal(new[k], old[k])
        for k in ORDER:
            x = new[k]
            require(x.shape == (4000, 8) and x.dtype.kind == "f" and np.isfinite(x).all(), "Invalid point data")
            saved["pointwise__" + k] = x
    require(destination.suffix == ".npz" and not destination.resolve().is_relative_to(SOURCE),
            "Provide a new .npz file outside the original archive")
    with destination.open("xb") as stream:
        np.savez_compressed(stream, **saved)


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    items = {(r["evaluation"], r["path"], int(r.get("mw") or r["power_mw"])): r for r in rows}
    require(len(rows) == len(items), f"Repeated case in {path.name}")
    return items


def check(folder, grid):
    """Validate completion, all profile deltas, cap-128 scores and point outputs."""
    values, volumes, keep, scales = grid
    archive = primary(ORIGINAL)
    profiles = table(folder / "profile_comparison.csv")
    scores = table(folder / "comparison.csv")
    complete, differences, deviations, steps = 0, [], [], {}
    with np.load(folder / "predictions.npz", allow_pickle=False) as z:
        require(len(z.files) == 80, "Expected 72 coupled and 8 point prediction arrays")
        for mode, key, mw, label, relative in trajectories():
            x = z[label]
            require(1 <= len(x) <= 41 and x.shape[1:] == (25, 3) and np.isfinite(x).all(),
                    f"Invalid forecast: {label}")
            end = 2 * (len(x) - 1)
            np.testing.assert_allclose(x[0], values[mw][0], rtol=1e-13, atol=1e-14)
            row = profiles.pop((mode, LABELS[key], mw))
            with np.load(ORIGINAL / relative, allow_pickle=False) as prior:
                y = prior["prediction"]
            n = min(len(x), len(y))
            expected = [float(row[k]) for k in ("max_dTi_keV", "max_dTe_keV", "max_dne_m3")]
            np.testing.assert_array_equal(np.max(np.abs(x[:n]-y[:n]), axis=(0, 1)), expected)
            require(int(row["shared_end_s"]) == 2*(n-1) and close(x[:n], y[:n]) == bool(int(row["close"])),
                    f"Prefix or tolerance mismatch: {label}")
            if end == 80:
                rmse, trace = profile_stats(x, values[mw], volumes[mw], keep, scales)
            if mode == "primary":
                complete += int(end == 80)
                old = archive[key, mw]
                steps[f"{key}/{mw}"] = end
                if end != old["valid_until_s"] or (end == 80 and not close(trace.mean(), old["solver_score"])):
                    differences.append(f"{key}/{mw}")
            else:
                require(end == 80, "Expected a complete extended run")
                row = scores.pop((mode, LABELS[key], mw))
                target = [float(row[k]) for k in ("ti", "te", "ne", "score")]
                np.testing.assert_allclose([*rmse, trace.mean()], target, rtol=1e-10, atol=1e-12)
        require(not profiles and not scores, "Extra records in CPU tables")
        maxima = {}
        with np.load(ORIGINAL / "metrics/point_outputs.npz", allow_pickle=False) as old:
            for key in ORDER:
                x, y = z["pointwise__" + key], old[key]
                require(x.shape == y.shape == (4000, 8) and np.isfinite(x).all(), "Invalid point data")
                maxima[key] = float(np.abs(x-y).max())
                if not close(x, y):
                    deviations.append(key)
    return dict(primary_completed=complete, primary_differences=sorted(differences), primary_valid_until_s=steps,
                point_outputs=dict(n_values=256000, max_abs_by_path=maxima, differences=deviations))


def confirm(folder, grid, report):
    stats = check(folder, grid)
    for k in ("primary_completed", "primary_differences", "point_outputs"):
        require(stats[k] == report[k], f"Prediction arrays disagree with {k}")
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="A completed pipeline run containing comparison.json")
    args = p.parse_args()
    verify_manifest()
    ref = audit_grid(SOURCE)
    pack(args.run, args.run / "predictions.npz", ref)
    print(json.dumps(confirm(args.run, ref, data(args.run / "comparison.json")), indent=2))
