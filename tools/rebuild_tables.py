"""Recreate the six paper tables from observations, solver records and predictions.

All numeric rows are computed before reading any expected table. The published
CSV files serve only as regression tests. Timing columns use the original runs.
"""
import csv
import io
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from audit_experiment import COLUMNS, LABELS, POWERS, ROOT, data, require

ORDER = ("official", "point", "official_single", "official_multi", "point_single",
         "point_multi", "random_single", "random_multi")
HEADERS = {
    "reference_grid_checks": "power_mw coarse_steps fine_steps full_ti_pct full_te_pct full_ne_pct scored_all_pct scored_saved_pct",
    "validation_19mw": "path completed best_score accepted_training_steps",
    "test_16_by_power": "power_mw path last_scored_s ti_kev te_kev ne_1e19_m3 steps retries runtime_ms",
    "random_128_retest": "power_mw method original_last_scored_s original_stop_s original_target_s peak_steps final_s score",
    "test_128_mean": "path completed ti_kev te_kev ne_1e19_m3 score",
    "feedback_20s": "power_mw delta_02_20_x1e3 delta_22_40_x1e3 delta_42_60_x1e3 delta_62_80_x1e3 frames_multi_better",
}


def csv_text(header, rows):
    f = io.StringIO(newline="")
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(header.split())
    writer.writerows(rows)
    return f.getvalue()


def render(rows):
    """Compare every output field at the precision reported in the paper."""
    require(set(rows) == set(HEADERS), "Expected six tables")
    payload = {}
    for key, header in HEADERS.items():
        text = csv_text(header, rows[key])
        target = ROOT / "results/paper" / (key + ".csv")
        expected = list(csv.reader(io.StringIO(target.read_text(encoding="utf-8-sig"))))
        actual = list(csv.reader(io.StringIO(text)))
        require(len(actual) == len(expected), f"{key}: row count changed")
        for i, (new, old) in enumerate(zip(actual, expected)):
            require(new == old, f"{key}: row {i+1} differs: {new} vs {old}")
        payload[key + ".csv"] = text
    print(f"OK  Regenerated {sum(len(r) for r in rows.values())} rows across six tables, every reported field matches")
    return payload


def grid_rows(root):
    for p in range(17, 24):
        d = root / "qlk_reference/deliverables" / f"{p}MW"
        with (np.load(d / "coarse_all_steps.npz", allow_pickle=False) as lo,
              np.load(d / "fine_all_steps.npz", allow_pickle=False) as hi,
              np.load(d / "reference_2s.npz", allow_pickle=False) as ref):
            coarse, fine = lo["t_s"], hi["t_s"]
            frames = np.isin(coarse, ref["t_s"])
            rho = ref["rho"]
            core = (rho >= .25) & (rho < .90)
            row = [p, len(coarse)-1, len(fine)-1]
            for keep in (np.ones_like(rho, dtype=bool), core):
                vol = lo["volume_m3"][:, keep]
                deltas = []
                for k in COLUMNS:
                    y = hi[k][::2, keep]
                    err = lo[k][:, keep] - y
                    deltas.append(100 * np.sqrt((vol*err**2).sum(1)/(vol*y**2).sum(1)))
                ratios = np.stack(deltas)
                if keep.all():
                    row.extend(f"{f:.3f}" for f in ratios.max(axis=1))
                else:
                    row.extend(f"{f:.3f}" for f in (ratios.max(), ratios[:, frames].max()))
            yield row


def validation_rows(ex):
    for path in ORDER[2:]:
        start, method = path.split("_")
        history = data(ex / "runs" / start / "history.json")
        n = sum(sum(r[method]["accepted"]) for r in history)
        reports = [data(ex / "validation/reselect128_ADYL01" / f"{path}_{i:03d}.json")
                   for i in range(0, 121, 20)]
        scores = [item["score"] for item in reports if item["valid_to"] == 80]
        yield [LABELS[path], f"{len(scores)}/{len(reports)}", f"{min(scores):.6f}", n]


def profile_stats(prediction, ref, volumes, keep, scale):
    require(prediction.shape == ref.shape, "Incomplete trajectory")
    weights = volumes[1:, keep]
    weights = weights / weights.sum(axis=1, keepdims=True)
    err = (prediction[1:] - ref[1:])[:, keep]
    mse = np.sum(err**2 * weights[..., None], axis=1)
    rmse = np.sqrt(mse.mean(axis=0)) / [1., 1., 1e19]
    trace = (mse / scale**2).mean(axis=1)
    return rmse, trace


def compute(root, grid):
    ref, volumes, keep, scales = grid
    ex = root / "qlk_experiments"
    m = ex / "metrics"
    cap = m / "step_count_diagnostic"
    details = {(r["path"], r["mw"]): r for r in data(cap / "summary.json")["records"]}
    rows = {key: [] for key in HEADERS}
    rows["reference_grid_checks"] = list(grid_rows(root))
    rows["validation_19mw"] = list(validation_rows(ex))
    samples, scores = defaultdict(list), {}
    traces = []
    for p in POWERS:
        for k in ORDER:
            key = f"{k}_{p}"
            runs = data(m / ("free_" + key + ".json"))["runs"]
            first = runs[0]
            t = first["valid_until_s"]
            name = f"profiles_{key}.npz"
            rmse16, ms = [""] * 3, ""
            if first["complete"]:
                with np.load(m / name, allow_pickle=False) as z:
                    rmse, _ = profile_stats(z["prediction"], ref[p], volumes[p], keep, scales)
                rmse16 = [f"{v:.4f}" for v in rmse]
                ms = f"{1000 * median(r['seconds'] for r in runs):.2f}"
            rows["test_16_by_power"].append([p, LABELS[k], t, *rmse16, first["n_steps"], first["retries"], ms])
            with np.load(cap / name, allow_pickle=False) as z:
                rmse, trace = profile_stats(z["prediction"], ref[p], volumes[p], keep, scales)
            scores[k, p] = trace
            samples[k].append([*rmse, trace.mean()])
            traces.extend((p, LABELS[k], t2, f"{v:.15g}") for t2, v in enumerate(trace, 1))
            if k.startswith("random_"):
                end = first["steps"][-1]
                aux = details[k, p]
                rows["random_128_retest"].append([
                    p, k.split("_")[1] + "-step", t, f"{end['t']:.3f}", int(end["target"]),
                    max(r["accepted"] for r in aux["history"]), aux["updated_end_s"], f"{trace.mean():.5f}"])
    for k in ORDER:
        n = len(samples[k])
        avg = np.mean(samples[k], axis=0)
        rows["test_128_mean"].append([LABELS[k], f"{n}/{len(POWERS)}",
                                      *(f"{v:.5f}" for v in avg[:3]), f"{avg[3]:.6f}"])
    differences = np.stack([scores["point_single", p] - scores["point_multi", p] for p in POWERS])
    for key, x in [*zip(POWERS, differences), ("Pooled", differences)]:
        blocks = x.reshape(-1, 4, 10).mean(axis=(0, 2))
        rows["feedback_20s"].append([key, *(f"{v*1000:.4f}" for v in blocks), f"{np.sum(x>0)}/{x.size}"])
    return rows, [(p, label, 2*i, value) for p, label, i, value in traces]
