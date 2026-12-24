"""Compare NEW coupled solver outputs to the archived runs without overwriting either."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_experiment import LABELS, POWERS, audit_grid, data
from prepare_training import EXP, SOURCE, confirm_selection
from rebuild_tables import ORDER, csv_text, profile_stats
from verify import ROOT, digest, require, verify_manifest

FIXED = "metrics/step_count_diagnostic"
RETEST = "validation/reselect128_ADYL01/retest"
ATOL = 1e-9
RTOL = 1e-7


def close(a, b):
    return bool(np.allclose(a, b, rtol=RTOL, atol=ATOL))


def primary(ex):
    runs = data(ex / "metrics/trajectory_metrics.json")["results"]
    require(len(runs) == 24, "Missing primary evaluation records")
    return {(r["path"], r["MW"]): r for r in runs}


def extended(ex, rel, grid):
    values, volumes, keep, scales = grid
    directory = ex / rel
    summary = data(directory / "summary.json")
    require(summary["lock"] == digest(ex / "checks/locked_models.json"), "Different model set")
    records = {(r["path"], r["mw"]): r for r in summary["records"]}
    require(len(records) == 24, "Missing 128-step evaluations")
    out = {}
    for path in ORDER:
        for power in POWERS:
            row = records[path, power]
            file = directory / f"profiles_{path}_{power}.npz"
            require(digest(file) == row["prediction_sha"], f"Profile hash: {file}")
            require(row["updated_end_s"] == 80, f"Stopped before 80 s: {file}")
            with np.load(file, allow_pickle=False) as z:
                np.testing.assert_array_equal(z["reference"], values[power])
                rmse, trace = profile_stats(z["prediction"], values[power], volumes[power], keep, scales)
            np.testing.assert_allclose(rmse, row["rmse"], rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(trace.mean(), row["score"], rtol=1e-10, atol=1e-12)
            out[path, power] = (*rmse, trace.mean())
    return out


def point_outputs(current, archive):
    """Compare all eight networks on all held-out rows, keeping path labels."""
    paths = [e / "metrics/point_outputs.npz" for e in (current, archive)]
    for e, file in zip((current, archive), paths):
        require(digest(file) == data(e / "metrics/point_metrics.json")["predictions"],
                f"Changed point outputs: {file}")
    deltas = {}
    different = []
    with np.load(paths[0], allow_pickle=False) as now, np.load(paths[1], allow_pickle=False) as old:
        for key in ("row_id", "common"):
            np.testing.assert_array_equal(now[key], old[key], err_msg=key)
        for path in ORDER:
            a, b = now[path], old[path]
            require(a.shape == b.shape == (4000, 8) and np.isfinite(a).all(), f"Invalid output: {path}")
            deltas[path] = float(np.max(np.abs(a-b)))
            if not close(a, b):
                different.append(path)
    return {"n_values": 256000, "max_abs_by_path": deltas, "differences": different}


def validation(current, archive):
    """Compare validation histories; include incomplete forecasts, not just best scores."""
    snapshots = [data(e / "validation/reselect128_ADYL01/summary.json") for e in (current, archive)]
    new, old = snapshots
    require(set(new["selected"]) == set(old["selected"]) == set(ORDER), "Missing selection")
    changes = {key: [new["selected"][key]["file"], old["selected"][key]["file"]]
               for key in ORDER if new["selected"][key]["file"] != old["selected"][key]["file"]}
    early, expanded = [], []
    for path in ORDER:
        if path in ("point", "official"):
            continue
        init, mode = path.split("_")
        for step in range(0, 121, 20):
            name = f"{path}_{step:03d}"
            a, b = (data(e / f"runs/{init}/val_{mode}_{step:03d}.json") for e in (current, archive))
            if (a["complete"] != b["complete"] or a["valid_until_s"] != b["valid_until_s"]
                    or (a["complete"] and not close(a["score"], b["score"]))):
                early.append(name)
            r, s = (d["results"][name] for d in snapshots)
            if not close(r["score"], s["score"]):
                expanded.append(name)
    return {"candidates_per_limit": 42, "cap16_differences": early, "cap128_differences": expanded,
            "cap128_choice_changes_new_vs_original": changes}


def profile_comparison(current, archive, rel, key, power, end):
    """Compare fields over the common valid prefix; padding after failure is not a prediction."""
    paths = [e / rel / f"profiles_{key}_{power}.npz" for e in (current, archive)]
    with np.load(paths[0], allow_pickle=False) as a, np.load(paths[1], allow_pickle=False) as b:
        np.testing.assert_array_equal(a["reference"], b["reference"])
        nt = int(end // 2) + 1
        x, y = a["prediction"][:nt], b["prediction"][:nt]
        require(x.shape == y.shape == (nt, 25, 3) and np.isfinite(x).all(), "Invalid prefix")
        return close(x, y), np.max(np.abs(x-y), axis=(0, 1)).tolist()


def all_profiles(current, archive, new, old):
    mismatches = []
    rows = []
    for name, rel in (("primary", "metrics"), ("fixed", FIXED), ("reselected", RETEST)):
        for key in ORDER:
            for power in POWERS:
                end = 80
                if name == "primary":
                    end = min(new[key, power]["valid_until_s"], old[key, power]["valid_until_s"])
                ok, deltas = profile_comparison(current, archive, rel, key, power, end)
                if not ok:
                    mismatches.append(f"{name}/{key}/{power}")
                rows.append([name, LABELS[key], power, end, int(ok), *deltas])
    return {"cases": len(rows), "differences": mismatches}, rows


def compare(out, strict=False):
    out = out.resolve(strict=True)
    require(not (out.is_relative_to(ROOT) or ROOT.is_relative_to(out)), "Use a separate result directory")
    verify_manifest()
    confirm_selection(out)
    ex, orig = out / EXP, SOURCE / EXP
    grid = audit_grid(SOURCE)
    new, old = primary(ex), primary(orig)
    bad = [f"{key}/{mw}" for key, mw in sorted(new)
           if new[key, mw]["completed"] != old[key, mw]["completed"] or
           new[key, mw]["valid_until_s"] != old[key, mw]["valid_until_s"] or
           (new[key, mw]["completed"] and not close(new[key, mw]["solver_score"], old[key, mw]["solver_score"]))]
    locks = [data(e / "checks/locked_models.json")["paths"] for e in (ex, orig)]
    change = {p: [a["update"], b["update"]] for p, a in locks[0].items()
              if (b := locks[1][p])["update"] != a["update"]}
    report = {"new_model_lock": digest(ex / "checks/locked_models.json"),
              "original_model_lock": digest(orig / "checks/locked_models.json"),
              "primary_completed": sum(int(r["completed"]) for r in new.values()),
              "primary_differences": bad, "step_changes_new_vs_original": change,
              "absolute_tolerance": ATOL, "relative_tolerance": RTOL}
    report["point_outputs"] = point_outputs(ex, orig)
    val = report["validation"] = validation(ex, orig)
    report["profile_check"], raw = all_profiles(ex, orig, new, old)
    header = "evaluation path power_mw shared_end_s close max_dTi_keV max_dTe_keV max_dne_m3"
    (out / "profile_comparison.csv").write_text(csv_text(header, raw), encoding="utf-8")
    rows = []
    for method, rel in (("fixed", FIXED), ("reselected", RETEST)):
        actual, expected = extended(ex, rel, grid), extended(orig, rel, grid)
        scores = {}
        mismatch = []
        for p in ORDER:
            for mw in POWERS:
                a, b = actual[p, mw], expected[p, mw]
                rows.append([method, LABELS[p], mw, *a, *b, a[-1] - b[-1]])
                if not close(a, b):
                    mismatch.append(f"{p}/{mw}")
            scores[p] = float(np.mean([actual[p, mw][-1] for mw in POWERS]))
        gain = 100 * (1 - scores["point_multi"] / scores["point_single"])
        report[method] = {"mean_scores": scores, "point_relative_gain_percent": gain,
                          "differences": mismatch, "max_abs_score_difference":
                              float(max(abs(actual[k][-1] - expected[k][-1]) for k in actual))}
        print(f"{method}: 24 trajectories; {len(mismatch)} outside tolerance; gain {gain:.6f}%")
    report["matched"] = not (change or bad or report["fixed"]["differences"] or report["reselected"]["differences"]
                             or val["cap128_choice_changes_new_vs_original"] or val["cap16_differences"]
                             or val["cap128_differences"] or report["point_outputs"]["differences"]
                             or report["profile_check"]["differences"])
    table = csv_text("evaluation path mw ti te ne score archived_ti archived_te archived_ne archived_score delta_score", rows)
    (out / "comparison.csv").write_text(table, encoding="utf-8")
    (out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("MATCH" if report["matched"] else "REVIEW DIFFERENCES", out / "comparison.json")
    require(not strict or report["matched"], "Numerical or selection differences. See comparison.json.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--strict", action="store_true", help="Fail on differences outside stated tolerances")
    args = parser.parse_args()
    compare(args.out, args.strict)
