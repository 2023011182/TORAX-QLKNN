"""Check the two Linux CPU reports against archived profiles, without unpickling."""
import csv
import json

import numpy as np

from audit_experiment import LABELS, POWERS, audit_grid, data
from compare_run import ATOL, RTOL, FIXED, RETEST, ORDER, close, extended
from prepare_training import EXP, SOURCE
from verify import ROOT, digest, require


def check_run(name, summary, references):
    location = ROOT / "provenance/cpu" / name
    require(summary["absolute_tolerance"] == ATOL and summary["relative_tolerance"] == RTOL,
            "Unexpected comparison tolerances")
    require(summary["original_model_lock"] == digest(SOURCE / EXP / "checks/locked_models.json"),
            "CPU report has a different baseline")
    for table in ("comparison.csv", "profile_comparison.csv"):
        path = location / table
        require(summary["tables"][path.relative_to(ROOT).as_posix()] == digest(path), f"Changed: {path}")
    inverse = {LABELS[key]: key for key in ORDER}
    with (location / "comparison.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 48, "Expected two 24-case evaluations")
    counts = {}
    for mode, original in references.items():
        scores, different, deltas = {}, [], []
        for record in rows:
            if record["evaluation"] != mode:
                continue
            key = inverse[record["path"]], int(record["mw"])
            require(key in original and key not in scores, f"Unexpected case: {key}")
            names = ("ti", "te", "ne", "score")
            baseline = [float(record["archived_" + col]) for col in names]
            current = [float(record[col]) for col in names]
            require(np.isfinite(current).all(), f"Nonfinite CPU result for {key}")
            np.testing.assert_allclose(baseline, original[key], rtol=1e-10, atol=1e-12)
            delta = current[-1] - baseline[-1]
            np.testing.assert_allclose(float(record["delta_score"]), delta, atol=1e-16, rtol=1e-12)
            scores[key] = current[-1]
            deltas.append(abs(delta))
            if not close(current, baseline):
                different.append(f"{key[0]}/{key[1]}")
        require(scores.keys() == original.keys(), f"Incomplete {mode} report")
        target = summary[mode]
        require(different == target["differences"], f"Mismatch list disagrees for {mode}")
        require(max(deltas) == target["max_abs_score_difference"], f"Wrong peak for {mode}")
        means = {p: float(np.mean([scores[p, mw] for mw in POWERS])) for p in ORDER}
        for p in ORDER:
            np.testing.assert_allclose(means[p], target["mean_scores"][p], rtol=1e-12, atol=1e-15)
        gain = 100 * (1 - means["point_multi"] / means["point_single"])
        np.testing.assert_allclose(gain, target["point_relative_gain_percent"], atol=1e-10, rtol=0)
        counts[mode] = {"matching_cases": len(scores) - len(different), "cases": len(scores),
                        "point_relative_gain_percent": gain}
    with (location / "profile_comparison.csv").open(encoding="utf-8", newline="") as stream:
        traces = list(csv.DictReader(stream))
    ids = [f"{row['evaluation']}/{inverse[row['path']]}/{row['power_mw']}" for row in traces]
    require(len(ids) == summary["profile_check"]["cases"] == 72 and
            set(ids) == {f"{mode}/{p}/{mw}" for mode in ("primary", *references)
                         for p in ORDER for mw in POWERS}, "Missing or repeated profile")
    outside = [key for key, row in zip(ids, traces) if row["close"] == "0"]
    require(outside == summary["profile_check"]["differences"], "Profile report disagrees")
    require(all(row["close"] in ("0", "1") and 0 <= int(row["shared_end_s"]) <= 80
                and (row["evaluation"] == "primary" or int(row["shared_end_s"]) == 80)
                for row in traces), "Bad profile coverage")
    return counts


def check(grid):
    report = data(ROOT / "provenance/reproduction.json")
    require(report["archive_manifest_sha256"] == digest(ROOT / "provenance/coursework.sha256"),
            "CPU verification belongs to a different archive")
    refs = {mode: extended(SOURCE / EXP, folder, grid) for mode, folder in
            (("fixed", FIXED), ("reselected", RETEST))}
    results = {name: check_run(name, report[name], refs) for name in ("frozen", "retrain")}
    grids = report["transport_replay"]["grids"]
    require(len(grids) == 14 and sum(x["integrated_steps"] for x in grids) == 70881 and
            {(x["power_MW"], x["grid"]) for x in grids} ==
            {(p, g) for p in range(17, 24) for g in ("coarse", "fine")} and
            all(x["end_s"] == 80 and x["close_at_1e_minus_7"] and
                len(x["max_relative_l2"]) == 5 and max(x["max_relative_l2"].values()) < 1e-7
                for x in grids), "Missing or incorrect transport replay record")
    return results


if __name__ == "__main__":
    print(json.dumps(check(audit_grid(SOURCE)), indent=2, allow_nan=False))
