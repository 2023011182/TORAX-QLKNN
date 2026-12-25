"""Check the two Linux CPU reports against archived profiles, without unpickling."""
import csv
import json

import numpy as np

import prediction_bundle
import report_run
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
    for table in ("comparison.csv", "profile_comparison.csv", "predictions.npz"):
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


def check_training(report):
    import check_training_repeat as repeat

    table = ROOT / "provenance/cpu/repeats.json"
    require(report["training_repeat"]["digest"] == digest(table), "Training repeat report changed")
    receipts = data(table)
    original = repeat.collect(SOURCE)
    first, second = receipts["runs"]
    require(first["model_lock"] == report["retrain"]["new_model_lock"], "Different first CPU fit")
    require(first["selected"] == report["selected_parameters"]["cpu"] and
            original["selected"] == report["selected_parameters"]["published"], "Unexpected selections")
    observed = repeat.compare(first, second)
    require(observed == receipts["summary"] == report["training_repeat"]["cpu_vs_cpu"],
            "CPU repeat comparison differs from receipt")
    earlier = repeat.compare(original, first)
    require(earlier == report["training_repeat"]["original_vs_cpu"], "Original comparison changed")
    return {"original_vs_cpu": earlier, "cpu_vs_cpu": observed}


def check_diagnostics(report, name):
    diagnostics = report["additional_diagnostics"][name]
    require(diagnostics["published_model_lock"] == report[name]["original_model_lock"] and
            diagnostics["current_model_lock"] == report[name]["new_model_lock"] and
            (diagnostics["atol"], diagnostics["rtol"]) == (ATOL, RTOL),
            "Unexpected weights or tolerances in the diagnostic comparison")
    groups = diagnostics["groups"]
    for key, total in {"gradient_windows": 351, "gradient_statistics": 3, "profiles": 264,
                       "sensitivity": 42, "crossings": 3, "horizons": 24}.items():
        r = groups[key]
        require(r["original"] == total == r["common"] + len(r["only_in_original"]) and
                r["current"] == r["common"] + len(r["only_in_current"]) and
                len(set(r["different"])) == len(r["different"]) <= r["common"],
                f"Incorrect diagnostic counts: {key}")
        require(r["matched"] == (total == r["current"] == r["common"] and not r["different"]),
                f"Unexpected match status: {key}")
    require(groups["horizon_arrays"]["checked"] == 64 and
            diagnostics["matched"] == all(r["matched"] for r in groups.values()),
            "Mismatched diagnostic summary")
    return {k: {"compared": v.get("common", v.get("checked")), "out_of_tolerance": len(v["different"]),
                "only_in_original": len(v.get("only_in_original", [])),
                "only_in_current": len(v.get("only_in_current", []))}
            for k, v in groups.items()}


def check_preliminary(report):
    import check_standalone
    import replay_development

    cold = report["standalone_17MW_6s"]
    require(all(cold[k] == v for k, v in check_standalone.checks().items())
            and cold["input_sha256"] == digest(check_standalone.COLD / "parameters.json")
            and cold["binary_sha256"] == report["build"]["binaries"]["QuaLiKiz"],
            "Incorrect standalone 17 MW record")
    proof = report["preliminary_calibration"]
    point = proof["point"]
    require(point["validation_fields"] == 54 and point["close"]
            and point["selection"]["selected_update"] == 975 and
            not point["selection"]["test_labels_used"], "Incomplete validation of preliminary fit")
    require(proof["calibration"]["archived"] == replay_development.calibration(replay_development.FIRST),
            "Different calibration baseline")
    return {"validation_fields": point["validation_fields"], "max_validation_delta": point["maximum_validation_delta"],
            "standalone_17MW_relative_percent": cold["relative_percent"]}


def check_live(build):
    from live_segments import FIELDS
    import check_worker_history as worker

    home = ROOT / "provenance/reference/live20"
    log = data(home / "check.json")
    grid = SOURCE / "qlk_reference/deliverables/20MW/coarse_all_steps.npz"
    require((log["power_MW"], log["grid"], log["mpi_ranks"]) == (20, "coarse", 2)
            and log["grid_sha256"] == digest(grid)
            and log["driver_sha256"] == build["binaries"]["qlk_repeat"]
            and log["block_ends"] == [1, 2, 4, 5, 7] and log["forward_runs"] == [[0, 1], [1, 2], [2, 5], [5, 7]],
            "Unexpected live solver record")
    for k in ("live_segments.py", "replay_reference.py", "run_stage.py"):
        require(log["scripts"][k] == digest(ROOT / "tools" / k), "Solver script changed")
    for k in ("continuous", "resumed"):
        require(digest(home / (k + ".npz")) == log["state_file_sha256"][k] and
                0 <= log["maximum_residual"][k] <= 1e-8, "Invalid live replay")
    meta = data(home / "order.json")
    require(meta["driver_sha256"] == log["driver_sha256"] and meta["cores"] == log["mpi_ranks"],
            "Changed worker build or core count")
    record, _ = worker.read_control()
    require(record["driver"].item() == log["driver_sha256"], "Different control executable")
    order = worker.check_probe(home)
    count = 0
    errors = {}
    with (np.load(home / "continuous.npz", allow_pickle=False) as a,
          np.load(home / "resumed.npz", allow_pickle=False) as b,
          np.load(grid, allow_pickle=False) as ref):
        np.testing.assert_array_equal(a["t_s"], ref["t_s"][:8])
        np.testing.assert_array_equal(a["t_s"], log["time_s"])
        for k in ("t_s", *FIELDS):
            np.testing.assert_array_equal(a[k], b[k])
            require(np.isfinite(a[k]).all() and log["max_abs_delta"][k] == 0, f"Bad values: {k}")
            if k == "t_s":
                continue
            y = ref[k][:8]
            count += y.size
            errors[k] = float((np.linalg.norm(a[k]-y, axis=1) / np.linalg.norm(y, axis=1)).max())
            np.testing.assert_allclose(errors[k], log["max_relative_l2_vs_archive"][k], rtol=1e-8, atol=1e-15)
    require(count == log["profile_values"] == 1008, "Incomplete live record")
    return {"identical_profile_values": count, "max_relative_l2_vs_archive": max(errors.values()),
            "through_s": log["time_s"][-1], "worker_control": order}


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
    for name in ("frozen", "retrain"):
        details = prediction_bundle.confirm(ROOT / "provenance/cpu" / name, grid, report[name])
        results[name]["primary_valid_until_s"] = details["primary_valid_until_s"]
        results[name]["printed_tables"] = report_run.check_saved(ROOT / "provenance/cpu" / name, grid, report[name])
    results["training_repeat"] = check_training(report)
    results["additional_diagnostics"] = {k: check_diagnostics(report, k) for k in ("frozen", "retrain")}
    results["development"] = check_preliminary(report)
    results["live_restart"] = check_live(report["build"])
    return results


if __name__ == "__main__":
    print(json.dumps(check(audit_grid(SOURCE)), indent=2, allow_nan=False))
