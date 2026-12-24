"""Recompute the manuscript's six tables from trusted hashes and numeric arrays.

Requires NumPy only. The program is read-only. It never unpickles solver states,
weight files or optimizer states and never imports code from the experiment.
"""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict
from hashlib import sha256

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ("T_i_keV", "T_e_keV", "n_e_m3")
POWERS = (17, 21, 23)
LABELS = {
    "official": "Pretrained", "point": "Pretrained + pointwise",
    **{f"{base}_{method}": f"{title} + {method}-step"
       for base, title in (("point", "Pretrained + pointwise"), ("official", "Pretrained"), ("random", "Random"))
       for method in ("single", "multi")},
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def data(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(name):
    with (ROOT / "results" / "paper" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def close(actual, expected, note):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12, err_msg=note)


def rounded(value, field):
    require(bool(field), "Unexpected blank numeric field")
    places = len(field.partition(".")[2])
    require(abs(float(value) - float(field)) <= .500001 * 10**(-places),
            f"Computed {value}, expected {field}")


def checked(root, path, expected):
    p = path.resolve()
    require(p.is_relative_to(root) and p.is_file(), f"Missing or external file: {path}")
    require(digest(p) == expected, f"SHA-256 mismatch: {path}")


def audit_evidence(root):
    ex = root / "qlk_experiments"
    ref = root / "qlk_reference" / "deliverables"
    record = data(ROOT / "provenance/study.json")["evidence"]
    checked(root, root / record["manifest"], record["sha256"])
    m = data(root / record["manifest"])
    mapped = set()
    for src in m["sources"].values():
        for name, info in src["files"].items():
            checked(root, root / name, info["sha256"])
            require((root / name).stat().st_size == info["bytes"], name)
            mapped.add(name)
    require(len(mapped) == 144, "Unexpected number of original evidence files")
    for key, val in m["figures"].items():
        checked(root, ex / "figures_print" / (key + ".pdf"), val["sha"])
    checked(root, ex / "src/paper_provenance_v3.py", m["driver"])
    checked(root, ex / "checks/locked_models.json", m["checkpoints"])
    checked(root, ex / "checks/ready_for_training.json", m["gate"])
    alt = ex / "validation/reselect128_ADYL01"
    confirm = data(alt / "retest/summary.json")
    checked(root, alt / "validate.py", data(alt / "summary.json")["driver"])
    checked(root, alt / "retest.py", confirm["driver"])
    checked(root, alt / "summary.json", confirm["validation"])
    require((alt / "selection.sha256").read_text().split() == [confirm["validation"], "summary.json"],
            "Validation signature")
    with (ROOT / "provenance/evidence.csv").open(encoding="utf-8-sig") as f:
        paths = {row["path"] for row in csv.DictReader(f)} | {record["manifest"]}
    require(len(paths) == 150 and all((root / name).is_file() for name in paths), "Incomplete evidence index")
    gate = data(ex / "checks/ready_for_training.json")["numerics"]
    counts = [0, 0]
    for p in range(17, 24):
        d = ref / f"{p}MW"
        checked(root, d / "SHA256SUMS", gate[str(p)]["manifest"])
        for line in (d / "SHA256SUMS").read_text().splitlines():
            value, name = line.split(maxsplit=1)
            checked(root, d / name, value)
            counts[0] += 1
        provenance = data(d / "provenance.json")
        here = root / Path(provenance["base_directory"]).name
        for name, value in provenance["hashes"].items():
            checked(root, here / name, value)
            counts[1] += 1
    require(counts == [98, 248], f"Reference checks: {counts}")
    print("OK  150 evidence paths, 144 original digests, 11 figure PDFs, 98 data and 248 provenance checks")


def audit_grid(root):
    values, volumes = {}, {}
    grid = table("reference_grid_checks")
    for row in grid:
        power = int(row["power_mw"])
        d = root / "qlk_reference/deliverables" / f"{power}MW"
        val = data(d / "validation.json")
        require(val["complete"] and val["passed_to_end"] and val["end_s"] == 80, str(d))
        with (np.load(d / "coarse_all_steps.npz", allow_pickle=False) as lo,
              np.load(d / "fine_all_steps.npz", allow_pickle=False) as hi,
              np.load(d / "reference_2s.npz", allow_pickle=False) as ref):
            tl, th = lo["t_s"], hi["t_s"]
            require((len(tl)-1, len(th)-1) == (int(row["coarse_steps"]), int(row["fine_steps"])), str(d))
            require(np.all(np.diff(th) > 0) and len(th) == 2 * len(tl) - 1, str(d))
            close(tl, th[::2], "time alignment")
            np.testing.assert_array_equal(ref["t_s"], np.arange(0, 81, 2))
            close(ref["P_aux_W"], power * 1e6, "auxiliary heating")
            frames = np.flatnonzero(np.isin(tl, ref["t_s"]))
            np.testing.assert_array_equal(tl[frames], ref["t_s"])
            rho = ref["rho"]
            keep = (rho >= .25) & (rho < .90)
            require(len(rho) == 25 and int(keep.sum()) == 16, "rho grid")
            vols = lo["volume_m3"]
            require(np.min(vols) > 0, "Non-positive cell volume")
            close(hi["volume_m3"][::2], vols, "volume mismatch")
            close(ref["volume_m3"], vols[frames], "volume at export times")
            y = np.stack([ref[k] for k in COLUMNS], axis=2)
            require(y.shape == (41, 25, 3) and np.isfinite(y).all() and np.min(y) > 0, str(d))
            for c in COLUMNS + ("psi_Wb", "q_face"):
                np.testing.assert_array_equal(hi[c][2 * frames], ref[c])
            values[power] = y
            volumes[power] = ref["volume_m3"]
            for mask in (np.ones(25, bool), keep):
                weights = vols[:, mask]
                ratios = []
                for c in COLUMNS:
                    a = lo[c][:, mask]
                    b = hi[c][::2, mask]
                    ratios.append(100 * np.sqrt((weights*(a-b)**2).sum(1) / (weights*b**2).sum(1)))
                ratio = np.stack(ratios)
                if mask.all():
                    require(ratio.max() < 1, f"{power} MW global convergence")
                    for key, v in zip(("full_ti_pct", "full_te_pct", "full_ne_pct"), ratio.max(axis=1)):
                        rounded(v, row[key])
                else:
                    rounded(ratio.max(), row["scored_all_pct"])
                    rounded(ratio[:, frames].max(), row["scored_saved_pct"])
    require(set(values) == set(range(17, 24)), "Power split incomplete")
    scales = np.stack([values[p][:, keep] for p in (18, 20, 22)]).std(axis=(0, 1, 2))
    print("OK  7 reference trajectories, 287 exported frames. Recomputed time-refinement table")
    return values, volumes, keep, scales


def audit_points(root):
    ex = root / "qlk_experiments"
    protocol = data(ex / "configs/comparison_protocol.json")
    metric = data(ex / "metrics/point_metrics.json")
    test = root / "data/point_test.npz"
    pred = ex / "metrics/point_outputs.npz"
    checked(root, test, metric["source"])
    checked(root, pred, metric["predictions"])
    seen, groups = set(), set()
    for split, n, ng in (("train", 6653, 298), ("val", 3247, 141), ("test", 4000, 170)):
        path = root / "data" / f"point_{split}.npz"
        checked(root, path, protocol["points"][split]["hash"])
        with np.load(path, allow_pickle=False) as rec:
            require(rec["X"].shape == (n, 9) and rec["Y"].shape == (n, 8), split)
            ids = set(rec["row_id"].tolist())
            keys = set(map(tuple, rec["grid_indices"][:, [0, 4, 5, 6, 7, 8]]))
            require(len(ids) == n and len(keys) == ng, f"Wrong groups in {split}")
            require(not (seen & ids or groups & keys), f"Point split overlap in {split}")
            seen.update(ids)
            groups.update(keys)
    channels = {(r["path"], r["channel"]): r for r in metric["channels"] if r["subset"] == "all"}
    with np.load(test, allow_pickle=False) as labels, np.load(pred, allow_pickle=False) as saved:
        np.testing.assert_array_equal(labels["row_id"], saved["row_id"])
        case = {k: saved[k] for k in LABELS}
        common = (labels["mask"].astype(bool) & np.isfinite(labels["Y"])
                  & np.all([np.isfinite(a) for a in case.values()], axis=0))
        np.testing.assert_array_equal(common, saved["common"])
        for key, y in case.items():
            for i, col in enumerate(labels["output_names"].tolist()):
                valid = common[:, i]
                err = (y[valid, i] - labels["Y"][valid, i])
                reported = channels[key, col]
                require(len(err) == reported["n"] > 0, key)
                close(np.sqrt(np.mean(err**2))/labels["scales"][i], reported["nRMSE"], key)
    print("OK  6,653/3,247/4,000 disjoint point samples. Recomputed 64 channel errors")


def audit_training(root, scales):
    ex = root / "qlk_experiments"
    checks, metrics = ex / "checks", ex / "metrics"
    inputs = data(checks / "input_hashes.json")
    require(len(inputs) == 38, "Training input count")
    for name, expected in inputs.items():
        checked(root, ex / name, expected)
    models = data(checks / "locked_models.json")
    for name, expected in models["sources"].items():
        checked(root, ex / "src" / (name + ".py"), expected)
    for key, name in (("gradient", "checks/derivative_report.json"), ("protocol", "configs/comparison_protocol.json"),
                      ("schedule", "checks/paired_schedule.npz")):
        checked(root, ex / name, models[key])
    for unit in models["paths"].values():
        checked(root, ex / unit["snapshot"]["file"], unit["snapshot"]["digest"])
    for unit in data(checks / "initialization.json")["weights"].values():
        checked(root, ex / unit["file"], unit["digest"])
    point = data(ex / "results/B_training.json")
    checked(root, ex / "weights/B.pkl", point["B_checkpoint_sha256"])
    require(point["selected"]["best_update"] == 975 and point["selected"]["lr"] == 3e-5, "Point selection")
    checked(root, checks / "locked_models.json", data(metrics / "selection_seal.json")["locked"])
    checked(root, metrics / "selection_seal.json", data(metrics / "trajectory_metrics.json")["hash"])
    windows = data(checks / "training_windows.json")
    close(scales, windows["scales"], "Normalization uses training powers")
    train = [w for w in windows["windows"] if w["group"] == "train"]
    expect = {(p, t, t + 2, t + 4) for p in (18, 20, 22) for t in range(0, 78, 2)}
    require(len(train) == 117 and {(w["power"], w["t0"], w["t1"], w["t2"]) for w in train} == expect, "Window split")
    rng = np.random.default_rng(20261210)
    order = np.concatenate([rng.permutation(117) for _ in range(2)])[:120]
    with np.load(checks / "paired_schedule.npz", allow_pickle=False) as sched:
        np.testing.assert_array_equal(sched["windows"], order)
        np.testing.assert_array_equal(sched["point"], rng.integers(0, 6653, (120, 256)))
    paper = {r["path"]: r for r in table("validation_19mw")}
    cap = data(ex / "validation/reselect128_ADYL01/summary.json")
    checked(root, checks / "locked_models.json", cap["original_lock"])
    require(len(cap["results"]) == 42, "Expected all 42 higher-cap reports")
    for k, snap in cap["selected"].items():
        require(snap == models["paths"][k]["snapshot"], f"Changed selection for {k}")
    for start in ("official", "point", "random"):
        d = ex / "runs" / start
        checked(root, d / "result.json", models["results"][start])
        history = data(d / "history.json")
        require(len(history) == 120 and (d/"resume.pkl").stat().st_size > 0, start)
        for i, r in enumerate(history):
            w = train[order[i]]
            require((r["index"], r["update"], r["power"], r["start_s"]) ==
                    (order[i], i+1, w["power"], w["t0"]), "Window order")
            for method in ("single", "multi"):
                a = r[method]
                require(a["success"] and np.isfinite([a["loss"], a["grad"]]).all(), method)
                close([sum(dt) for dt in a["dt"]], [2., 2.], "Physical forecast horizon")
        for method in ("single", "multi"):
            key = start + "_" + method
            validators = []
            for step in range(0, 121, 20):
                report = data(d / f"val_{method}_{step:03d}.json")
                snap = report["snapshot"]
                checked(root, ex / snap["file"], snap["digest"])
                require(report["power"] == 19 and report["update"] == step, key)
                # The paper reports the 128-step validation rerun, not the original cap of 16.
                extended = cap["results"][f"{key}_{step:03d}"]
                checked(root, d / f"val_{method}_{step:03d}.json", extended["standard"])
                if report["complete"]:
                    close(extended["score"], report["score"], "Common completed validations")
                if extended["valid_to"] == 80:
                    require(all(rec["converged"] for rec in extended["steps"]), f"Failed step for {key}")
                    validators.append((extended["score"], step))
            expected = paper[LABELS[key]]
            require(expected["completed"] == f"{len(validators)}/7", key)
            rounded(min(validators)[0], expected["best_score"])
            require(min(validators)[1] == models["paths"][key]["update"], key)
            require(sum(sum(r[method]["accepted"]) for r in history) == int(expected["accepted_training_steps"]), key)
    print("OK  38 inputs, 8 locked models, 117 training windows and 42 validation checkpoints")


def audit_tests(root, grid):
    ref, volumes, keep, scales = grid
    ex = root / "qlk_experiments"
    metrics = ex / "metrics"
    base = data(metrics / "trajectory_metrics.json")
    primary = {(item["path"], item["MW"]): item for item in base["results"]}
    rows = {(r["path"], int(r["power_mw"])): r for r in table("test_16_by_power")}
    rtest = {(r["method"], int(r["power_mw"])): r for r in table("random_128_retest")}
    cap = metrics / "step_count_diagnostic"
    retest = ex / "validation/reselect128_ADYL01/retest"
    diagnostics = {}
    for d in (cap, retest):
        summary = data(d / "summary.json")
        checked(root, ex / "checks/locked_models.json", summary["lock"])
        checked(root, metrics / "trajectory_metrics.json", summary["core"])
        diagnostics[d] = {(rec["path"], rec["mw"]): rec for rec in summary["records"]}
        require(set(diagnostics[d]) == set(primary), "Incomplete retest")
    require(set(primary) == {(k, p) for k in LABELS for p in POWERS}, "Incomplete primary runs")
    results, traces = defaultdict(list), {}
    failed = 0
    for (key, p), entry in primary.items():
        tag = f"{key}_{p}"
        r = rows[LABELS[key], p]
        npfile = f"profiles_{tag}.npz"
        meta = data(metrics / f"free_{tag}.json")
        checked(root, metrics / npfile, meta["profiles"])
        checked(root, metrics / "selection_seal.json", meta["bound"])
        with np.load(metrics / npfile, allow_pickle=False) as z:
            y0 = z["prediction"]
            np.testing.assert_array_equal(z["reference"], ref[p])
            np.testing.assert_array_equal(y0[0], ref[p][0])
        require(entry["valid_until_s"] == (len(y0)-1)*2 == int(r["last_scored_s"]), tag)
        require(entry["steps"] == int(r["steps"]) and entry["inferred_retries"] == int(r["retries"]), tag)
        columns = ("ti_kev", "te_kev", "ne_1e19_m3")
        if entry["completed"]:
            require(len(y0) == 41, tag)
            rounded(1000 * float(np.median([a["seconds"] for a in meta["runs"]])), r["runtime_ms"])
        else:
            failed += 1
            require(len(y0) < 41 and all(not r[c] for c in columns + ("runtime_ms",)), tag)
        for d in (cap, retest):
            desc = diagnostics[d][key, p]
            checked(root, d / npfile, desc["prediction_sha"])
            checked(root, metrics / f"free_{tag}.json", desc["original"])
            require(desc["updated_end_s"] == 80 and len(desc["history"]) == 40, tag)
            require(all(a["converged"] and 0 < a["accepted"] <= 128 for a in desc["history"]), tag)
            with np.load(d / npfile, allow_pickle=False) as z:
                y = z["prediction"]
                np.testing.assert_array_equal(z["reference"], ref[p])
            require(y.shape == (41, 25, 3) and np.isfinite(y).all(), tag)
            np.testing.assert_allclose(y[:len(y0)], y0, rtol=1e-8, atol=1e-12)
            vol = volumes[p][1:, keep]
            delta = (y[1:] - ref[p][1:])[:, keep]
            mse = (delta**2 * vol[..., None]).sum(axis=1) / vol.sum(axis=1)[:, None]
            rmse = np.sqrt(mse.mean(axis=0)) / [1, 1, 1e19]
            trace = (mse / scales**2).mean(axis=1)
            score = float(trace.mean())
            close(rmse, desc["rmse"], tag)
            close(score, desc["score"], tag)
            if d == cap:
                traces[key, p] = trace
                results[key].append([*rmse, score])
            else:
                close(trace, traces[key, p], "Reselection changed a test trajectory")
        if entry["completed"]:
            close(score, entry["solver_score"], tag)
            for value, field in zip(rmse, columns):
                rounded(value, r[field])
        if key.startswith("random_"):
            random_row = rtest[key.split("_")[1] + "-step", p]
            last = meta["runs"][0]["steps"][-1]
            for value, name in zip((entry["valid_until_s"], last["t"], last["target"], desc["peak_steps"], 80, score),
                                   ("original_last_scored_s", "original_stop_s", "original_target_s", "peak_steps", "final_s", "score")):
                rounded(value, random_row[name])
    require(failed == 4, "Expected four incomplete 16-step tests")
    means = {LABELS[k]: np.mean(v, axis=0) for k, v in results.items()}
    scores = {k: float(v[-1]) for k, v in means.items()}
    for row in table("test_128_mean"):
        for v, field in zip(means[row["path"]], ("ti_kev", "te_kev", "ne_1e19_m3", "score")):
            rounded(v, row[field])
    diff = np.array([traces["point_single", p] - traces["point_multi", p] for p in POWERS])
    for r in table("feedback_20s"):
        d = diff if r["power_mw"] == "Pooled" else diff[POWERS.index(int(r["power_mw"]))][None, :]
        require(r["frames_multi_better"] == f"{int((d > 0).sum())}/{d.size}", "Frame count")
        for field, v in zip(("delta_02_20_x1e3", "delta_22_40_x1e3", "delta_42_60_x1e3", "delta_62_80_x1e3"),
                            d.reshape(len(d), 4, 10).mean(axis=(0, 2))):
            rounded(v * 1000, r[field])
    gain = 100 * (1 - scores[LABELS["point_multi"]] / scores[LABELS["point_single"]])
    print("OK  24 original traces (4 incomplete), 24 extended traces and 24 reselection traces")
    print("OK  6 manuscript tables checked. No solver runs or pickle deserialization")
    print(f"Point-start multi-step gain: {gain:.5f}% (single minus multi, relative to single)")
    return {"scores": scores, "relative_gain_percent": gain, "early_delta": float(diff[:, :10].mean()),
            "late_delta": float(diff[:, 10:].mean()), "frames_improved": int((diff > 0).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "coursework", help="Location of the coursework tree")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    audit_evidence(root)
    grid = audit_grid(root)
    audit_points(root)
    audit_training(root, grid[-1])
    print(json.dumps(audit_tests(root, grid), indent=2))


if __name__ == "__main__":
    main()
