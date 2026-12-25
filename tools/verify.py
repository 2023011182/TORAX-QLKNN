"""Offline checks for the archived experiment, tables, weights and ITER geometry.

Python 3.10+ with the standard library is sufficient. No training, network access,
pickle loading or simulation occurs. A separate archive can be checked against
the paper index without requiring the merged repository layout.
"""
import argparse
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["Zeff", "Ati", "Ate", "An", "q", "smag", "x", "Ti_Te", "logNustar"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(file):
    h = sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def child(base, filename):
    p = base / filename
    require(not p.is_symlink() and p.resolve().is_relative_to(base.resolve()),
            f"Unexpected path {filename}")
    return p


def check_weights():
    lines = (ROOT / "provenance/inputs.sha256").read_text(encoding="utf-8").splitlines()
    seen = set()
    tensors, count = 0, 0
    for line in lines:
        checksum, name = line.split("  ", 1)
        require(name.startswith("inputs/") and name not in seen, name)
        seen.add(name)
        file = child(ROOT, name)
        require(digest(file) == checksum, f"SHA-256 mismatch in {name}")
        if file.suffix != ".json":
            continue
        net = json.loads(file.read_bytes())
        require(net["feature_names"] == FEATURES, f"Feature order in {name}")
        require([v.lower() for v in net["target_names"]] == [file.stem], f"Output in {name}")
        require(net["hidden_activation"] == ["tanh"] * 3 and net["output_activation"] == "none", name)
        for i, (nin, nout) in enumerate(((9, 128), (128, 128), (128, 128), (128, 1)), 1):
            matrix = net[f"layer{i}/weights/Variable:0"]
            bias = net[f"layer{i}/biases/Variable:0"]
            require(len(matrix) == nin and len(bias) == nout and all(len(v) == nout for v in matrix),
                    f"Unexpected dimensions in {name}, layer {i}")
            require(all(isfinite(x) for row in matrix + [bias] for x in row),
                    f"Non-finite parameter in {name}, layer {i}")
            tensors += 2
            count += (nin + 1) * nout
    require((len(seen), tensors, count) == (12, 64, 275464), "Wrong model or input count")
    require("inputs/geometry/iterhybrid.mat2cols" in seen, "Missing ITER geometry")
    print(f"OK  {len(seen)} input hashes, 8 networks, {tensors} tensors, {count:,} parameters")


def check_tables(study):
    folder = "results/paper/"
    powers = study["heating_mw"]
    train, val = set(powers["train"]), set(powers["validation"])
    test = set(powers["test_interpolation"] + powers["test_extrapolation"])
    require(len(train) + len(val) + len(test) == 7 and train | val | test == set(range(17, 24)),
            "Overlapping or missing powers")
    grid = rows(folder + "reference_grid_checks.csv")
    require([int(r["power_mw"]) for r in grid] == list(range(17, 24)), "Reference powers")
    for r in grid:
        require(int(r["fine_steps"]) == 2 * int(r["coarse_steps"]) > 0, "Time grid ratio")
        require(all(0 <= float(r[key]) < 1 for key in ("full_ti_pct", "full_te_pct", "full_ne_pct")),
                "Full-domain threshold in the published table")
        require(0 <= float(r["scored_saved_pct"]) <= float(r["scored_all_pct"]), "Scored maxima")
    above = [int(r["power_mw"]) for r in grid if float(r["scored_saved_pct"]) >= 1]
    require(above == [20, 21, 22], "Scored-region discrepancies")
    print(f"OK  7 reference grid records. Saved scored-region differences >=1% at {above} MW")
    profile, settings = study["profiles"], study["coupled"]
    frames = 1 + profile["duration_s"] // profile["output_interval_s"]
    windows = 1 + (frames - settings["window_frames"]) // settings["window_stride"]
    require(frames == 41 and windows * len(train) == settings["windows"] == 117, "Window sizes")
    paths = {f"{start} + {method}" for start in settings["paired_starts"] for method in settings["methods"]}
    val_rows = rows(folder + "validation_19mw.csv")
    require(len(val_rows) == 6 and {r["path"] for r in val_rows} == paths, "Validation paths")
    require(all(r["completed"] == "7/7" for r in val_rows), "Validation checkpoint count")
    paths.update(("Pretrained", "Pretrained + pointwise"))
    means = rows(folder + "test_128_mean.csv")
    require(len(means) == 8 and {r["path"] for r in means} == paths, "Final test paths")
    require(all(r["completed"] == "3/3" for r in means), "Missing retests")
    scores = {r["path"]: float(r["score"]) for r in means}
    for row in means:
        require(all(isfinite(float(row[c])) and float(row[c]) > 0
                    for c in ("score", "ti_kev", "te_kev", "ne_1e19_m3")), row["path"])

    original = rows(folder + "test_16_by_power.csv")
    lookup = {(int(row["power_mw"]), row["path"]): row for row in original}
    require(len(original) == 24 and set(lookup) == {(w, p) for p in paths for w in test},
            "Original power/path coverage")
    failed = {key for key, row in lookup.items() if int(row["last_scored_s"]) < 80}
    require(failed == {(w, "Random + " + m) for w in (21, 23) for m in settings["methods"]},
            "Unexpected interruption pattern")
    for key, row in lookup.items():
        for field in ("ti_kev", "te_kev", "ne_1e19_m3", "runtime_ms"):
            require((row[field] == "") if key in failed else (float(row[field]) > 0), str(key))
    # The 18 non-random runs completed under both caps. Compare rounded values.
    for row in means:
        path = row["path"]
        if path.startswith("Random"):
            continue
        for field in ("ti_kev", "te_kev", "ne_1e19_m3"):
            avg = mean(float(lookup[w, path][field]) for w in test)
            require(abs(avg - float(row[field])) <= 0.0000551, f"Rounded RMSE: {path} {field}")
    random = rows(folder + "random_128_retest.csv")
    require(len(random) == 6 and {(int(r["power_mw"]), r["method"]) for r in random}
            == {(w, m) for w in test for m in settings["methods"]}, "Random retests")
    for row in random:
        key = (int(row["power_mw"]), "Random + " + row["method"])
        require(row["original_last_scored_s"] == lookup[key]["last_scored_s"] and row["final_s"] == "80",
                f"Retest endpoint: {key}")
    for method in settings["methods"]:
        overall = mean(float(row["score"]) for row in random if row["method"] == method)
        require(abs(overall - scores["Random + " + method]) <= 0.00000551, "Random mean score")

    by_time = rows(folder + "feedback_20s.csv")
    require([r["power_mw"] for r in by_time] == ["17", "21", "23", "Pooled"], "Time splits")
    intervals = [key for key in by_time[0] if key.startswith("delta_")]
    require(len(intervals) == 4, "Time bins")
    for key in intervals:
        value = mean(float(r[key]) for r in by_time[:-1])
        require(abs(value - float(by_time[-1][key])) <= 0.000101, "Pooled time gap")
    gaps = [float(by_time[-1][key]) / 1000 for key in intervals]
    wins = [int(r["frames_multi_better"].split("/")[0]) for r in by_time[:-1]]
    require(sum(wins) == 50 and by_time[-1]["frames_multi_better"] == "50/120", "Frame counts")
    point = "Pretrained + pointwise"
    single, multi = scores[point + " + single-step"], scores[point + " + multi-step"]
    gap = single - multi
    require(abs(gap - mean(gaps)) <= 0.00000106, "Time decomposition disagrees with table")
    require(gaps[0] > 0 and mean(gaps[1:]) < 0, "Wrong early or late sign")
    print("OK  117 windows, 42 validation checkpoints and 24 test combinations in paper tables")
    print(f"OK  16-step cap: {len(failed)} interruptions. 128-step cap: all completed.")
    print(f"    Pretrained to pointwise: {(1 - scores[point] / scores['Pretrained']):.2%} lower score")
    print(f"    Pointwise start, single to multi: {gap / single:.2%} lower score ({single:.6f} to {multi:.6f})")
    print(f"    Single minus multi: first 20 s {gaps[0]:+.5g}, last 60 s {mean(gaps[1:]):+.5g}")
    print("    Values above are from rounded paper tables; they do not establish simulation reproducibility.")


def check_sources(study, archive):
    index = rows("provenance/evidence.csv")
    paths = {r["path"] for r in index}
    evidence = study["evidence"]
    paths.add(evidence["manifest"])
    require(len(paths) == 150 and len({r["evidence_id"] for r in index}) == 35, "Evidence index")
    if archive is None:
        print("SKIP  Raw cloud files not checked. Supply --archive PATH_TO_COURSEWORK for a presence check.")
        return
    require(archive.is_dir(), f"Missing directory: {archive}")
    missing = sorted(p for p in paths if not child(archive, p).is_file())
    if missing:
        print(f"Missing {len(missing)} of {len(paths)} expected paths. First 10:")
        print(*missing[:10], sep="\n")
        raise SystemExit(1)
    require(digest(child(archive, evidence["manifest"])) == evidence["sha256"],
            "The evidence manifest differs from the manuscript's original digest")
    print("OK  All 150 paths present. Original evidence manifest SHA-256 matches.")


def verify_entries(base, manifest):
    """Validate files relative to base, including the original line endings."""
    base = base.resolve(strict=True)
    require(base.is_dir(), f"Missing directory: {base}")
    records = {}
    total = 0
    parents = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, sep, name = line.partition("  ")
        require(sep and len(expected) == 64 and all(ch in "0123456789abcdef" for ch in expected),
                "Invalid SHA-256 entry")
        require(name and name not in records and not Path(name).anchor and "\\" not in name
                and not any(p in ("", ".", "..") or ":" in p for p in name.split("/")),
                f"Unsafe or repeated entry: {name}")
        file = base / name
        if file.parent not in parents:
            require(file.parent.resolve(strict=True).is_relative_to(base), f"External path: {name}")
            parents.add(file.parent)
        require(file.is_file() and not file.is_symlink(), f"Missing or linked file: {name}")
        require(digest(file) == expected, f"SHA-256 mismatch: {name}")
        total += file.stat().st_size
        records[name] = expected
    require(records, f"Empty manifest: {manifest}")
    return records, total


def verify_manifest(base=ROOT / "coursework"):
    """Verify original bytes of every selected file, including the training drivers."""
    records, total = verify_entries(base, ROOT / "provenance/coursework.sha256")
    require(all(r["path"] in records for r in rows("provenance/evidence.csv")),
            "The archive manifest does not cover the evidence index")
    print(f"OK  {len(records):,} archived files ({total:,} bytes) match the SHA-256 manifest")
    return records


def verify_release():
    """For pristine checkouts, also check the launchers, historical studies and evidence."""
    extra, total = verify_entries(ROOT, ROOT / "provenance/checkout.sha256")
    require(not any(p.startswith("coursework/") for p in extra) and
            {"provenance/coursework.sha256", "tools/reproduce.py", "tools/verify.py",
             "legacy/reduced_transport/manifest.json", "legacy/solver_development/SHA256SUMS",
             "README.md", "REPRODUCING.md"} <= extra.keys(), "Incorrect release index")
    print(f"OK  {len(extra):,} additional release files ({total:,} bytes) match the checkout manifest")
    return extra


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="The coursework directory containing qlk_experiments and qlk_reference")
    parser.add_argument("--release", action="store_true", help="Verify an unmodified full release, including the tools")
    options = parser.parse_args()
    require(not (options.archive and options.release), "Use --release only for the complete checkout")
    if options.release:
        verify_release()
    config = json.loads((ROOT / "provenance/study.json").read_bytes())
    check_weights()
    check_tables(config)
    check_sources(config, options.archive or ROOT / "coursework")
    if options.archive is None or options.archive.resolve() == (ROOT / "coursework").resolve():
        verify_manifest()
