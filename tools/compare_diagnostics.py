"""Compare the five optional post-selection diagnostics, separate from paper metrics."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from audit_experiment import data
from compare_run import ATOL, RTOL, ORDER
from prepare_training import SOURCE, EXP
from verify import ROOT, digest, require, verify_manifest


def same(x, y):
    """Preserve incomplete records. Compare integers, categories and masks exactly."""
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return isinstance(y, list) and len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    if isinstance(x, float) and type(y) in (int, float):
        return math.isfinite(x) and math.isfinite(y) and abs(x-y) <= ATOL + RTOL*abs(y)
    return x == y


def compare_rows(current, archive):
    a, b = set(current), set(archive)
    bad = sorted(key for key in a & b if not same(current[key], archive[key]))
    return {"current": len(a), "original": len(b), "common": len(a & b), "different": bad,
            "only_in_current": sorted(a-b), "only_in_original": sorted(b-a),
            "matched": bool(b) and not bad and a == b}


def add(rows, key, value):
    require(key not in rows, f"Repeated diagnostic row {key}")
    rows[key] = value


def number(text):
    try:
        return float(text)
    except ValueError:
        return text


def collect(ex):
    locked = digest(ex / "checks/locked_models.json")
    metrics = ex / "metrics"
    output = {"sensitivity": {}, "crossings": {}, "profiles": {}, "horizons": {},
              "gradient_windows": {}, "gradient_statistics": {}}
    sensitivity = data(metrics / "reference_sensitivity.json")
    require(sensitivity["lock"] == locked, "Reference comparison uses other weights")
    for group, fields in (("rows", ["mw", "path"]), ("paired", ["mw", "first", "second"]),
                          ("summary", ["first", "second"])):
        for item in sensitivity[group]:
            key = "/".join([group] + [str(item[k]) for k in fields])
            add(output["sensitivity"], key, {k: v for k, v in item.items() if k != "profile_sha"})
    crossing = data(metrics / "crossings_three_main.json")
    require(crossing["source"] == digest(metrics / "threshold_lines.csv"), "Changed crossing input")
    for row in crossing["summary"]:
        add(output["crossings"], row[0], row[1:])
    for row in data(metrics / "article_profiles.json")["summary"]:
        length = {"profile": 5, "error": 4, "incomplete": 3, "halves": 3}[row[0]]
        add(output["profiles"], "/".join(map(str, row[:length])), row[length:])
    directory = ex / "validation/horizon_19"
    horizons = data(directory / "summary.json")
    require(horizons["locked"] == locked and set(horizons["by_path"]) == set(ORDER), "Wrong horizon set")
    for path, info in horizons["by_path"].items():
        require(info["archive"] == digest(directory / f"{path}.npz"), "Wrong horizon arrays")
        for mode in ("reset2", "reset4", "continuous"):
            add(output["horizons"], f"{path}/{mode}", [info["free_end_s"], info[mode]])
    directory = ex / "checks/fixed_gradient_diagnostic"
    gradients = data(directory / "summary.json")
    source = directory / "all_windows.csv"
    require(gradients["locked"] == locked and gradients["rows"] == digest(source),
            "Gradient data or model lock changed")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            add(output["gradient_windows"], row["root"] + "/" + row["sequence"],
                {k: number(x) for k, x in row.items()})
    for origin, stats in gradients["profiles"].items():
        # Weights for the new fit have their own hashes, checked elsewhere.
        add(output["gradient_statistics"], origin, {k: v for k, v in stats.items() if k != "initial"})
    require(len(output["gradient_windows"]) == 3*117 and len(output["gradient_statistics"]) == 3
            and len(output["crossings"]) == 3 and len(output["horizons"]) == 24, "Truncated diagnostics")
    return output


def arrays(current, archive):
    mismatches = []
    n = 0
    names = ("reset2", "reset4", "continuous", "counts", "t_s", "reference", "volume_weight", "scale")
    for path in ORDER:
        relative = f"validation/horizon_19/{path}.npz"
        with np.load(current / relative, allow_pickle=False) as a, np.load(archive / relative, allow_pickle=False) as b:
            for key in names:
                left, right = a[key], b[key]
                n += 1
                # Incomplete runs may have different coverage and matching NaN padding.
                if left.shape != right.shape or not np.allclose(
                        left, right, atol=ATOL, rtol=RTOL, equal_nan=True):
                    mismatches.append(f"{path}/{key}")
    return {"checked": n, "different": mismatches, "matched": not mismatches}


def compare(ex):
    original = SOURCE / EXP
    current, expected = collect(ex), collect(original)
    groups = {key: compare_rows(current[key], expected[key]) for key in current}
    groups["horizon_arrays"] = arrays(ex, original)
    return {"published_model_lock": digest(original / "checks/locked_models.json"),
            "current_model_lock": digest(ex / "checks/locked_models.json"),
            "atol": ATOL, "rtol": RTOL, "groups": groups, "matched": all(v["matched"] for v in groups.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run directory after pipeline.py --diagnostics")
    parser.add_argument("--strict", action="store_true", help="Fail on numerical or coverage differences")
    args = parser.parse_args()
    verify_manifest()
    out = args.run.resolve(strict=True)
    require(not out.is_relative_to(ROOT), "Use a separate run directory")
    report = compare(out / EXP)
    file = out / "diagnostics_comparison.json"
    with file.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for group, info in report["groups"].items():
        print(group, "matched" if info["matched"] else "differences detected")
    print("See", file)
    require(not args.strict or report["matched"], "Diagnostics differ from the original run")
