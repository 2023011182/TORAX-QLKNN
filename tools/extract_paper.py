"""Extract the printed tables and evidence index from the two LaTeX manuscripts.

Only writes derived CSVs with --write. Never executes TeX or any simulation.
"""
import argparse
import csv
from io import StringIO
from pathlib import Path, PurePosixPath
import re

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    "radial": ("B_reference_checks", "reference_grid_checks", 7,
               "power_mw,coarse_steps,fine_steps,full_ti_pct,full_te_pct,full_ne_pct,scored_all_pct,scored_saved_pct"),
    "blind": ("05_test_results", "test_128_mean", 8,
              "path,completed,ti_kev,te_kev,ne_1e19_m3,score"),
    "quarters": ("05_test_results", "feedback_20s", 4,
                 "power_mw,delta_02_20_x1e3,delta_22_40_x1e3,delta_42_60_x1e3,delta_62_80_x1e3,frames_multi_better"),
    "val": ("04_evaluation", "validation_19mw", 6,
            "path,completed,best_score,accepted_training_steps"),
    "cases": ("E_computation", "test_16_by_power", 24,
              "power_mw,path,last_scored_s,ti_kev,te_kev,ne_1e19_m3,steps,retries,runtime_ms"),
    "cap": ("E_computation", "random_128_retest", 6,
            "power_mw,method,original_last_scored_s,original_stop_s,original_target_s,peak_steps,final_s,score"),
}
LABELS = {"预训练": "Pretrained", "逐点": "pointwise", "随机初始化": "Random",
          "单步": "single-step", "多步": "multi-step", "合并": "Pooled"}


def normalize(value):
    value = re.sub(r"\\textbf\{([^{}]+)\}", r"\1", value.strip())
    value = value.replace(r"\(", "").replace(r"\)", "").replace(r"\textemdash", "")
    for zh, en in LABELS.items():
        value = value.replace(zh, en)
    return {"Single-step": "single-step", "Multi-step": "multi-step"}.get(value, value)


def table(section, label, count, columns):
    body = section.split(r"\label{tab:" + label + "}", 1)[1]
    data = body.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
    rows = []
    for line in data.splitlines():
        if "&" not in line:
            continue
        cells = [normalize(x) for x in line.split(r"\\", 1)[0].split("&")]
        if len(cells) != len(columns.split(",")):
            raise ValueError(f"Unexpected {label} row: {cells}")
        if label == "cases" and not cells[0]:
            cells[0] = rows[-1][0]
        rows.append(cells)
    if len(rows) != count:
        raise ValueError(f"Expected {count} rows in {label}, found {len(rows)}")
    return rows


def evidence(source):
    """Separate explicit paths from shorthand file names in E043 and E044."""
    rows = []
    for line in source.splitlines():
        match = re.match(r"^% (E0(?:[1-3]\d|4[0-4])) ", line)
        if not match:
            continue
        names = line.split(" | ")[1:]
        for name in names:
            path = PurePosixPath(name)
            inferred = len(path.parts) == 1
            if inferred:
                # Both driver hashes resolve to files at the validation root.
                if (match[1], name) not in {("E043", "validate.py"), ("E043", "selection.sha256"), ("E044", "retest.py")}:
                    raise ValueError(f"Unknown shorthand: {name}")
                path = PurePosixPath("qlk_experiments/validation/reselect128_ADYL01") / name
            if path.is_absolute() or ".." in path.parts or not path.parts[0].startswith("qlk_"):
                raise ValueError(f"Unexpected evidence path: {path}")
            rows.append([match[1], str(path), "verified_shorthand" if inferred else "explicit"])
    if len({row[0] for row in rows}) != 35:
        raise ValueError("Incomplete evidence index")
    return rows


def render(header, rows):
    output = StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(header.split(","))
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def extract(main):
    files = {}
    for label, (section, filename, count, header) in TABLES.items():
        text = (main.parent / "sections" / (section + ".tex")).read_text(encoding="utf-8-sig")
        files[f"results/paper/{filename}.csv"] = render(header, table(text, label, count, header))
    rows = evidence(main.read_text(encoding="utf-8-sig"))
    files["provenance/evidence.csv"] = render("evidence_id,path,path_source", rows)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("english", type=Path, help="English main .tex file")
    parser.add_argument("chinese", type=Path, help="Chinese main .tex file")
    parser.add_argument("--write", action="store_true", help="Regenerate the CSVs after comparing both manuscripts")
    args = parser.parse_args()
    en = extract(args.english)
    zh = extract(args.chinese)
    for name in en:
        if en[name] != zh[name]:
            raise ValueError(f"Manuscripts disagree on {name}")
    for name, payload in en.items():
        target = ROOT / name
        if args.write:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        if not target.exists() or target.read_bytes() != payload:
            raise ValueError(f"Missing or different CSV: {name}")
        print(f"OK  {name}  ({len(payload.splitlines()) - 1} rows)")


if __name__ == "__main__":
    main()
