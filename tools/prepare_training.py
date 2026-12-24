"""Prepare a separate Linux training tree from verified files. Never starts training.

Run from the checkout with Python 3.10+. The first stage excludes test labels,
fitted parameters, optimizer states and previous outputs. The evaluation stage
requires selection from the current run. Neither stage deserializes a pickle.
"""
import argparse
import json
from pathlib import Path
import shutil

from verify import ROOT, child, digest, require, verify_manifest

SOURCE = ROOT / "coursework"
EXP = "qlk_experiments/"
REF = "qlk_reference/deliverables/"
GATES = {"input_hashes.json", "training_windows.json", "training_gate.json", "paired_schedule.npz"}


def read(path):
    return json.loads(path.read_bytes())


def training_files(records):
    fixed = {EXP + "checks/" + name for name in GATES}
    fixed.add("vendor/iterhybrid.mat2cols")
    dirs = ("src/", "configs/", "data/", "references/", "weights/A/")
    fixed.update(n for n in records if n.startswith(tuple(EXP + s for s in dirs)))
    expected = read(SOURCE / EXP / "checks/input_hashes.json")
    for name, checksum in expected.items():
        require(EXP + name in fixed and records[EXP + name] == checksum, f"Original input: {name}")
    refs = {s.split("/")[-1] for s in fixed if s.startswith(EXP + "references/")}
    require(refs == {f"ref_train_{p}.pkl" for p in (18, 20, 22)} | {"ref_val_19.pkl"},
            "Training references changed")
    require(EXP + "data/point_test.npz" not in fixed, "Test labels in training set")
    return fixed


def verify_choice(work, key, result, paths):
    """Replay validation-only selection, including the documented last-iterate fallback."""
    for mode in ("single", "multi"):
        chosen = paths[key + "_" + mode]
        require(chosen == result["choice"][mode], f"Lock differs from training result: {key}/{mode}")
        valid = []
        for step in range(0, 121, 20):
            row = read(child(work, f"runs/{key}/val_{mode}_{step:03d}.json"))
            require(row["mode"] == mode and row["update"] == step and row["power"] == 19,
                    f"Unexpected selection input: {key}/{mode}/{step}")
            if row["complete"]:
                require(row["valid_until_s"] == 80 and row["score"] is not None,
                        "Incomplete validation candidate")
                valid.append((row["score"], step))
            if step == chosen["update"]:
                require(chosen["snapshot"] == row["snapshot"], f"Different selected checkpoint: {key}/{mode}")
        winner = min(valid) if valid else (None, 120)
        require((chosen["score"], chosen["update"]) == winner and chosen["complete_validation_found"] == bool(valid),
                f"Checkpoint was not selected by the validation protocol: {key}/{mode}")


def confirm_selection(out):
    """Enforce the same source, protocol, schedule and checkpoint links as heldout.py."""
    work = out / EXP
    lock = read(child(work, "checks/locked_models.json"))
    protocol = work / "configs/comparison_protocol.json"
    require(digest(protocol) == lock["protocol"], "Protocol changed")
    require(digest(work / "checks/paired_schedule.npz") == lock["schedule"], "Schedule changed")
    require(digest(child(work, "checks/derivative_report.json")) == lock["gradient"],
            "Gradient report changed")
    require(set(lock["paths"]) == set(read(protocol)["paths"]) and len(lock["paths"]) == 8,
            "Expected eight locked paths")
    require(set(lock["results"]) == {"point", "official", "random"}, "Missing training path")
    for key, expected in lock["results"].items():
        path = child(work, f"runs/{key}/result.json")
        require(digest(path) == expected and read(path)["updates"] == 120, f"Incomplete run: {key}")
        verify_choice(work, key, read(path), lock["paths"])
    require(set(lock["sources"]) == {"paired_training", "paired_support", "train_joint",
                                     "trainable_qlknn", "train_offline"}, "Source list changed")
    for key, expected in lock["sources"].items():
        require(digest(child(work, f"src/{key}.py")) == expected, f"Changed source: {key}")
    for key, item in lock["paths"].items():
        snap = item["snapshot"]
        require(digest(child(work, snap["file"])) == snap["digest"], f"Changed snapshot: {key}")


def prepare(out, evaluation=False):
    out = out.resolve()
    require(not (out.is_relative_to(ROOT) or ROOT.is_relative_to(out)), "Choose a folder outside this checkout")
    if evaluation:
        require(out.is_dir(), "The completed training folder is required")
    else:
        require(not out.exists(), "Use a new destination. Existing runs are never overwritten")
    records = verify_manifest()
    names = training_files(records)
    if evaluation:
        for name in sorted(names):
            require(digest(child(out, name)) == records[name], f"Changed training input: {name}")
        confirm_selection(out)
        names = {n for n in records if n.startswith(REF)}
        names.update({"data/point_test.npz", EXP + "checks/ready_for_training.json"})
        for name in names:
            p = child(out, name)
            require(not p.exists() or (p.is_file() and digest(p) == records[name]),
                    f"Refusing to overwrite {name}")
    else:
        out.mkdir(parents=True, exist_ok=False)
        for folder in ("results", "runs", "metrics", "validation", "logs", "vendor"):
            (out / EXP / folder).mkdir(parents=True, exist_ok=False)
    for name in sorted(names):
        src = SOURCE / name
        dest = child(out, name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            with src.open("rb") as inp, dest.open("xb") as dst:
                shutil.copyfileobj(inp, dst)
        require(digest(dest) == records[name], f"Copy mismatch: {name}")
    message = "Evaluation data and release record verified" if evaluation else "Training inputs only, no fitted model or test labels"
    print(f"OK  {message}. {len(names)} files at {out}")
    print("Use tools/run_stage.py in a Linux venv to keep TORAX changes in a disposable copy.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New working directory, or completed run with --evaluation")
    parser.add_argument("--evaluation", action="store_true", help="After training, verify locks and copy held-out data")
    args = parser.parse_args()
    prepare(args.out, args.evaluation)
