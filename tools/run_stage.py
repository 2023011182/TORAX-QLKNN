"""Run one original experiment stage in a separate Linux working tree."""
import argparse
from contextlib import contextmanager
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import time
from tempfile import TemporaryDirectory

from prepare_training import EXP, SOURCE, confirm_selection, prepare, training_files
from verify import ROOT, child, digest, require, verify_manifest


@contextmanager
def isolated_torax(out, trainable=True):
    """Use an isolated package copy instead of altering the user's installation."""
    require("torax" not in sys.modules and importlib.metadata.version("torax") == "2.0.0",
            "Start a new Python process with torax==2.0.0")
    installed = Path(next(iter(importlib.util.find_spec("torax").submodule_search_locations)))
    with TemporaryDirectory(dir=out, prefix=".physics-") as directory:
        temp = Path(directory)
        package = temp / "torax"
        shutil.copytree(installed, package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("qlknn_10d.py", "qlknn_transport_model.py"):
            path = package / "_src/transport_model" / name
            clean = SOURCE / "vendor/torax_original" / name
            patched = SOURCE / "vendor" / (name + ".patched")
            require(digest(path) in {digest(clean), digest(patched)}, f"Unrecognized TORAX file: {name}")
            shutil.copyfile(patched if trainable else clean, path)
        sys.path.insert(0, directory)
        try:
            require(Path(importlib.util.find_spec("torax").origin).parent == package,
                    "Failed to isolate TORAX")
            yield temp
        finally:
            sys.path.remove(directory)


def relocate_step(ex, temp):
    """Apply only two path relocations. Preserve the original hashed configuration."""
    import train_joint
    config = ex / "configs/baseline.json"
    text = config.read_text(encoding="utf-8")
    for rel in ("vendor", "qlk_experiments/weights/A"):
        fixed = json.dumps("/root/shared-nvme/coursework/" + rel)
        require(text.count(fixed) == 1, f"Unexpected path for {rel}")
        text = text.replace(fixed, json.dumps(str(ex.parent / rel)))
    local = temp / "baseline.json"
    local.write_text(text, encoding="utf-8")
    build = train_joint.build_step

    def build_local(path):
        require(Path(path).resolve() == config, "Unexpected step configuration")
        return build(local)
    train_joint.build_step = build_local


RESELECT = "validation/reselect128_ADYL01/"
PROGRAMS = {
    "network": "certify_forward.py",
    "solver": "check_torax_forward.py",
    "point": "train_offline.py",
    "paired": "paired_training.py",
    "train-audit": "audit_before_test.py",
    "parameters": "audit_update_paths.py",
    "heldout": "heldout.py",
    "metrics": "recompute_metrics.py",
    "test-cap": "test_cap.py",
    "validation-cap": "validation_cap.py",
    "reselect": RESELECT + "validate.py",
    "retest": RESELECT + "retest.py",
    "horizons": "validation_horizons.py",
    "signal": "fixed_signal.py",
    "sensitivity": "reference_sensitivity.py",
    "crossings": "crossing_comparison.py",
    "profiles": "article_profiles.py",
}
TRAIN = ("network", "solver", "point", "paired")
PRETEST = ("train-audit", "parameters")
EVALUATE = ("heldout", "metrics", "test-cap", "validation-cap", "reselect", "retest")
DIAGNOSTICS = ("sensitivity", "crossings", "profiles", "horizons", "signal")
NUMPY_ONLY = {"train-audit", "parameters", "metrics", "sensitivity", "crossings", "profiles"}
REBIND = {"train-audit", "parameters", "test-cap", "validation-cap", "reselect",
          "retest", "horizons", "signal", "sensitivity"}


def copy_locked_inputs(out):
    """A separate inference-only experiment. No fitted models enter a training run."""
    prepare(out)
    records = verify_manifest()
    for name, checksum in records.items():
        if not name.startswith(EXP):
            continue
        rel = name[len(EXP):]
        if not (rel.startswith(("weights/", "runs/", "results/")) or rel in {
                "checks/locked_models.json", "checks/derivative_report.json",
                "checks/initialization.json", "logs/training_1_resources.json"}):
            continue
        target = child(out, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with (SOURCE / name).open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        require(digest(target) == checksum, f"Frozen input mismatch: {name}")
    confirm_selection(out)
    print("OK  Loaded the original eight selected checkpoints for inference only.")


def program(ex, stage):
    name = PROGRAMS[stage]
    rel = name if name.startswith(RESELECT) else "src/" + name
    if stage not in REBIND:
        return child(ex, rel)
    # These post-selection programs pin a literal digest of the original
    # model set. Rebind the pin to a freshly VERIFIED set in a separate file.
    # Keep both the original scripts and the original manifest byte-for-byte.
    src = SOURCE / EXP / rel
    lock = "checks/locked_models.json"
    before = digest(SOURCE / EXP / lock)
    after = digest(ex / lock)
    data = src.read_bytes()
    n = 2 if stage == "signal" else 1
    require(data.count(before.encode()) == n, f"Unexpected model binding in {name}")
    data = data.replace(before.encode(), after.encode())
    # The cloud scripts skipped the secondary experiment if every primary run
    # finished. A fresh fit may change that outcome. Still evaluate both caps
    # so that the comparison always uses observations from the same protocol.
    skip_removed = False
    if stage in {"test-cap", "retest"}:
        primary = json.loads((ex / "metrics/trajectory_metrics.json").read_bytes())["results"]
        require(len(primary) == 24, "Run all primary tests before the cap diagnostics")
        if all(row["completed"] for row in primary):
            guard = b"    say('NO_STEP_CAP_FAILURE',24)\n    sys.exit(0)"
            require(data.count(guard) == 1, "Unexpected diagnostic driver")
            data = data.replace(guard, b"    say('ALL_PRIMARY_RUNS_COMPLETE_STILL_EVALUATE_CAP128',24)")
            skip_removed = True
    parameter_steps = None
    if stage in {"parameters", "horizons"}:
        # The original diagnostics assume all selected updates are 120. A
        # retraining run must use the actual best 19 MW checkpoints. Selection
        # and all seven candidates were independently checked by confirm_selection.
        paths = json.loads((ex / lock).read_bytes())["paths"]
        parameter_steps = {k: v["update"] for k, v in paths.items() if "_" in k}
        changed = any(t != 120 for t in parameter_steps.values())
        if stage == "horizons" and changed:
            original = b"{120 if kind else 0:03d}"
            require(data.count(original) == 1, "Unexpected validation-horizon source")
            data = data.replace(original, b'{selection["paths"][name]["update"] if kind else 0:03d}')
            name = "selected_" + name
        if stage == "parameters" and changed:
            original = b"    assert paths[key]['update']==120"
            check = (b"    assert paths[key] == obj(result)['choice'][mode]\n"
                     b"    assert paths[key]['update'] in range(0,121,20)\n"
                     b"    history_summary[key]['selected_update'] = paths[key]['update']")
            require(data.count(original) == 1, "Unexpected checkpoint diagnostic")
            data = data.replace(original, check)
            name = "selected_" + name
    target = child(ex, rel if name.startswith(RESELECT) else "drivers/" + name)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with target.open("xb") as dst:
            dst.write(data)
    require(target.read_bytes() == data, f"Changed derived driver: {target}")
    record = {"source": rel, "source_sha256": digest(src), "driver_sha256": digest(target),
              "archive_lock": before, "run_lock": after, "occurrences": n,
              "run_cap128_despite_all_primary_complete": skip_removed, "parameter_steps": parameter_steps}
    log = ex / "logs" / (stage + "_binding.json")
    with log.open("w", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
    return target


def execute(out, stage):
    require(sys.platform == "linux" and not sys.flags.optimize, "Use Linux without -O")
    out = out.resolve()
    require(not (out.is_relative_to(ROOT) or ROOT.is_relative_to(out)), "Work outside the checkout")
    if stage == "prepare":
        return prepare(out)
    if stage == "frozen":
        return copy_locked_inputs(out)
    if stage == "release":
        return prepare(out, evaluation=True)
    records = verify_manifest()
    for name in sorted(training_files(records)):
        require(digest(child(out, name)) == records[name], f"Changed input: {name}")
    ex = out / EXP
    if stage in TRAIN:
        require(not (out / "data/point_test.npz").exists() and not (out / "qlk_reference").exists(),
                "Do not train in a tree with released test data")
        require(not (ex / "checks/locked_models.json").exists(), "Models already locked")
        require((ex / "results/B_DONE.json").exists() == (stage == "paired"), "Check stage order")
    else:
        confirm_selection(out)
        if stage not in PRETEST:
            require((out / "data/point_test.npz").is_file(), "Run the release stage first")
            for name, checksum in records.items():
                if name.startswith("qlk_reference/deliverables/") or name in {
                        EXP + "checks/ready_for_training.json", "data/point_test.npz"}:
                    require(digest(child(out, name)) == checksum, f"Evaluation input changed: {name}")
    if stage == "train-audit":
        # The original scale check reads only the three training profiles.
        for power in (18, 20, 22):
            name = f"qlk_reference/deliverables/{power}MW/reference_2s.npz"
            dest = child(out, name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                with (SOURCE / name).open("rb") as src, dest.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            require(digest(dest) == records[name], f"Changed training profile: {name}")
    os.environ["JAX_ENABLE_X64"] = "true"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    sys.dont_write_bytecode = True
    os.chdir(ex)
    sys.path.insert(0, str(ex / "src"))
    script = program(ex, stage)
    sys.argv = [str(script)]
    start = time.monotonic()
    if stage in NUMPY_ONLY:
        runpy.run_path(str(script), run_name="__main__")
        return
    with isolated_torax(out) as temp:
        if stage not in {"network", "point"}:
            relocate_step(ex, temp)
        runpy.run_path(str(script), run_name="__main__")
        if stage == "paired":
            confirm_selection(out)
            log = ex / "logs/training_1_resources.json"
            with log.open("x", encoding="utf-8") as stream:
                json.dump({"elapsed_s": time.monotonic() - start,
                           "scope": "paired Python run (last invocation if resumed)"}, stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=("prepare", "frozen", "release", *PROGRAMS))
    args = parser.parse_args()
    execute(args.out, args.stage)
