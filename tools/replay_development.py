"""Rerun the pre-study 20 MW solver diagnostics and first point-validation audit.

These calibrations used QLKNN. They do not generate the QuaLiKiz references.
All source files are staged in a new directory. No held-out labels are copied.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from check_development import DEV, FIRST, check, read, tensor_bytes
from rebuild_queries import ARCHIVE, stage_baseline
from run_stage import isolated_torax
from verify import digest, require, verify_manifest


def prepare(out):
    stage_baseline(out)
    for sub in ("src", "results", "logs"):
        (out / sub).mkdir()
    for origin, files in (
        (ARCHIVE, ("src/run_baselines.py", "src/reference_surrogate_jacobian.py", "src/trainable_qlknn.py",
                   "src/train_joint.py", "src/train_offline.py", "src/check_B_readiness.py",
                   "src/check_B_validation.py", "configs/offline_protocol.json",
                   "data/point_train.npz", "data/point_val.npz")),
        (DEV, ("src/solver_diagnostic.py", "src/check_evaluation_path.py")),
    ):
        for name in files:
            shutil.copyfile(origin / name, out / name)


def stage(out, name, script, *args, trainable=False, jacobian=False):
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="true",
               PYTHONDONTWRITEBYTECODE="1", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    for key in ("JAX_DISABLE_JIT", "DIAGNOSTIC_JAC_ONLY", "COURSEWORK_FP_ITERATIONS"):
        env.pop(key, None)
    if jacobian:
        env["DIAGNOSTIC_JAC_ONLY"] = "1"
    print(f"Running {name}", flush=True)
    # Separate processes avoid contamination by prior JIT settings or imports.
    log = out / "logs" / f"{name}.log"
    with isolated_torax(out, trainable=trainable) as package, log.open("xb") as stream:
        env["PYTHONPATH"] = str(package)
        r = subprocess.run([sys.executable, "-uB", str(out / "src" / script), *args],
                           cwd=out, env=env, stdout=stream, stderr=subprocess.STDOUT)
    require(r.returncode == 0, f"Stage {name} failed. Inspect {log}")


def point_report(out):
    selected = read(out / "results/B_DONE.json")
    original = read(FIRST / "B_DONE.json")
    for item in ("selected_learning_rate", "selected_update", "all_candidates_completed", "test_labels_used"):
        require(selected[item] == original[item], f"Different point fit: {item}")
    require(digest(out / "weights/B.pkl") == selected["checkpoint_sha256"], "Wrong checkpoint")
    delta = {}
    for name in ("B.pkl", "B_lr_1e-05.pkl", "B_lr_3e-05.pkl"):
        fresh, old = (tensor_bytes(base / "weights" / name) for base in (out, DEV))
        delta[name] = max(float(np.max(np.abs(x-y))) for x, y in zip(fresh, old))
    val, ref = (read(folder / "B_validation_audit.json")["metrics"] for folder in (out / "results", FIRST))
    require(len(val) == len(ref) == 6, "Expect two models and three evaluation subsets")
    errors = []
    for current, target in zip(val, ref):
        require(all(current[k] == target[k] for k in ("model", "n", "subset")), "Inconsistent subset")
        a, b = (x["per_channel_nRMSE"] for x in (current, target))
        require(a.keys() == b.keys() and len(a) == 8, "Inconsistent channels")
        errors.append(abs(current["mean_normalized_MSE"] - target["mean_normalized_MSE"]))
        errors.extend(abs(a[k]-b[k]) for k in b)
    return {"selection": selected, "maximum_parameter_delta": delta, "validation_fields": len(errors),
            "maximum_validation_delta": max(errors), "close": max(*errors, *delta.values()) < 1e-10}


def calibration(folder):
    report = read(folder / "solver_diagnostic.json")
    jac = read(folder / "reference_surrogate_jacobian_check.json")
    root = report["stored_strict_newton"]["max"]
    require(report["dt"] == 2 and root < 1e-6 and jac["finite"] and jac["passed"],
            "Unexpected reference state or surrogate derivative")
    anderson = report["algorithms"]["anderson"]
    return {"strict_newton_residual": root, "jacobian_shape": jac["shape"],
            "directional_differences": jac["directions"],
            "picard_residuals": [r["max"] for r in report["algorithms"]["picard"]],
            "anderson_success": anderson.get("success", False), "anderson_calls": len(anderson["records"]),
            "anderson_residual": anderson.get("measure", {}).get("max")}


def main(out):
    require(sys.platform == "linux" and not sys.flags.optimize, "Use Linux without -O")
    verify_manifest()
    check()
    out = out.resolve()
    prepare(out)
    stage(out, "point", "train_offline.py", trainable=True)
    stage(out, "validation", "check_B_validation.py", trainable=True)
    result = {"point": point_report(out)}
    stage(out, "baseline", "run_baselines.py", "--powers", "20", "19")
    stage(out, "evaluation", "check_evaluation_path.py", trainable=True)
    stage(out, "readiness", "check_B_readiness.py", trainable=True)
    stage(out, "jacobian", "solver_diagnostic.py", jacobian=True)
    stage(out, "calibration", "solver_diagnostic.py")
    results = out / "results"
    result["calibration"] = {"archived": calibration(FIRST), "new": calibration(results)}
    evaluation = read(results / "evaluation_path_check.json")
    result["evaluation"] = {k: evaluation[k] for k in ("time_s", "accepted_steps", "sim_error",
                                                       "max_relative_final_profile_differences")}
    result["readiness"] = {}
    for mw in (20, 19):
        detail = read(results / f"B_readiness/{mw}.json")
        require(detail["power_MW"] == mw, "Wrong check case")
        result["readiness"][str(mw)] = {k: detail[k] for k in ("t_final", "complete", "accepted_steps",
                                                                 "nonzero_solver_errors", "sim_error")}
    dest = out / "comparison.json"
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Solver calibration and six validation subsets written to", dest)
    require(result["point"]["close"], "Point validation or weights changed. Inspect comparison.json.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    main(cli.parse_args().output)
