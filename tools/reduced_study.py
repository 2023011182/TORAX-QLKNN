"""Reproduce the independent reduced-model study in an empty directory."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from verify import ROOT, require

LEGACY = ROOT / "legacy/reduced_transport"
STEPS = ("reference", "train", "discretization", "window_diagnostic", "audit",
         "a_direct_trajectory", "random_experiment", "random_audit", "random_continue",
         "random_continue_audit")


def compare(out, strict):
    import numpy as np
    reports = []
    for group in ("validated", "A_direct_trajectory", "random_initialization", "random_continued"):
        rel = Path("coursework2") / group

        def rows(base):
            data = json.loads((base / rel / "metrics.json").read_bytes())["cases"]
            result = {(row["group"], row["power_MW"]): row for row in data}
            require(len(result) == len(data), "Duplicate case")
            return result

        actual, archived = rows(out), rows(LEGACY)
        require(actual.keys() == archived.keys(), "Reduced-model cases changed")
        for key, saved in archived.items():
            case = actual[key]
            name = f"{key[0]}_{key[1]}MW.npz"
            require(case["complete"], f"Incomplete trajectory: {name}")
            with np.load(out / rel / name, allow_pickle=False) as a, np.load(LEGACY / rel / name, allow_pickle=False) as b:
                np.testing.assert_array_equal(a["t_s"], b["t_s"])
                x, ref = a["profiles"], b["profiles"]
                require(x.shape == ref.shape and np.isfinite(x).all(), name)
                close = np.allclose(x, ref, rtol=1e-7, atol=1e-9)
                reports.append({"experiment": group, "path": key[0], "power_MW": key[1],
                                "max_abs_profile_delta": float(np.max(np.abs(x-ref))),
                                "rmse": case["rmse"], "archived_rmse": saved["rmse"],
                                "profiles_match": bool(close)})
    count = sum(x["profiles_match"] for x in reports)
    require(len(reports) == 30, "Expected 30 profiles")
    result = {"rtol": 1e-7, "atol": 1e-9, "matching_profiles": count, "cases": reports}
    (out / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Reduced-model profiles within tolerance: {count}/30")
    require(not strict or count == 30, "Inspect comparison.json for numerical differences")


def launch(out, start, stop, strict=False):
    require(not sys.flags.optimize, "Do not disable assertions")
    out = out.resolve()
    require(not out.is_relative_to(ROOT) and not ROOT.is_relative_to(out),
            "Use a new working tree outside the archived experiments")
    require(STEPS.index(start) <= STEPS.index(stop), "Invalid stage order")
    python = [sys.executable, "-uB", "-X", "utf8"]
    subprocess.run(python + [str(LEGACY / "verify_backup.py")], check=True)
    if start == "reference":
        require(not out.exists(), "Use a new directory for the reduced study")
        (out / "coursework2/validated").mkdir(parents=True)
        shutil.copytree(LEGACY / "src", out / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    else:
        require((out / "coursework2/teacher_audits.json").is_file(), "Missing prior stages")
    env = os.environ.copy()
    env.update(JAX_ENABLE_X64="true", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    if start == "reference":
        script = "standalone_transport.py"
        subprocess.run(python + [str(out / "src" / script)], cwd=out, env=env, check=True)
        import numpy as np
        name = "standalone20/reference_20MW_80s.npz"
        with np.load(out / name, allow_pickle=False) as a, np.load(LEGACY / name, allow_pickle=False) as b:
            require(set(a.files) == set(b.files), "Standalone columns changed")
            for field in a.files:
                np.testing.assert_allclose(a[field], b[field], rtol=1e-7, atol=1e-9)
        print("OK  Standalone 20 MW reference reproduced.", flush=True)
    for step in STEPS[STEPS.index(start):STEPS.index(stop) + 1]:
        script = "coursework2_" + step + ".py"
        require((out / "src" / script).read_bytes() == (LEGACY / "src" / script).read_bytes(),
                "Changed reduced-model source")
        print("Running", script, flush=True)
        subprocess.run(python + [str(out / "src" / script)], cwd=out, env=env, check=True)
        if step == "reference":
            import numpy as np
            for power in range(17, 24):
                file = f"coursework2/teacher_{power}MW.npz"
                with np.load(out / file, allow_pickle=False) as a, np.load(LEGACY / file, allow_pickle=False) as b:
                    for name in ("t_s", "rho", "profiles"):
                        np.testing.assert_allclose(a[name], b[name], rtol=1e-7, atol=1e-9)
            print("OK  All 7 reduced-model references match", flush=True)
    if stop == STEPS[-1]:
        compare(out, strict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", choices=STEPS, default=STEPS[0])
    parser.add_argument("--stop", choices=STEPS, default=STEPS[-1])
    parser.add_argument("--strict", action="store_true", help="Require all 30 profiles to match the archive")
    args = parser.parse_args()
    launch(args.output, args.start, args.stop, args.strict)
