"""Run the TORAX experiment with either a fresh fit or archived checkpoints.

One process per stage keeps JAX device state and the isolated TORAX copy local.
No test labels are released before the eight-model selection is checked.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from run_stage import TRAIN, PRETEST, EVALUATE, DIAGNOSTICS
from verify import ROOT, require

HERE = Path(__file__).resolve().parent
ALL = ("prepare", "frozen", *TRAIN, *PRETEST, "release", *EVALUATE, "compare", *DIAGNOSTICS)


def run(output, mode, start=None, stop=None, diagnostics=False, strict=False):
    require(sys.platform == "linux" and not sys.flags.optimize, "Use Linux without -O")
    out = output.resolve()
    require(not (out.is_relative_to(ROOT) or ROOT.is_relative_to(out)), "Choose a folder outside the checkout")
    stages = ["prepare", *TRAIN] if mode == "retrain" else ["frozen"]
    stages.extend([*PRETEST, "release", *EVALUATE, "compare"])
    if diagnostics:
        stages.extend(DIAGNOSTICS)
    start = start or stages[0]
    stop = stop or stages[-1]
    require(start in stages and stop in stages and stages.index(start) <= stages.index(stop),
            "Invalid stage range for this mode. Add --diagnostics for additional analyses.")
    if start == stages[0]:
        require(not out.exists(), "Use a new run directory. To continue, give --start STAGE.")
    else:
        require((out / "qlk_experiments").is_dir(), "Expected a prepared working tree")
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", JAX_ENABLE_X64="true", PYTHONDONTWRITEBYTECODE="1",
               XLA_PYTHON_CLIENT_PREALLOCATE="false")
    env.setdefault("OMP_NUM_THREADS", "1")
    for stage in stages[stages.index(start):stages.index(stop) + 1]:
        print(f"\n--- {mode} / {stage} ---", flush=True)
        t0 = time.monotonic()
        command = [sys.executable, "-uB", str(HERE / "run_stage.py"), str(out), stage]
        if stage == "compare":
            command = [sys.executable, "-uB", str(HERE / "compare_run.py"), str(out)]
            if strict:
                command.append("--strict")
        subprocess.run(command, check=True, env=env)
        print(f"Completed {stage} in {time.monotonic()-t0:.1f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("frozen", "retrain"), help="Reuse selected weights or start over")
    parser.add_argument("output", type=Path, help="A new directory outside this repository")
    parser.add_argument("--start", choices=ALL, help="Resume at this stage with the same mode and directory")
    parser.add_argument("--stop", choices=ALL, help="Stop after this stage")
    parser.add_argument("--diagnostics", action="store_true", help="Also run the five post hoc analyses")
    parser.add_argument("--strict", action="store_true", help="Exit nonzero if the published checks fail")
    args = parser.parse_args()
    run(args.output, args.mode, args.start, args.stop, args.diagnostics, args.strict)
