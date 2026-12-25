"""Run the paper's Fortran/MPI engine on a recorded radial scan (Linux x86-64)."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from verify import ROOT, digest, require, verify_manifest

WORK = ROOT / "coursework"
VENDOR = WORK / "vendor/QuaLiKiz"
PROGRAM = "QuaLiKiz-gcc-release-default-mpi.exe"
REFERENCE = WORK / "qlk_reference"
TOOLS = VENDOR / "QuaLiKiz-pythontools"


def require_mpi(cores):
    require(sys.platform == "linux", "Use Linux with Open MPI")
    require(1 <= cores <= 17, "Use between 1 and 17 MPI ranks for 17 radial faces")
    require(shutil.which("mpirun"), "Missing Open MPI. See README.md")
    require(os.geteuid() != 0, "Run MPI as a regular user")
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def executable(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    dest.chmod(0o700)
    return dest


def engines(build):
    if build is None:
        return VENDOR / "bin" / PROGRAM, REFERENCE / "src/qlk_repeat"
    build = build.resolve(strict=True)
    report = json.loads((build / "build.json").read_bytes())
    for name in ("QuaLiKiz", "qlk_repeat"):
        require(digest(build / name) == report["binaries"][name], f"Changed executable: {name}")
    for name, checksum in report["inputs"].items():
        require((ROOT / name).resolve().is_relative_to(ROOT) and digest(ROOT / name) == checksum,
                f"Changed Fortran input: {name}")
    return build / "QuaLiKiz", build / "qlk_repeat"


def probe(cores, build):
    verify_manifest()
    require_mpi(cores)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(TOOLS))
    from qualikiz_tools.qualikiz_io.inputfiles import QuaLiKizPlan
    from qualikiz_tools.qualikiz_io.qualikizrun import QuaLiKizRun
    sample = REFERENCE / "config/probe0"
    plan = QuaLiKizPlan.from_json(str(sample / "parameters.json"))
    plan["xpoint_base"]["meta"].update(simple_mpi_only=False, maxruns=1, verbose=False)
    with TemporaryDirectory(prefix="qlk-probe-") as base:
        root = Path(base)
        binary_path, driver_path = engines(build)
        binary = executable(binary_path, root / "QuaLiKiz")
        driver = executable(driver_path, root / "qlk_repeat")
        run = QuaLiKizRun(parent_dir=base, binaryrelpath=str(binary),
                          name="scan", qualikiz_plan=plan, verbose=False)
        run.prepare()
        run.generate_input()
        cmd = ["mpirun", "--bind-to", "none", "-np", str(cores), str(driver)]
        status = subprocess.run(cmd, cwd=root / "scan", input=b"1\n0\n", capture_output=True, timeout=180)
        if status.returncode or b"QLK_FINISHED_1" not in status.stdout:
            raise RuntimeError((status.stdout + status.stderr).decode(errors="replace")[-2200:])
        report = {}
        with np.load(sample / "results.npz", allow_pickle=False) as expected:
            keep = (expected["rho"] > 0.25) & (expected["rho"] <= 0.95)
            require(keep.sum() == 17, "Radial selection changed")
            for key in ("efi_GB", "efe_GB", "pfe_GB"):
                value = np.loadtxt(root / "scan/output" / (key + ".dat"))
                truth = expected[key][keep]
                report[key] = {"shape": list(value.shape),
                               "max_abs_delta": float(np.max(np.abs(value - truth)))}
                np.testing.assert_allclose(value, truth, atol=1e-9, rtol=1e-7, err_msg=key)
    print(json.dumps(report, indent=2))
    print("OK  QuaLiKiz scan with the repeated-call driver, 17 radial faces. No time integration.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cores", type=int, default=2)
    parser.add_argument("--build", type=Path, default=Path("reproduced/build"))
    parser.add_argument("--use-archived", action="store_true", help="Only for a compatible cloud CPU and MPI ABI")
    args = parser.parse_args()
    probe(args.cores, None if args.use_archived else args.build)
