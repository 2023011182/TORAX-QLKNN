"""Install a minimal subset of the recorded dependencies into an active venv."""
import argparse
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from verify import ROOT, digest, require

LOCK = "configs/requirements.final.lock.txt"


def dependencies(target):
    src = ROOT / "coursework" / LOCK
    checksums = dict(reversed(s.split("  ", 1)) for s in
                     (ROOT / "provenance/coursework.sha256").read_text(encoding="utf-8").splitlines())
    require(digest(src) == checksums[LOCK], "Original dependency lock changed")
    packages = ["numpy", "scipy", "matplotlib", "h5py"]
    if target != "analysis":
        packages.extend(["torax", "optax", "jax[cuda12]" if target == "cuda12" else "jax",
                         "jaxlib", "flax", "h5netcdf", "netCDF4", "ipython", "docopt"])
    pins = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if line.startswith(("qualikiz_tools @", "uvloop==")):
            continue
        if target != "cuda12" and line.startswith(("jax-cuda", "nvidia-")):
            continue
        require(re.fullmatch(r"[a-zA-Z0-9._-]+==[a-zA-Z0-9.+_-]+", line), "Unexpected requirement")
        pins.append(line)
    return packages, "\n".join(pins) + "\n"


def install(target, check):
    require(sys.prefix != sys.base_prefix, "Activate a dedicated venv first")
    if target != "analysis":
        require(sys.platform == "linux", "Use Linux or WSL2 to replay the original training pipeline")
    packages, pins = dependencies(target)
    with TemporaryDirectory() as tmp:
        constraints = Path(tmp) / "constraints.txt"
        constraints.write_text(pins, encoding="ascii")
        cmd = [sys.executable, "-m", "pip", "install", "--prefer-binary", "-c", str(constraints)]
        if check:
            cmd.append("--dry-run")
        subprocess.run(cmd + packages, check=True)
    if not check:
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("analysis", "cpu", "cuda12"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    install(args.target, args.dry_run)
