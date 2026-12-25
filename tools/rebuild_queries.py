"""Regenerate the queries used in the nearest-neighbor search, with TORAX and released QLKNN."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

from run_stage import isolated_torax
from verify import ROOT, require, verify_manifest

SPLITS = {"train": (18, 20, 22), "val": (19,), "test": (17, 21, 23)}
ARCHIVE = ROOT / "coursework"


def stage_baseline(out):
    """Make an empty run tree with the original geometry and pretrained models."""
    out = out.resolve()
    require(not out.exists() and not out.is_relative_to(ROOT / "coursework"), "Use a new output folder")
    out.mkdir(parents=True)
    for subdir in ("configs", "data", "vendor"):
        (out / subdir).mkdir()
    shutil.copytree(ARCHIVE / "weights/A", out / "weights/A")
    geometry = "vendor/iterhybrid.mat2cols"
    shutil.copyfile(ARCHIVE / geometry, out / geometry)
    config = json.loads((ARCHIVE / "configs/baseline.json").read_bytes())
    config["geometry"]["geometry_directory"] = str(out / "vendor")
    config["transport"]["core_transport_models"]["qlknn"]["model_path"] = str(out / "weights/A")
    (out / "configs/baseline.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return out


def rebuild(out):
    verify_manifest()
    require(sys.platform == "linux" and not sys.flags.optimize, "Use Linux without -O")
    out = stage_baseline(out)
    os.environ.update(JAX_ENABLE_X64="true", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    os.environ.pop("COURSEWORK_FP_ITERATIONS", None)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ARCHIVE / "src"))
    report = {}
    with isolated_torax(out, trainable=False):
        import run_baselines
        run_baselines.ROOT = out
        for tag, powers in SPLITS.items():
            values = [run_baselines.run_one(mw) for mw in powers]
            got = {k: np.concatenate([d[k] for d in values]) for k in values[0]}
            name = f"data/A_inputs_{tag}.npz"
            np.savez_compressed(out / name, **got)
            with np.load(ARCHIVE / name, allow_pickle=False) as expected:
                require(set(got) == set(expected.files), f"Unexpected keys: {tag}")
                matches = {}
                for key, actual in got.items():
                    target = expected[key]
                    same = actual.shape == target.shape
                    if same and target.dtype.kind == "f":
                        same = np.allclose(actual, target, rtol=1e-7, atol=1e-9, equal_nan=True)
                    elif same:
                        same = np.array_equal(actual, target)
                    matches[key] = bool(same)
            report[tag] = {"observations": len(got["X"]), "matches": matches}
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    require(all(all(d["matches"].values()) for d in report.values()),
            "Query drift detected. Keep the archived queries for exact row selection.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced/queries"))
    rebuild(parser.parse_args().output)
