"""Check how solver restarts become training inputs. Run only on trusted Pickles.

Without --replays, read only the original SHA-256 verified packages. Optionally
compare local --export-frames runs to the originals without changing the study.
This never trains a network or substitutes diagnostic states in the experiment.
"""
import argparse
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory

import numpy as np

from prepare_training import SOURCE, REF, EXP
from replay_reference import FIELDS, snapshot
from run_stage import isolated_torax
from verify import ROOT, digest, require, verify_manifest

TRAIN = (18, 20, 22)
VALIDATION = (19,)
TEST = (17, 21, 23)
TIMES = np.arange(0., 81., 2.)
TOL = 1e-7


def inspect_reference(ref, power, joint, reference=None):
    """Check native anchors and rebuild training windows with the actual reader."""
    require(ref["power_MW"] == power and ref["complete"], "Wrong power or incomplete reference")
    states, posts = ref["states"], ref["posts"]
    require(len(states) == len(posts) == 41 and all(p is not None for p in posts), "Missing post data")
    np.testing.assert_array_equal([float(s.t) for s in states], TIMES)
    fields = {k: np.stack(values) for k, values in zip(FIELDS, zip(*(snapshot(s) for s in states)))}
    maxima = {}
    with np.load(SOURCE / REF / f"{power}MW/reference_2s.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(TIMES, archive["t_s"])
        for key in FIELDS:
            x, y = fields[key], archive[key]
            require(x.shape == y.shape and np.isfinite(x).all(), key)
            if reference is None:
                np.testing.assert_array_equal(x, y, err_msg=key)
            err = np.linalg.norm(x-y, axis=1) / np.maximum(np.linalg.norm(y, axis=1), 1e-30)
            maxima[key] = float(err.max())
    scores = {"frames": len(states), "post_records": len(posts), "max_relative_l2": maxima,
              "windows": 0, "within_tolerance": max(maxima.values()) <= TOL}
    if reference is not None:
        scores["state_and_post_arrays"] = compare_auxiliaries(ref, reference, joint.jax)
    # The held-out cases are for free evolution from t=0. Do not sample their windows.
    if power in TEST:
        return scores, []
    tag = "train" if power in TRAIN else "val"
    profiles = np.stack([fields[k] for k in FIELDS[:3]], axis=-1)
    windows = joint.make_windows(ref)
    require(len(windows) == 39 and profiles.shape == (41, 25, 3), "Wrong training layout")
    schedule = []
    for i, win in enumerate(windows):
        require(float(win["power"]) == power, "Wrong power")
        np.testing.assert_array_equal(win["times"], TIMES[i:i+3])
        np.testing.assert_array_equal(win["targets"], profiles[i+1:i+3])
        for j in (0, 1):
            require(win["states"][j] is states[i+j] and win["posts"][j] is posts[i+j],
                    "Incorrect restart pair")
        schedule.append(dict(group=tag, power=power, t0=2*i, t1=2*i+2, t2=2*i+4))
    scores["windows"] = len(schedule)
    scores["split"] = tag
    return scores, schedule


def compare_auxiliaries(ref, original, jax):
    """Match dynamic arrays by path. The coefficient grid records a total only."""
    def leaves(tree):
        items = jax.tree_util.tree_leaves_with_path(tree)
        packed = {jax.tree_util.keystr(k): np.asarray(v) for k, v in items}
        require(len(packed) == len(items), "Ambiguous state path")
        return packed

    counts = {}
    for name in ("states", "posts"):
        size, different = 0, 0
        examples = []
        skipped = set()
        for i, (a, b) in enumerate(zip(ref[name], original[name])):
            x, y = leaves(a), leaves(b)
            absent = y.keys() - x.keys()
            if absent:
                require(name == "states" and ref["metadata"]["mode"] == "recorded transport"
                        and len(absent) == 12
                        and all(k.startswith(".core_transport.turbulent.core_components[") for k in absent),
                        "Unexpected missing state fields")
                skipped.update(absent)
            require(not (x.keys() - y.keys()), "Unknown replay field")
            for key, u in x.items():
                v = y[key]
                require(u.shape == v.shape, "Restart leaf shape changed")
                size += 1
                if not np.allclose(u, v, rtol=TOL, atol=1e-9, equal_nan=True):
                    different += 1
                    if len(examples) < 4:
                        examples.append({"time_s": int(TIMES[i]), "path": key})
        counts[name] = {"common_leaf_arrays": size, "outside_elementwise_tolerance": different,
                        "first_differences": examples, "not_reconstructed": sorted(skipped)}
    return counts


def compare_scales(refs, joint, rules):
    scales, weights = (np.asarray(v).ravel() for v in joint.training_scales([refs[p] for p in TRAIN]))
    reference = np.array(rules["scales"])
    np.testing.assert_allclose(weights, rules["weight"], rtol=1e-12, atol=1e-14)
    change = np.abs(scales/reference - 1)
    return {"training_powers_MW": list(TRAIN), "scales": scales.tolist(),
            "max_scale_relative_difference": float(change.max()), "scored_cells": int(np.count_nonzero(weights))}


def check(dirs, joint):
    rules = json.loads((SOURCE / EXP / "checks/training_windows.json").read_bytes())
    sources, archived, windows = {}, {}, []
    for power in TRAIN + VALIDATION + TEST:
        src = SOURCE / REF / f"{power}MW/torax_states_2s.pkl"
        if power not in TEST:
            group = "train" if power in TRAIN else "val"
            require(digest(src) == digest(SOURCE / EXP / f"references/ref_{group}_{power}.pkl"),
                    "Training pack is not identical to the accepted trajectory")
        ref = sources[power] = joint.load_reference(src)
        archived[power], schedule = inspect_reference(ref, power, joint)
        windows.extend(schedule)
    require(windows == rules["windows"], "Window schedule differs from training")
    result = {"archive": archived, "training": rules["training"], "validation": rules["validation"],
              "normalization": compare_scales(sources, joint, rules), "replays": {},
              "max_relative_l2_tolerance": TOL, "elementwise_rtol": TOL, "elementwise_atol": 1e-9}
    require(result["normalization"]["max_scale_relative_difference"] < 1e-12, "Training scale changed")
    fresh = {}
    for folder in dirs:
        report = json.loads((folder / "comparison.json").read_bytes())
        power = report["power_MW"]
        require(power in sources and power not in fresh and report["grid"] == "fine"
                and report["end_s"] == 80 and report["replay_frame_count"] == 41,
                "Need one complete fine-grid replay per supplied power")
        src = folder / "replayed_states_2s.pkl"
        require(report["input_grid_sha256"] == digest(SOURCE / REF / f"{power}MW/fine_all_steps.npz")
                and report["replay_states_sha256"] == digest(src), "Replay artifact changed")
        with src.open("rb") as file:
            ref = fresh[power] = pickle.load(file)
        require(ref.get("verified") is False and ref["metadata"]["origin"] == "diagnostic replay",
                "A replay should not be labeled as the original paired-grid reference")
        summary, schedule = inspect_reference(ref, power, joint, sources[power])
        require(schedule == [x for x in windows if x["power"] == power], "Changed replay window times")
        result["replays"][power] = dict(summary, mode=report["mode"])
    if set(TRAIN).issubset(fresh):
        result["replay_normalization"] = compare_scales(fresh, joint, rules)
    return result


def main(args):
    require(sys.platform == "linux" and not sys.flags.optimize, "Use Linux without -O")
    out = args.output.resolve()
    require(not out.exists() and not out.is_relative_to(ROOT / "coursework"), "Choose a new output file")
    verify_manifest()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SOURCE / EXP / "src"))
    with TemporaryDirectory() as tmp, isolated_torax(Path(tmp)):
        import train_joint
        train_joint.jax.config.update("jax_enable_x64", True)
        report = check(args.replays, train_joint)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Archive: 287 state and post pairs, {report['training']} train and {report['validation']} validation windows")
    print(f"Independent restarts checked at {len(report['replays'])} powers. See {out}")
    require(all(r["within_tolerance"] for r in report["replays"].values()),
            "Replay exceeds five-field profile tolerance")
    if "replay_normalization" in report:
        require(report["replay_normalization"]["max_scale_relative_difference"] <= TOL, "Scale drift")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="New JSON report")
    p.add_argument("--replays", type=Path, nargs="+", default=[], help="Trusted local --export-frames directories")
    main(p.parse_args())
