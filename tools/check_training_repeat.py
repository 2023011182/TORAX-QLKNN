"""Compare checkpoints of two training runs before any test data are used.

Uses model locks, parameter hashes and numerical validation records. Timings
and serialized Python container layout are not part of the equality test.
"""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

from audit_experiment import data
from prepare_training import EXP, SOURCE
from verify import digest, require, verify_manifest

INITS = ("official", "point", "random")
MODES = ("single", "multi")
STEPS = tuple(range(0, 121, 20))


def candidate(base, init, mode, step):
    label = f"{mode}_{step:03d}"
    row = data(base / "runs" / init / f"val_{label}.json")
    snap = row["snapshot"]
    subpath = f"runs/{init}/{label}.pkl"
    require(row["power"] == 19 and row["mode"] == mode and row["update"] == step
            and snap["file"] == subpath and re.fullmatch(r"[0-9a-f]{64}", snap["parameters"])
            and snap["digest"] == digest(base / subpath), f"Inconsistent snapshot: {subpath}")
    reached, score = row["valid_until_s"], row["score"]
    require(0 <= reached <= 80 and row["complete"] == (reached == 80)
            and ((row["complete"] and score is not None and np.isfinite(score)) or
                 (not row["complete"] and score is None)), f"Inconsistent completion: {subpath}")
    return dict(parameters=snap["parameters"], valid_until_s=reached, score=score)


def collect(parent):
    base = parent / EXP
    lock = base / "checks/locked_models.json"
    manifest = data(lock)
    original = data(SOURCE / EXP / "checks/locked_models.json")
    for key, path in (("protocol", "configs/comparison_protocol.json"), ("schedule", "checks/paired_schedule.npz")):
        require(digest(base / path) == manifest[key] == original[key], f"Different {key}")
    require(manifest["sources"] == original["sources"] and
            all(digest(base / "src" / f"{k}.py") == v for k, v in original["sources"].items()),
            "Different training source")
    check = base / "checks/derivative_report.json"
    require(digest(check) == manifest["gradient"] and data(check)["passed"], "Invalid derivative report")
    require(data(base / "checks/initialization.json")["seed"] == 20261210, "Different seed")
    choices = {key: dict(update=item["update"], parameters=item["snapshot"]["parameters"])
               for key, item in manifest["paths"].items()}
    require(choices.keys() == original["paths"].keys(), "Different training paths")
    rows = {}
    for init in INITS:
        require(digest(base / "runs" / init / "result.json") == manifest["results"][init], "Pair record changed")
        for mode in MODES:
            name = f"{init}_{mode}"
            candidates = [candidate(base, init, mode, n) for n in STEPS]
            for step, row in zip(STEPS, candidates):
                rows[f"{name}/{step}"] = row
            eligible = [(v["score"], n) for n, v in zip(STEPS, candidates) if v["score"] is not None]
            selected = min(eligible)[1] if eligible else STEPS[-1]
            require(choices[name] == dict(update=selected, parameters=rows[f"{name}/{selected}"]["parameters"]),
                    f"Invalid selection or fallback for {name}")
        first = rows[f"{init}_single/0"]["parameters"]
        require(first == rows[f"{init}_multi/0"]["parameters"], f"Unpaired initialization for {init}")
        if init != "random":
            require(first == choices[init]["parameters"], f"Wrong control for {init}")
    return dict(model_lock=digest(lock), selected=choices, candidates=rows,
                gradient_probes=data(check)["checks"])


def compare(left, right):
    require(left["candidates"].keys() == right["candidates"].keys() ==
            {f"{i}_{m}/{s}" for i in INITS for m in MODES for s in STEPS}, "Expected 42 candidates per run")
    bad = {"parameters": [], "validation": [], "selections": []}
    for key, x in left["candidates"].items():
        y = right["candidates"][key]
        if x["parameters"] != y["parameters"]:
            bad["parameters"].append(key)
        if (x["valid_until_s"], x["score"]) != (y["valid_until_s"], y["score"]):
            bad["validation"].append(key)
    require(left["selected"].keys() == right["selected"].keys() and len(left["selected"]) == 8,
            "Expected eight selected paths")
    bad["selections"] = [k for k, row in left["selected"].items() if row != right["selected"][k]]
    grad = left["gradient_probes"] == right["gradient_probes"]
    return dict(candidates=42, equal_parameters=42-len(bad["parameters"]),
                equal_validation_records=42-len(bad["validation"]), equal_selections=8-len(bad["selections"]),
                equal_gradient_checks=grad, differences=bad, matched=grad and not any(bad.values()))


def run(args):
    require(not sys.flags.optimize, "Run without -O")
    verify_manifest()
    require(not args.first.samefile(args.second), "Give two independent training directories")
    runs = [collect(x) for x in (args.first, args.second)]
    result = compare(*runs)
    if args.output:
        require(not args.output.resolve().is_relative_to(SOURCE), "Leave the original archive unchanged")
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(dict(summary=result, runs=runs), stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(result, indent=2))
    if args.strict:
        require(result["matched"], "Training runs differ")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path, help="First pipeline run through at least the parameters stage")
    p.add_argument("second", type=Path, help="Another independent run directory")
    p.add_argument("--output", type=Path, help="New report file including all candidate digests")
    p.add_argument("--strict", action="store_true", help="Require exact parameter and validation agreement")
    run(p.parse_args())
