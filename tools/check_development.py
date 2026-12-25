"""Check the pre-study solver diagnostics and first point fit without unpickling."""
import csv
import json
import pickletools

import numpy as np

from cpu_qlknn import HEADS
from verify import ROOT, child, digest, require, verify_manifest

DEV = ROOT / "legacy/solver_development"
FIRST = DEV / "results"
FINAL = ROOT / "coursework/qlk_experiments"


def read(path):
    return json.loads(path.read_bytes())


def tensor_bytes(path):
    # This format stores each of the 64 arrays in a separate binary payload.
    values = [np.frombuffer(x, dtype="<f8") for op, x, offset in pickletools.genops(path.read_bytes())
              if isinstance(x, (bytes, bytearray))]
    require(len(values) == 64 and sum(map(len, values)) == 275464, f"Unexpected weights: {path.name}")
    require(all(np.isfinite(v).all() for v in values), "Non-finite parameters")
    return values


def iteration_rows():
    """Read the numeric payloads of these exact files with no Pickle execution."""
    where = DEV / "iterations"
    source = where / "sources.csv"
    require(digest(source) == "0ba1a3be651e03226af5793d7babf54c46f9631326ba88a07c0d9b1205faeca3",
            "Changed mapping of legacy solver snapshots")
    with source.open(encoding="utf-8", newline="") as f:
        index = list(csv.DictReader(f))
    paths = {r["archive"]: r["sha256"] for r in index}
    require(len(index) == 41 and len(paths) == len(set(paths.values())) == 34
            and all(paths[r["archive"]] == r["sha256"] for r in index), "Wrong legacy snapshot count")
    for name, sha in sorted(paths.items()):
        path = child(where, name)
        require(digest(path) == sha, f"Changed preliminary checkpoint: {name}")
        tokens = [(op.name, val) for op, val, _ in pickletools.genops(path.read_bytes())]
        # Four 25-cell fields, the face grid, a 100-component residual and
        # (in the later format) a 100 x 100 Jacobian approximation.
        vectors = [np.frombuffer(v, dtype="<f8") for _, v in tokens if isinstance(v, bytes) and len(v) > 8]
        timed = ("SHORT_BINUNICODE", "target_t") in tokens
        require(list(map(len, vectors)) == [25, 26, 25, 25, 25, 100] + ([10000] if timed else [])
                and all(np.isfinite(v).all() for v in vectors), "Unexpected nonlinear state layout")
        numbers = [v for op, v in tokens if op == "BINFLOAT"]
        first = tokens.index(("SHORT_BINUNICODE", "iteration"))
        stop = tokens.index(("SHORT_BINUNICODE", "B")) if timed else len(tokens)
        integers = [v for op, v in tokens[first:stop] if op in ("BININT1", "BININT2", "BININT")]
        count, dt = integers[0], numbers[0]
        target = numbers[1] if timed else None
        records = np.array(numbers[1+int(timed):]).reshape(count, 7)
        calls = integers[2::2]
        require(integers[1::2] == list(range(1, count+1)) and len(calls) == count and
                np.all(records[:, 0] == dt) and np.all(np.diff(calls) >= 0), "Inconsistent iteration order")
        np.testing.assert_array_equal(records[:, 1], records[:, 3:].max(axis=1))
        residual = vectors[5].reshape(4, 25)
        np.testing.assert_array_equal(np.abs(residual).max(axis=1), records[-1, 3:])
        np.testing.assert_allclose(np.linalg.norm(residual), records[-1, 2], rtol=1e-12, atol=1e-18)
        for i, (call, record) in enumerate(zip(calls, records), 1):
            yield [name, target, i, call, *record.tolist(), int(i == count), int(record[1] < 1e-4)]


def trace_table(rows):
    from rebuild_tables import csv_text
    return csv_text("archive target_s iteration calls dt_s scaled_max residual_l2 T_i T_e psi n_e last below_1e-4", rows)


def nonlinear():
    rows = list(iteration_rows())
    require((DEV / "iterations/residuals.csv").read_text(encoding="utf-8") == trace_table(rows),
            "Saved iteration table differs from original records")
    last = [row for row in rows if row[-2]]
    short = [r for r in last if r[1] == r[4] == 1e-4]
    expected = read(FIRST / "reference_failure_diagnosis.json")["confirmed"]["qualified_short_step"]
    require(len(short) == 1 and short[0][5] == expected["residual"] and short[0][4] == expected["dt_s"],
            "The short step does not match the failure report")
    return {"snapshots": len(last), "iterations": len(rows), "last_below_threshold": sum(r[-1] for r in last),
            "short_step_max_scaled_residual": short[0][5]}


def check():
    shared = ["src/trainable_qlknn.py", "src/train_offline.py", "configs/offline_protocol.json",
              "data/point_train.npz", "data/point_val.npz"]
    shared += [f"weights/A/{name}.json" for name in HEADS.values()]
    for file in shared:
        require(digest(FINAL.parent / file) == digest(FINAL / file), f"Different training input: {file}")
    manifest = DEV / "SHA256SUMS"
    require(digest(manifest) == "8a742305545d60db9e0ecec4829c61c1da7d5d98d256edcacf76c41b519e57b6",
            "Solver-development manifest changed")
    lines = manifest.read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, name = line.split("  ", 1)
        require(digest(child(DEV, name)) == expected, f"Early file changed: {name}")
    ready = read(FIRST / "POINT_DATA_READY.json")
    require(ready["accepted"] and ready["disjoint_background_groups"], "Point split failed audit")
    require(read(FIRST / "interface_gradient_check.json")["passed"], "Missing forward/gradient check")
    require(read(FIRST / "reference_provenance.json")["status"] == "incomplete_quality_not_accepted",
            "Do not treat a preliminary reference as validated")
    with (FIRST / "B_training_history.csv").open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    require(len(records) == 82, "Expected 41 checks at each learning rate")
    score, step, lr = min((float(r["val_loss"]), int(r["update"]), float(r["lr"])) for r in records)
    for directory in (DEV, FINAL):
        done = read(directory / "results/B_DONE.json")
        require(not done["test_labels_used"] and done["all_candidates_completed"], "Invalid selection")
        require((score, step, lr) == (done["validation_score"], done["selected_update"],
                                     done["selected_learning_rate"]), "Point selection changed")
        require(digest(child(directory, done["checkpoint"])) == done["checkpoint_sha256"],
                "Wrong selected parameters")
    differences = {}
    for name in ("B.pkl", "B_lr_1e-05.pkl", "B_lr_3e-05.pkl"):
        a, b = (tensor_bytes(base / "weights" / name) for base in (DEV, FINAL))
        for x, y in zip(a, b):
            require(x.shape == y.shape, "Different parameter shapes")
            np.testing.assert_allclose(x, y, rtol=0., atol=1e-14)
        differences[name] = max(float(np.max(np.abs(x-y))) for x, y in zip(a, b))
    return {"checked_files": len(lines), "shared_files": len(shared),
            "nonlinear": nonlinear(),
            "selection": {"lr": lr, "step": step, "loss": score},
            "max_absolute_parameter_difference": differences,
            "preliminary_reference_status": "incomplete_quality_not_accepted"}


if __name__ == "__main__":
    verify_manifest()
    print(json.dumps(check(), indent=2, allow_nan=False))
