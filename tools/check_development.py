"""Check the pre-study solver diagnostics and first point fit without unpickling."""
import csv
import json
import pickletools

import numpy as np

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


def check():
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
    return {"checked_files": len(lines), "selection": {"lr": lr, "step": step, "loss": score},
            "max_absolute_parameter_difference": differences,
            "preliminary_reference_status": "incomplete_quality_not_accepted"}


if __name__ == "__main__":
    verify_manifest()
    print(json.dumps(check(), indent=2, allow_nan=False))
