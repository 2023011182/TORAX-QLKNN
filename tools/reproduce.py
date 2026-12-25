"""Rebuild the reported numbers from the frozen experiment using only NumPy."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

import audit_experiment as audit
import boundary_flux
import check_conversion
import check_development
import check_figures
import check_receipts
import check_replays
import check_scans
import check_standalone
import check_supplement
import cpu_qlknn
import rebuild_tables
import render_feedback
from verify import ROOT, check_sources, check_tables, check_weights, digest, require, verify_manifest


def reproduce(out):
    out = out.resolve()
    require(not out.exists() and not out.is_relative_to(ROOT / "coursework"),
            "Choose a new output folder outside coursework, e.g. --output reproduced/run2")
    require(not sys.flags.optimize, "Run without -O to keep all integrity checks")
    records = verify_manifest()
    root = ROOT / "coursework"
    config = json.loads((ROOT / "provenance/study.json").read_bytes())
    check_weights()
    check_sources(config, root)
    audit.audit_evidence(root)
    grid = audit.audit_grid(root)
    audit.audit_points(root)
    audit.audit_training(root, grid[-1])
    point_rows, max_error = cpu_qlknn.run(root)
    rows, traces = rebuild_tables.compute(root, grid)
    # Only after computing the tables do we compare to the manuscript.
    tables = rebuild_tables.render(rows)
    check_tables(config)
    metrics = audit.audit_tests(root, grid)
    require(len(traces) == 8 * 3 * 40 and len(point_rows) == 8 * 8, "Incomplete diagnostics")
    result = {
        "mode": "archived trajectories plus fresh NumPy point predictions; no retraining",
        "python": sys.version.split()[0], "numpy": np.__version__,
        "archive_manifest_sha256": digest(ROOT / "provenance/coursework.sha256"),
        "verified_files": len(records), "reconstructed_table_rows": sum(map(len, rows.values())),
        "point_predictions": 8 * 4000 * 8, "max_abs_prediction_difference": max_error,
        "test_frames_per_path": len(traces) // 8, "fixed_weights_cap128": metrics,
    }
    extra = {
        "manuscript_galleries": check_figures.check(grid),
        "cpu_evaluation_receipts": check_receipts.check(grid),
        "independent_flux": check_scans.check(grid),
        "transport_error_history": check_replays.check("transport"),
        "flux_error_history": check_replays.check("flux"),
        "coupled_first_steps": check_replays.check("live"),
        "snapshot_conversions": check_conversion.check(),
        "reference": {
            "spatial_frame_comparisons": check_supplement.spatial_masks(),
            "refinement": check_supplement.refinements(),
            "flux_checks": check_supplement.flux_comparisons(),
            "standalone_17MW": check_standalone.checks(),
            "additional_22MW_spectra": boundary_flux.compare_check(),
            "history": check_supplement.history(),
        },
        "solver_development": check_development.check(),
    }
    earlier = ROOT / "legacy/reduced_transport/verify_backup.py"
    result_check = subprocess.run([sys.executable, "-X", "utf8", "-B", str(earlier)],
                                  check=True, stdout=subprocess.PIPE)
    extra["reduced_transport"] = json.loads(result_check.stdout)
    require(extra["reduced_transport"]["files_verified"] == 112, "Incomplete earlier study")
    print("OK  Supplementary diagnostics, 63 development records and 30 reduced-model trajectories")
    files = {
        "feedback.svg": render_feedback.render(traces),
        "supplement.json": json.dumps(extra, allow_nan=False, indent=2) + "\n",
        "summary.json": json.dumps(result, allow_nan=False, indent=2) + "\n",
        "per_frame.csv": rebuild_tables.csv_text("power_mw path time_s score", traces),
        "pointwise.csv": rebuild_tables.csv_text("path channel n_valid rmse normalized_rmse", point_rows),
    }
    files.update({"tables/" + name: text for name, text in tables.items()})
    out.mkdir(parents=True)
    (out / "tables").mkdir()
    for name, text in files.items():
        with (out / name).open("x", encoding="utf-8", newline="") as stream:
            stream.write(text)
    print(files["summary.json"])
    print("OK  Results written to", out)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced/numbers"))
    reproduce(parser.parse_args().output)
