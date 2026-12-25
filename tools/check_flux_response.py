"""Post hoc sensitivity of fixed predictions to 41 sampled fluxes, per test power.

Both integrations use the same stored coefficients at all other times.
This is not an error bound or a fresh, fully coupled QuaLiKiz trajectory.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_experiment import POWERS, audit_grid
from compare_run import FIXED
from prepare_training import EXP, SOURCE, REF
from rebuild_tables import ORDER, profile_stats
from replay_reference import FIELDS, sample_indices
from saved_flux import SavedFlux
from verify import ROOT, require, digest, verify_manifest


def read_run(folder, label, power, grid, flux):
    meta = json.loads((folder / "comparison.json").read_bytes())
    require(meta["power_MW"] == power and meta["grid"] == "fine" and meta["end_s"] == 80
            and meta["integrated_steps"] == meta["total_steps_for_80s"]
            and meta["input_grid_sha256"] == digest(grid) and meta["flux_file_sha256"] == digest(flux)
            and meta["sample_source"] == label and meta["max_residual"] <= 1e-8,
            "Invalid replay metadata")
    with np.load(grid, allow_pickle=False) as saved, np.load(folder / "states.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["t_s"], saved["t_s"])
        ids = sorted(sample_indices(z["t_s"]))
        y = np.stack([z[k][ids] for k in FIELDS[:3]], axis=-1)
        require(y.shape == (41, 25, 3) and np.isfinite(y).all() and y.min() > 0, "Invalid outputs")
        for key in FIELDS:
            delta = np.linalg.norm(z[key]-saved[key], axis=1) / np.maximum(np.linalg.norm(saved[key], axis=1), 1e-30)
            np.testing.assert_allclose(delta.max(), meta["max_relative_l2"][key], rtol=1e-9, atol=1e-15)
    return y, max(meta["max_relative_l2"].values())


def scores(power, targets, grid):
    references, volumes, keep, scales = grid
    result = {}
    for variant, profiles in targets.items():
        paths = {}
        for key in ORDER:
            file = SOURCE / EXP / FIXED / f"profiles_{key}_{power}.npz"
            with np.load(file, allow_pickle=False) as z:
                np.testing.assert_array_equal(z["reference"], references[power])
                _, trace = profile_stats(z["prediction"], profiles, volumes[power], keep, scales)
                paths[key] = float(trace.mean())
        result[variant] = {"scores": paths, "point_gain_percent":
                           100 * (1 - paths["point_multi"]/paths["point_single"])}
    return result


def check(power, control, variant, scan, samples=None):
    verify_manifest()
    reference = SOURCE / REF / f"{power}MW"
    grid = reference / "fine_all_steps.npz"
    with np.load(grid, allow_pickle=False) as z:
        base = SavedFlux.samples(reference, z["t_s"], "archive")
        new = SavedFlux.samples(reference, z["t_s"], scan)
    fixed = audit_grid(SOURCE)
    a, err = read_run(control, "archive", power, grid, reference / "physical_fluxes.npz")
    b, err2 = read_run(variant, "independent", power, grid, scan)
    if samples is not None:
        require(not samples.resolve().is_relative_to(ROOT / "coursework"), "Protect the archive")
        with samples.open("xb") as stream:
            np.savez_compressed(stream, power_MW=power, t_s=np.arange(0., 81., 2.),
                                fields=FIELDS[:3], control=a, independent=b)
    both = scores(power, {"published": fixed[0][power], "control": a, "independent": b}, fixed)
    effects = {k: both["independent"]["scores"][k] - both["control"]["scores"][k] for k in ORDER}
    delta = np.linalg.norm(b-a, axis=1) / np.maximum(np.linalg.norm(a, axis=1), 1e-30)
    return {
        "scope": "Diagnostic only. Fixed cap-128 predictions. Only the 41 spectral inputs at export times vary.",
        "power_MW": power, "scans_sha256": digest(scan),
        "changed_times_s": base.times[np.any(base.flux != new.flux, axis=(1, 2))].tolist(),
        "control_max_relative_l2_vs_published": err, "control_within_1e_minus_7": err <= 1e-7,
        "independent_max_relative_l2_vs_published": err2,
        "sampled_profile_max_relative_l2_vs_control": dict(zip(FIELDS[:3], delta.max(axis=0).tolist())),
        "independent_minus_control_scores": effects,
        "gain_change_percentage_points": both["independent"]["point_gain_percent"] - both["control"]["point_gain_percent"],
        "results": both,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("power", type=int, choices=POWERS)
    p.add_argument("control", type=Path, help="Run with --sampled-flux archive")
    p.add_argument("variant", type=Path, help="Run with --sampled-flux <file>")
    p.add_argument("scan", type=Path, help="Output scans_<power>MW.npz from recheck_fluxes.py --run")
    p.add_argument("output", type=Path)
    p.add_argument("--save-samples", type=Path, help="Write both newly integrated 41-frame profile sets to NPZ")
    args = p.parse_args()
    require(not args.output.resolve().is_relative_to(ROOT / "coursework"), "Protect the archive")
    require(not args.output.exists() and (args.save_samples is None or
            args.save_samples.resolve() != args.output.resolve()), "Use distinct new output files")
    report = check(args.power, args.control, args.variant, args.scan, args.save_samples)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Control within tolerance:", report["control_within_1e_minus_7"])
    print("Change in relative gain (percentage points):", report["gain_change_percentage_points"])
    print("See", args.output)
