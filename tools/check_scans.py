"""Recompute numerical differences for independent CPU scans and sampled-flux tests."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from audit_experiment import POWERS, audit_grid, data
from check_flux_response import scores
from prepare_training import SOURCE
from recheck_fluxes import CHANNELS, DELIVERY, REFERENCE, compare_spectrum
from replay_reference import FIELDS
from verify import ROOT, digest, require

DEFAULT = ROOT / "provenance/independent_flux"
TIMES = np.arange(0, 81, 2)
INPUTS = "x rho q smag alpha Te ne Ate Ane Ti0 ni0 Ati0 Ani0 Zi0 Ti1 ni1 Ati1 Ani1 Zi1 Ai1".split()


def check_plans(folder):
    from check_standalone import fingerprint, replay_index

    reference = replay_index()
    unequal = []
    max_difference = 0.
    for p in range(17, 24):
        with np.load(folder / f"inputs_{p}MW.npz", allow_pickle=False) as f:
            raw = {name: f[name] for name in f.files}
        require(set(raw) == set(INPUTS) | {"t_s", "spectrum_id"}, "Incorrect input fields")
        np.testing.assert_array_equal(raw["t_s"], TIMES)
        require(raw["spectrum_id"].shape == (41,), "Unexpected spectrum count")
        mask = (raw["rho"] > .25) & (raw["rho"] <= .95)
        np.testing.assert_array_equal(mask, np.tile((np.arange(26) >= 7) & (np.arange(26) < 24), (41, 1)))
        with np.load(folder / f"scans_{p}MW.npz", allow_pickle=False) as scan:
            for k in ("t_s", "spectrum_id"):
                np.testing.assert_array_equal(raw[k], scan[k])
            for name in INPUTS:
                require(raw[name].shape == (41, 26) and np.isfinite(raw[name]).all(), f"Invalid {name} at {p} MW")
                active = raw[name][mask].reshape(41, 17)
                np.testing.assert_array_equal(active, scan[name])
        for index, time in enumerate(TIMES):
            signature = fingerprint({k: raw[k][index].tolist() for k in INPUTS})
            row = reference[p, int(time)]
            require(raw["spectrum_id"][index] == int(row["source"]), "Mismatched input ID")
            if signature != row["input_sha256"]:
                unequal.append([p, int(time)])
            original = compare_input(raw, index, p, int(row["source"]), mask[index])
            if original is not None:
                max_difference = max(max_difference, original)
    if folder.resolve() == DEFAULT.resolve():
        require(not unequal, f"Archived scan input SHA-256 mismatch: {unequal}")
    return {"checked": len(reference), "identical_sha256": len(reference)-len(unequal),
            "different_MW_s": unequal, "max_abs_error_direct_inputs": max_difference}


def compare_input(scan, index, power, spectrum, keep_input=slice(None)):
    original = REFERENCE / f"results/independent_replay/primary2/{power}MW/call{spectrum:05d}.npz"
    if not original.exists():
        return None
    with np.load(original, allow_pickle=False) as src:
        keep = (src["rho"] > .25) & (src["rho"] <= .95)
        x = np.stack([scan[k][index][keep_input] for k in INPUTS])
        y = np.stack([src[k][keep] for k in INPUTS])
        np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-10)
        return float(np.abs(x-y).max())


def scan_rows(folder, power):
    with np.load(folder / f"scans_{power}MW.npz", allow_pickle=False) as f:
        scan = {name: f[name] for name in f.files}
    np.testing.assert_array_equal(scan["t_s"], TIMES)
    for name in INPUTS:
        require(scan[name].shape == (41, 17) and np.isfinite(scan[name]).all(), f"Invalid {name}")
    # One earlier standalone run saved the complete 26-face plan, independent
    # of the nine NPZ inputs used directly by the original scan harness.
    if power == 17:
        from check_standalone import COLD
        plan = data(COLD / "parameters.json")["scan_dict"]
        require(set(plan) == set(INPUTS) and scan["spectrum_id"][3] == 901, "Unexpected 6 s standalone plan")
        rho = np.asarray(plan["rho"])
        mask = (rho > .25) & (rho <= .95)
        for name in INPUTS:
            np.testing.assert_allclose(scan[name][3], np.asarray(plan[name])[mask], rtol=1e-10, atol=1e-10)
    flux = scan["flux_GB"]
    require(flux.shape == (41, 3, 17) and np.isfinite(flux).all(), "Invalid independent spectrum")
    with np.load(DELIVERY / f"{power}MW/physical_fluxes.npz", allow_pickle=False) as src:
        indices = np.searchsorted(src["half_t_s"], TIMES)
        np.testing.assert_array_equal(src["half_t_s"][indices], TIMES)
        np.testing.assert_array_equal(scan["spectrum_id"], src["half_spectrum_id"][indices])
        np.testing.assert_array_equal(scan["rho"], np.tile(src["rho_face"], (41, 1)))
        np.testing.assert_array_equal(src["channels"], CHANNELS)
        original = src["half_flux_GB"][indices]
    rows = []
    for i, time in enumerate(TIMES):
        spectrum = int(scan["spectrum_id"][i])
        delta = compare_input(scan, i, power, spectrum)
        row = dict(power_MW=power, time_s=int(time), spectrum_id=spectrum, archived_input_max_abs_difference=delta)
        rows.append(compare_spectrum(row, flux[i], original[i]))
    return rows


def spectra(folder):
    rows = [r for mw in range(17, 24) for r in scan_rows(folder, mw)]
    with (folder / "comparison.csv").open(encoding="utf-8", newline="") as stream:
        recorded = list(csv.DictReader(stream))
    require(len(rows) == len(recorded) == 287, "Missing independent spectra")
    for a, b in zip(rows, recorded):
        require(a.keys() == b.keys(), "Unexpected scan columns")
        for k, value in a.items():
            if isinstance(value, float):
                require(np.isclose(value, float(b[k]), rtol=1e-10, atol=1e-15), f"Changed flux error in {k}")
            else:
                require(b[k] == ("" if value is None else str(value)), f"Changed scan entry in {k}")
    inputs = [x["archived_input_max_abs_difference"] for x in rows if x["archived_input_max_abs_difference"] is not None]
    stats = {"scans": len(rows), "exact": sum(r["exact"] for r in rows), "close": sum(r["close"] for r in rows),
             "direct_scan_input_comparisons": len(inputs), "max_input_difference": max(inputs)}
    report = data(folder / "summary.json")
    require(all(v == report[k] for k, v in stats.items()) and report["live"], "Summary does not match the scans")
    # The original per-frame review ran a different binary. Match the time,
    # source and three channel maxima without equating the two precision tests.
    from check_standalone import replay_index
    prior = replay_index()
    cases = []
    for r in rows:
        key = r["power_MW"], r["time_s"]
        old = prior[key]
        require(r["spectrum_id"] == int(old["source"]), "Different reference spectrum")
        if old["identical"] == "False":
            archived = [float(old["max_abs_" + name]) for name in ("efi_GB", "efe_GB", "pfe_GB")]
            new = [r[channel+"_max_abs"] for channel in CHANNELS]
            cases.append(dict(power_MW=key[0], time_s=key[1], original=archived, current=new))
    require(len(cases) == 5, "Unexpected original discrepancy count")
    stats["historical_exceptions"] = cases
    stats["historical_identical_count"] = len(prior)-len(cases)
    stats["max_difference_from_original_exception_maxima"] = float(max(
        abs(u-v) for item in cases for u, v in zip(item["original"], item["current"])))
    stats["validated_17MW_6s_standalone_plan"] = True
    stats["max_relative_l2"] = {}
    for key in CHANNELS:
        name = key + "_relative_l2"
        row = max(rows, key=lambda v: v[name])
        np.testing.assert_allclose(row[name], report["max_relative_l2"][key], rtol=1e-11, atol=1e-16)
        stats["max_relative_l2"][key] = {"value": row[name], "MW": row["power_MW"], "time_s": row["time_s"]}
    stats["input_build"] = {k: report[k] for k in ("compiler", "flags", "driver_sha256", "mpi_ranks") if k in report}
    stats["relative_l2_above_1e_minus_4"] = [[r["power_MW"], r["time_s"]] for r in rows
        if max(r[k + "_relative_l2"] for k in CHANNELS) > 1e-4]
    stats["outside_tolerance_s"] = {str(p): [r["time_s"] for r in rows if r["power_MW"] == p and not r["close"]]
                                    for p in range(17, 24)}
    return stats, rows


def sample_test(folder, mw, reference, rows):
    report = data(folder / f"response-{mw}.json")
    require(report["power_MW"] == mw and report["scans_sha256"] == digest(folder / f"scans_{mw}MW.npz"),
            "The score diagnostic and spectra refer to different runs")
    require(report["changed_times_s"] == [r["time_s"] for r in rows if r["power_MW"] == mw and not r["exact"]],
            "Incorrect changed-time list")
    targets = {"published": reference[0][mw]}
    with np.load(folder / f"test_{mw}MW.npz", allow_pickle=False) as f:
        require(f["power_MW"].item() == mw, "Power mismatch")
        np.testing.assert_array_equal(f["t_s"], TIMES)
        np.testing.assert_array_equal(f["fields"], FIELDS[:3])
        for method in ("control", "independent"):
            y = f[method]
            require(y.shape == (41, 25, 3) and np.isfinite(y).all() and y.min() > 0, "Invalid profile")
            np.testing.assert_array_equal(y[0], targets["published"][0])
            targets[method] = y
    control = targets["control"]
    delta = np.linalg.norm(targets["independent"]-control, axis=1) / np.maximum(np.linalg.norm(control, axis=1), 1e-30)
    for key, value in zip(FIELDS[:3], delta.max(axis=0)):
        np.testing.assert_allclose(value, report["sampled_profile_max_relative_l2_vs_control"][key], rtol=1e-9, atol=1e-14)
    result = scores(mw, targets, reference)
    for method, details in result.items():
        stored = report["results"][method]
        for path, value in details["scores"].items():
            np.testing.assert_allclose(value, stored["scores"][path], rtol=1e-10, atol=1e-13)
        np.testing.assert_allclose(details["point_gain_percent"], stored["point_gain_percent"], rtol=0, atol=1e-10)
    return result


def check(grid, folder=DEFAULT, only_scans=False):
    stats, rows = spectra(folder)
    result = {"inputs": check_plans(folder), "spectra": stats}
    if not only_scans:
        # Average the three scores before dividing. Do not average percentages.
        by_power = {p: sample_test(folder, p, grid, rows) for p in POWERS}
        aggregate = {}
        for name in ("published", "control", "independent"):
            avg = {path: float(np.mean([by_power[p][name]["scores"][path] for p in POWERS]))
                   for path in by_power[POWERS[0]][name]["scores"]}
            aggregate[name] = dict(scores=avg, point_gain_percent=100 * (1 - avg["point_multi"]/avg["point_single"]))
        result["fixed_predictions"] = aggregate
        result["gain_change_percentage_points"] = (aggregate["independent"]["point_gain_percent"]
                                                   - aggregate["control"]["point_gain_percent"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DEFAULT)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--only-inputs", action="store_true", help="Check all 287 26-face inputs without MPI")
    select.add_argument("--only-scans", action="store_true", help="Skip the three paired sensitivity comparisons")
    args = parser.parse_args()
    result = check_plans(args.directory) if args.only_inputs else check(None if args.only_scans else audit_grid(SOURCE), args.directory, args.only_scans)
    print(json.dumps(result, indent=2, allow_nan=False))
