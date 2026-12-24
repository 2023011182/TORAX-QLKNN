"""Cross-check reference diagnostics and the 17 MW history sensitivity analysis.

Run without JAX or pickle. Aggregate diagnostics are reported separately from
calculations that can be repeated from first-principles or from full arrays.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from verify import ROOT, digest, require, verify_manifest

HOME = ROOT / "coursework"
EX = HOME / "qlk_experiments"
REF = HOME / "qlk_reference/deliverables"
DIAG = REF / "diagnostics"
NAMES = ("T_i_keV", "T_e_keV", "n_e_m3")
PCT = ("Ti_pct", "Te_pct", "ne_pct")


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(x, expected):
    np.testing.assert_allclose(x, expected, rtol=1e-10, atol=1e-12)


def spatial_masks():
    """Compare every reported coarse/fine difference directly with the raw arrays."""
    where = DIAG / "scoring_domain"
    observations = rows(where / "frames.csv")
    header = read(where / "summary.json")
    regions = {(r["MW"], r["region"]): r for r in header["regions"]}
    require(len(regions) == 14 and len(observations) == 1722, "Missing scoring domain")
    for mw in range(17, 24):
        root = REF / f"{mw}MW"
        with np.load(root / "coarse_all_steps.npz", allow_pickle=False) as lo, \
             np.load(root / "fine_all_steps.npz", allow_pickle=False) as hi:
            t = lo["t_s"]
            np.testing.assert_array_equal(t, hi["t_s"][::2])
            frames = np.flatnonzero(np.isin(t, np.arange(0, 81, 2)))
            rho = lo["rho"]
            for name, mask in (("full", np.ones_like(rho, bool)), ("scoring", (rho >= .25) & (rho < .90))):
                region = regions[mw, name]
                require(int(mask.sum()) == region["radial_cells"] and len(t) == region["paired_times"],
                        "Grid or mask changed")
                volumes = lo["volume_m3"][:, mask]
                for field in NAMES:
                    y = hi[field][::2, mask]
                    diff = lo[field][:, mask] - y
                    v = 100 * np.sqrt(np.sum(volumes * diff**2, axis=1) / np.sum(volumes * y**2, axis=1))
                    saved = [r for r in observations if int(r["mw"]) == mw and r["region"] == name
                             and r["variable"] == field]
                    check([float(r["t"]) for r in saved], t[frames])
                    check([float(r["coarse_vs_fine_pct"]) for r in saved], v[frames])
                    meta = region[field]
                    check([v.max(), t[np.argmax(v)], v[frames].max(), t[frames][np.argmax(v[frames])]],
                          [meta[k] for k in ("max_pct", "t_at_max", "frame_max_pct", "frame_t_at_max")])
                    require(int((v >= 1).sum()) == meta["matching_instants_at_or_above_1pct"]
                            and int((v[frames] >= 1).sum()) == meta["frames_at_or_above_1pct"],
                            "Mismatch in one-percent crossings")
    return len(observations)


def columns(records, keys=PCT):
    return np.array([[float(row[k]) for k in keys] for row in records])


def refinements():
    recheck = DIAG / "local_grid_17"
    meta = read(recheck / "summary.json")
    values = columns(rows(recheck / "matched.csv"))
    require(len(values) == meta["matched_times"] == 160, "17 MW refinement length")
    check(values.max(0), meta["max_pct"])
    check(values[-1], meta["final_pct"])
    peaks = {}
    recheck = DIAG / "local_grid_22"
    table = rows(recheck / "matched.csv")
    for item in read(recheck / "summary.json")["results"]:
        subset = [row for row in table if row["pair"] == item["pair"]]
        times = np.array([float(row["time_s"]) for row in subset])
        y = columns(subset)
        require(len(y) == item["compared"] and times[-1] == 20, "22 MW refinement length")
        check(y.max(0), item["peak_pct"])
        check(times[y.argmax(axis=0)], item["worst_s"])
        check(y[-1], item["at_20s_pct"])
        peaks[item["pair"]] = float(y[:, 1].max())
    require(len(table) == 312 and len(peaks) == 3, "22 MW refinement pairs")
    return {"17MW_matched_times": len(values), "22MW_Te_peak_percent": peaks}


def flux_comparisons():
    place = DIAG / "independent_flux_reviews"
    original = read(place / "summary.json")
    scans = rows(place / "replay_comparison.csv")
    require(len(scans) == original["samples"] == 287, "Expected seven by 41 archived checks")
    differs = {}
    for power in range(17, 24):
        subset = [r for r in scans if int(r["MW"]) == power]
        with np.load(REF / f"{power}MW/physical_fluxes.npz", allow_pickle=False) as f:
            t = f["half_t_s"]
            keep = np.isin(t, np.arange(0, 81, 2))
            check([float(r["time_s"]) for r in subset], t[keep])
            np.testing.assert_array_equal([int(r["source"]) for r in subset], f["half_spectrum_id"][keep])
        for row in subset:
            same = row["independent_flux_sha256"] == row["saved_flux_sha256"]
            delta = [float(row["max_abs_" + k + "_GB"]) for k in ("efi", "efe", "pfe")]
            require(same == (row["identical"] == "True") == (max(delta) == 0), "Flux replay mismatch")
            if not same:
                differs[power, int(row["time_s"])] = delta
    require(set(differs) == {(x["MW"], x["time_s"]) for x in original["differing"]}, "Unexpected exceptions")
    require(len(scans)-len(differs) == original["exact"], "Count of identical independent evaluations")
    paired = {}
    for name in ("paired_followup", "paired_followup_23"):
        folder = DIAG / name
        table = rows(next(folder.glob("*.csv")))
        source = read(folder / "summary.json")
        for detail in source.get("scenarios", [source]):
            key = (detail["MW"], detail["start"])
            check([detail["difference_GB"][k + "_GB"] for k in ("efi", "efe", "pfe")], differs[key])
            if key[0] == 23:
                y = columns(table)
            else:
                part = [r for r in table if (int(r["MW"]), float(r["t0_s"])) == key]
                y = columns(part, ["between_runs_" + k for k in ("Ti", "Te", "ne")])
            require(len(y) == detail["steps"], "Restart length changed")
            check(y.max(axis=0), detail["max_response_pct"])
            check(y[-1], detail["final_response_pct"])
            paired[key] = float(y.max())
    return {"archived_live_scans": len(scans), "identical": original["exact"],
            "differences_MW_s": list(differs), "followups_MW_s": list(paired),
            "scope": "Rechecked saved comparison logs and paired response tables, without running MPI."}


def history(older=None):
    where = HOME / "qlk_gridcheck17/evidence/exact_time_repetition"
    meta = read(where / "summary.json")
    samples = rows(where / "matched.csv")
    require(meta["rows"] == digest(where / "matched.csv"), "Matched history CSV changed")
    for name in ("full", "scoring"):
        sub = [r for r in samples if r["region"] == name]
        t = np.array([float(r["old_t"]) for r in sub])
        check(t, [float(r["new_t"]) for r in sub])
        a = columns(sub)
        for i, key in enumerate(PCT):
            check([a[:, i].max(), t[a[:, i].argmax()]], meta[name][key])
    report = read(EX / "metrics/history_sensitivity_17.json")
    require(report["record"] == digest(where / "summary.json"), "Time-grid study changed")
    n = read(EX / "checks/training_windows.json")
    weights, scale = np.asarray(n["weight"]), np.asarray(n["scales"])

    def timeseries(x, y):
        return ((((x-y)/scale)**2)*weights[None, :, None]).sum(axis=1).mean(axis=1)

    def summarize(v, r):
        check([v.mean(), v[:33].mean(), v[33:].mean()], [r["all36"], r["shared33"], r["last3"]])
        check(v[33:], r["final3"])

    with np.load(REF / "17MW/reference_2s.npz", allow_pickle=False) as z:
        fine = np.stack([z[k][1:37] for k in NAMES], axis=-1)
    if older:
        with np.load(older, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["t_s"], [68, 70, 72])
            old = np.concatenate([fine[:33], np.stack([f[k] for k in NAMES], axis=-1)])
            require(old.shape == fine.shape, "Old trajectory has wrong shape")
            summarize(timeseries(old, fine), report["prefix_differences"])
    for name, case in report["scores"].items():
        src = EX / f"metrics/profiles_{name}_17.npz"
        require(digest(src) == case["source"], f"Changed forecast: {name}")
        with np.load(src, allow_pickle=False) as z:
            pred = z["prediction"][1:37]
        score = timeseries(pred, fine)
        summarize(score, case["new"])
        # The two grids have the same first 33 scored states. Optionally verify
        # the superseded final three states against their original profile arrays.
        earlier = timeseries(pred, old) if older else np.r_[score[:33], case["old"]["final3"]]
        summarize(earlier, case["old"])
    for pair in report["paired"]:
        a, b = (report["scores"][pair[k]] for k in ("first", "second"))
        for horizon in ("all36", "last3"):
            for which in ("old", "new"):
                d = a[which][horizon] - b[which][horizon]
                check([d, 100*d/a[which][horizon]],
                      [pair[horizon][which][key] for key in ("delta", "relative_pct")])
    return {"matched_history_rows": len(samples), "models": len(report["scores"]),
            "pairs": len(report["paired"]), "revised_17MW_frames_recomputed": 36,
            "old_17MW_frames_recomputed": 36 if older else 33,
            "older_inputs": "old profiles supplied" if older else "stored individual scores at 68, 70 and 72 s"}


def run(older=None):
    verify_manifest()
    return {"spatial_frame_comparisons": spatial_masks(), "refinement_tables": refinements(),
            "flux_checks": flux_comparisons(), "history": history(older)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-17", type=Path, help="Optional superseded 17 MW fine profiles at 68, 70 and 72 s")
    print(json.dumps(run(parser.parse_args().old_17), allow_nan=False, indent=2))
