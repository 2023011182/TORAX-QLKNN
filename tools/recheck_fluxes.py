"""Rebuild local QuaLiKiz inputs from saved TORAX states and optionally run live MPI.

Each frame is independent. No interpolation or trajectory integration takes place.
The archived fluxes are used for comparison only. Run on a trusted checkout.
"""
import argparse
import csv
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory

import numpy as np

from check_qualikiz import REFERENCE, require_mpi
from replay_reference import FIELDS, prepare_driver, snapshot
from run_stage import isolated_torax
from verify import ROOT, digest, require, verify_manifest

DELIVERY = REFERENCE / "deliverables"
CHANNELS = ("efi_GB_main_ion", "efe_GB", "pfe_GB")


def get_plan_builder(engine, config):
    from absl import flags
    import jax
    import jax.numpy as jnp
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["recheck_fluxes"])
    rg = engine.rg
    jax.config.update("jax_disable_jit", False)
    cfg = rg.torax.ToraxConfig.from_dict(config)
    component = cfg.transport.core_transport_models["qlknn"]
    model = component.build_transport_model()

    @jax.jit
    def inputs(t, geo, core, pedestal):
        params = component.build_runtime_params(t)
        structure = cfg.pedestal.structure_model.build_runtime_params(t)
        boundary = pedestal.to_internal_boundary_conditions(
            geo=geo, core_profiles=core, pedestal_profile_form=structure.pedestal_profile_form)
        # These runs have no extra internal profile constraints.
        mask = jnp.logical_and(pedestal.is_active, boundary.get_two_point_face_mask(geo))
        local = model._prepare_qualikiz_inputs(
            transport=params, geo=geo, core_profiles=core, two_point_mask=mask)
        return local, params

    def build(state):
        geom, core = state.geometry, state.core_profiles
        local, transport = jax.tree.map(np.asarray, inputs(state.t, geom, core, state.pedestal_output))
        return rg.qtm._extract_qualikiz_plan(
            qualikiz_inputs=local, transport=transport, geo=geom, core_profiles=core)
    return build


def check_source(plan, spec, mw, keep):
    # Nine original audit inputs are available for a direct 20-channel check.
    saved = REFERENCE / f"results/independent_replay/primary2/{mw}MW/call{spec:05d}.npz"
    if not saved.is_file():
        return None
    maximum = 0.
    with np.load(saved, allow_pickle=False) as original:
        for name, values in plan["scan_dict"].items():
            x, y = values[keep], original[name][keep]
            np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-10, err_msg=f"Spectrum {spec}, {name}")
            maximum = max(maximum, float(np.max(np.abs(x-y))))
    return maximum


def compare_spectrum(row, flux, target):
    """Use the same channel-wise statistics for live and saved spectra."""
    row["exact"] = bool(np.array_equal(flux, target))
    row["close"] = bool(np.allclose(flux, target, rtol=1e-7, atol=1e-9))
    for name, a, b in zip(CHANNELS, flux, target):
        row[name + "_max_abs"] = float(np.max(np.abs(a-b)))
        row[name + "_relative_l2"] = float(np.linalg.norm(a-b) / max(1e-30, np.linalg.norm(b)))
    return row


def execute_case(mw, times, out, build, worker):
    record = DELIVERY / f"{mw}MW"
    src = record / "torax_states_2s.pkl"
    with src.open("rb") as f:
        data = pickle.load(f)
    require(data["complete"] and data["verified"] and data["power_MW"] == mw, f"Wrong states: {mw}")
    require(data["metadata"]["config_sha256"] == digest(record / "configuration.json"), "Config mismatch")
    scans, full_inputs, report, values = [], [], [], []
    with np.load(record / "reference_2s.npz", allow_pickle=False) as states, \
         np.load(record / "physical_fluxes.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(states["t_s"], np.arange(0., 81., 2.))
        np.testing.assert_array_equal(saved["channels"], CHANNELS)
        entries = np.searchsorted(saved["half_t_s"], times)
        np.testing.assert_array_equal(saved["half_t_s"][entries], times)
        ids = saved["half_spectrum_id"][entries]
        targets = saved["half_flux_GB"][entries]
        for i, sec in enumerate(times):
            state = data["states"][sec//2]
            require(float(state.t) == sec, "Wrong input time")
            for key, actual in zip(FIELDS, snapshot(state)):
                np.testing.assert_array_equal(actual, states[key][sec//2])
            plan = build(state)
            raw = plan["scan_dict"]
            keep = (raw["rho"] > .25) & (raw["rho"] <= .95)
            np.testing.assert_array_equal(raw["rho"][keep], saved["rho_face"])
            spec = int(ids[i])
            checked_delta = check_source(plan, spec, mw, keep)
            full_inputs.append({name: np.asarray(profile).copy() for name, profile in raw.items()})
            require(len(raw) == 20 and all(v.shape == (26,) and np.isfinite(v).all()
                                           for v in full_inputs[-1].values()), "Invalid full scan")
            for name, profile in raw.items():
                raw[name] = np.asarray(profile)[keep].copy()
                require(raw[name].shape == (17,) and np.isfinite(raw[name]).all(), f"Invalid scan: {name}")
            scans.append({name: v.copy() for name, v in raw.items()})
            row = {"power_MW": mw, "time_s": sec, "spectrum_id": spec,
                   "archived_input_max_abs_difference": checked_delta}
            if worker is not None:
                y = worker.evaluate(plan, maxruns=1)
                require(worker.mode == 1, "Expected full-contour evaluation")
                flux = np.stack([y["efi_GB"][:, 0], y["efe_GB"], y["pfe_GB"]])
                require(flux.shape == (3, 17) and np.isfinite(flux).all(), "Invalid flux result")
                values.append(flux)
                print(f"{mw} MW, {sec} s: finished spectrum {spec}", flush=True)
            report.append(row)
    packed = {k: np.stack([x[k] for x in full_inputs]) for k in full_inputs[0]}
    np.savez_compressed(out / f"inputs_{mw}MW.npz", t_s=times, spectrum_id=ids, **packed)
    arrays = {k: np.stack([x[k] for x in scans]) for k in scans[0]}
    if worker is not None:
        generated = np.stack(values)
        arrays["flux_GB"] = generated
        for row, flux, target in zip(report, generated, targets):
            compare_spectrum(row, flux, target)
    np.savez_compressed(out / f"scans_{mw}MW.npz", t_s=times, spectrum_id=ids, **arrays)
    return report


def main(args):
    require(sys.platform == "linux" and not sys.flags.optimize, "Use Linux without -O")
    require(not args.strict or args.run, "--strict requires --run")
    verify_manifest()
    if args.run:
        require_mpi(args.cores)
    out = args.output.resolve()
    require(not out.exists() and not out.is_relative_to(ROOT / "coursework"), "Choose a new directory")
    out.mkdir(parents=True)
    powers = sorted(set(args.powers))
    times = sorted(set(args.times))
    report = []
    sys.dont_write_bytecode = True
    with TemporaryDirectory(dir=out) as tmp, isolated_torax(out, trainable=False):
        # Only generic heating power changes. Transport and geometry must agree.
        args.power = powers[0]
        args.recorded_transport, args.recorded_flux, args.use_archived = not args.run, False, False
        conf = prepare_driver(Path(tmp), args, DELIVERY / f"{args.power}MW")
        import advance_series as engine
        if args.run:
            driver_digest = digest(Path(tmp) / "qlk_reference/src/qlk_repeat")
            build_record = json.loads((args.build / "build.json").read_bytes())
            require(driver_digest == build_record["binaries"]["qlk_repeat"], "Wrong MPI driver")
        build = get_plan_builder(engine, conf)
        worker = engine.Worker(args.cores) if args.run else None
        try:
            for mw in powers:
                raw = json.loads((DELIVERY / f"{mw}MW/configuration.json").read_bytes())
                base = json.loads((DELIVERY / f"{args.power}MW/configuration.json").read_bytes())
                raw.pop("sources")
                base.pop("sources")
                require(raw == base, "Non-source configuration changed")
                report.extend(execute_case(mw, times, out, build, worker))
                with (out / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(report[0]))
                    writer.writeheader()
                    writer.writerows(report)
                print(f"Checked {mw} MW, {len(times)} states.", flush=True)
        finally:
            if worker is not None:
                worker.close()
    checked = [r["archived_input_max_abs_difference"] for r in report
               if r["archived_input_max_abs_difference"] is not None]
    summary = {"powers_MW": powers, "times_s": times, "scans": len(report),
               "direct_scan_input_comparisons": len(checked), "max_input_difference": max(checked, default=None),
               "live": args.run}
    if args.run:
        summary.update({"driver_sha256": driver_digest, "compiler": build_record["compiler"],
                        "flags": build_record["flags"], "mpi_ranks": args.cores})
        summary.update({"exact": sum(r["exact"] for r in report),
                        "close": sum(r["close"] for r in report),
                        "max_relative_l2": {k: max(r[k+"_relative_l2"] for r in report) for k in CHANNELS}})
    (out / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary))
    require(not args.strict or summary["close"] == len(report), "Some scans differ. Inspect comparison.csv.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--run", action="store_true", help="Execute the rebuilt Fortran code on each input")
    p.add_argument("--strict", action="store_true", help="Require all fluxes to match at rtol=1e-7 and atol=1e-9")
    p.add_argument("--build", type=Path, default=Path("reproduced/build"))
    p.add_argument("--cores", type=int, default=2)
    p.add_argument("--powers", nargs="+", type=int, choices=range(17, 24), default=list(range(17, 24)))
    p.add_argument("--times", nargs="+", type=int, choices=range(0, 81, 2), default=list(range(0, 81, 2)))
    main(p.parse_args())
