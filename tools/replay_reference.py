"""Reintegrate one accepted time grid using the original TORAX/SBDF2 and live QuaLiKiz.

Live mode uses configuration, geometry and accepted time coordinates only.
--recorded-transport reuses turbulent transport coefficients on all 26 faces.
--recorded-flux supplies the original spectral outputs instead of rerunning MPI.
No mode feeds archived state profiles back into the trajectory.
Each invocation starts from the original initial conditions, in a new directory.
"""
import argparse
import json
import os
import pickle
from pathlib import Path
import shutil
import sys

import numpy as np

from check_qualikiz import REFERENCE, TOOLS, WORK, engines, executable, require_mpi
from run_stage import isolated_torax
from verify import ROOT, digest, require, verify_manifest

ORIGINAL = "/root/shared-nvme/coursework"
FIELDS = ("T_i_keV", "T_e_keV", "n_e_m3", "psi_Wb", "q_face")


def prepare_driver(out, args, record):
    src = out / "src"
    src.mkdir()
    sub = out / "qlk_reference/src"
    sub.mkdir(parents=True)
    (out / "qlk_reference/results").mkdir()
    no_mpi = args.recorded_flux or (args.recorded_transport and not getattr(args, "refresh_boundaries", False))
    binary, driver = engines(None if args.use_archived or no_mpi else args.build)
    exe = executable(binary, out / "vendor/QuaLiKiz/QuaLiKiz")
    executable(driver, sub / "qlk_repeat")
    shutil.copyfile(WORK / "vendor/iterhybrid.mat2cols", out / "vendor/iterhybrid.mat2cols")
    shutil.copyfile(WORK / "src/reference_solver.py", src / "reference_solver.py")
    # Relocate just the installation directory and executable. Run as a normal user.
    text = (WORK / "src/reference_generate.py").read_text()
    for old, new in ((repr(ORIGINAL + "/vendor/QuaLiKiz/QuaLiKiz"), repr(str(exe))),
                     (repr(ORIGINAL), repr(str(out)))):
        require(text.count(old) == 1, "Unexpected reference generator path")
        text = text.replace(old, new)
    (src / "reference_generate.py").write_text(text, encoding="utf-8")
    provenance = json.loads((record / "provenance.json").read_bytes())["hashes"]
    for name in ("base", "worker", "pilot", "sbdf", "compare_verified", "export_checked", "advance_series"):
        rel = f"src/{name}.py"
        source = REFERENCE / rel
        require(digest(source) == provenance[rel], f"Reference code changed: {name}")
        shutil.copyfile(source, sub / source.name)
    sys.path[:0] = [str(sub), str(src), str(TOOLS)]
    os.environ.update(MW=str(args.power), CORES=str(args.cores), RUNS="1",
                      CASE="full" + str(args.power), DRIVER="qlk_repeat", TAPER="1",
                      JAX_ENABLE_X64="true", JAX_PLATFORMS="cpu", MAXR="2.1")
    for option in ("SCHEDULE", "REFERENCE_SOLVER", "REFERENCE_ADAPTIVE"):
        os.environ.pop(option, None)
    config = json.loads((record / "configuration.json").read_bytes())
    for field in ("geometry_directory", "geometry_file"):
        old = config["geometry"][field]
        require(old.startswith(ORIGINAL + "/vendor"), "Unexpected geometry path")
        config["geometry"][field] = str(out / Path(old).relative_to(ORIGINAL))
    transport = config["transport"]["core_transport_models"]["qlknn"]
    require(transport["model_name"] == "qualikiz" and transport["n_max_runs"] == 1, "Expected QuaLiKiz")
    transport["n_processes"] = args.cores
    (out / "configuration.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config


def snapshot(state):
    core = state.core_profiles
    return tuple(np.asarray(z) for z in (core.kinetic.T_i.value, core.kinetic.T_e.value,
                 core.kinetic.n_e.value, core.poloidal_flux.psi.value, core.poloidal_flux.q_face))


def sample_indices(times):
    """Use actual saved integration times. Never interpolate across a failed step."""
    times = np.asarray(times)
    require(np.all(np.isfinite(times)) and np.all(np.diff(times) > 0), "Invalid grid")
    target = np.arange(0., 81., 2.)
    pos = np.searchsorted(times, target)
    require(pos[-1] < len(times) and np.array_equal(times[pos], target),
            "A complete restart export requires every original 2 s sampling time")
    return set(pos.tolist())


def solve(out, config, times, args):
    import advance_series as engine
    from absl import flags
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["replay_reference"])
    engine.root.mkdir()
    rg = engine.rg
    if args.recorded_transport:
        from recorded_transport import RecordedTransport
        grid = REFERENCE / "deliverables" / f"{args.power}MW" / (args.grid + "_all_steps.npz")
        stored = RecordedTransport(grid, times)
        if args.sampled_flux:
            from saved_flux import SavedFlux
            engine.p.w = SavedFlux.samples(grid.parent, times, args.sampled_flux)
            engine.p.w.attach(rg.qtm.QualikizTransportModel)
        elif args.boundary_file:
            from saved_flux import SavedFlux
            engine.p.w = SavedFlux.boundaries(args.boundary_file, grid, args.boundaries)
            engine.p.w.attach(rg.qtm.QualikizTransportModel)
        elif args.refresh_boundaries:
            engine.p.w = engine.Worker(args.cores)
            rg.qtm.QualikizTransportModel._run_qualikiz = engine.alg.realflux
        else:
            engine.p.w = stored
        stored.attach(args.boundaries)
    elif args.recorded_flux:
        from saved_flux import SavedFlux
        engine.p.w = SavedFlux(REFERENCE / "deliverables" / f"{args.power}MW", args.grid, times)
        engine.p.w.attach(rg.qtm.QualikizTransportModel)
    else:
        engine.p.w = engine.Worker(args.cores)
        rg.qtm.QualikizTransportModel._run_qualikiz = engine.alg.realflux
    try:
        rg.jax.config.update("jax_disable_jit", False)
        init, post, step = rg.prepare_simulation(rg.torax.ToraxConfig.from_dict(config))
        engine.step = step
        engine.fn = rg.jax.jit(lambda x, y, h: step(x, y, max_dt=h))
        current = (init, post, None, None)
        states = [snapshot(init)]
        selected = sample_indices(times) if args.export_frames else set()
        frames = [rg.jax.device_get((init, post))] if selected else []
        largest = 0.0
        for i, target in enumerate(times[1:], start=1):
            if args.recorded_flux:
                engine.p.w.maxindex = i
            current = engine.one(current, float(target), args.grid, "accepted_grid")
            states.append(snapshot(current[0]))
            if i in selected:
                frames.append(rg.jax.device_get(current[:2]))
            largest = max(largest, *current[3]["res"])
            if i == 1 or i % 20 == 0 or i == len(times) - 1:
                inputs = engine.p.w.count + (stored.count if args.boundaries else 0)
                print(f"Step {i}/{len(times)-1}, t={target:.9g}, transport inputs={inputs}, "
                      f"max residual={largest:.4g}", flush=True)
        count = engine.p.w.count
        if args.boundaries:
            require(count == len(args.boundaries), f"Expected {len(args.boundaries)} boundary calls, got {count}")
            count += stored.count
        if args.recorded_flux:
            engine.p.w.save_scans(out / "scans_2s.npz")
        require(count == len(times) and largest <= 1e-8, f"Expected {len(times)} transport inputs, got {count}, residual={largest}")
    finally:
        engine.p.w.close()
    result = {key: np.stack(items) for key, items in zip(FIELDS, zip(*states))}
    np.savez_compressed(out / "states.npz", t_s=times, **result)
    return result, count, largest, frames, current[2]


def replay(args):
    require(not sys.flags.optimize, "Run without -O to retain the solver assertions")
    require(not args.export_frames or (args.grid == "fine" and args.full),
            "Use --export-frames with --grid fine --full")
    live = not (args.recorded_transport or args.recorded_flux)
    require(not args.boundary_file or args.recorded_transport,
            "Use --boundary-file with --recorded-transport")
    require(not args.refresh_boundaries or args.recorded_transport,
            "Use --refresh-boundaries with --recorded-transport")
    if args.sampled_flux:
        require(args.recorded_transport and args.grid == "fine" and args.full and not args.export_frames
                and args.power in (17, 21, 23), "Use the sampled sensitivity mode on one full fine test grid")
    if live or args.refresh_boundaries:
        require_mpi(args.cores)
    else:
        require(sys.platform == "linux", "Use Linux")
        require(not args.use_archived, "Select one flux mode")
    verify_manifest()
    out = args.output.resolve()
    require(not out.exists() and not out.is_relative_to(ROOT / "coursework"), "Choose a new output folder")
    record = REFERENCE / "deliverables" / f"{args.power}MW"
    grid = record / (args.grid + "_all_steps.npz")
    with np.load(grid, allow_pickle=False) as archive:
        times = archive["t_s"]
    require(times[0] == 0 and times[-1] == 80 and np.all(np.diff(times) > 0), "Wrong time grid")
    total = len(times) - 1
    if not args.full:
        require(1 <= args.steps <= total, f"Choose 1 through {total} steps")
        times = times[:args.steps + 1]
    args.boundaries = []
    if args.sampled_flux:
        args.boundaries = [{"time_s": float(times[i])} for i in sorted(sample_indices(times))]
    elif args.refresh_boundaries or args.boundary_file:
        from recorded_transport import paired_boundaries
        args.boundaries = paired_boundaries(record, args.grid, times)
        require(args.boundaries, "No extra spectra to evaluate in this interval")
        print("Extra spectra from interleaved call log:", args.boundaries, flush=True)
    out.mkdir(parents=True)
    sys.dont_write_bytecode = True
    config = prepare_driver(out, args, record)
    with isolated_torax(out, trainable=False):
        got, count, residual, frames, _ = solve(out, config, times, args)
    # Only now use archived profiles as targets for comparison. No state is reset.
    report = {"power_MW": args.power, "grid": args.grid, "integrated_steps": len(times) - 1,
              "end_s": float(times[-1]), "total_steps_for_80s": total,
              "input_grid_sha256": digest(grid), "transport_inputs": count, "max_residual": residual,
              "mode": ("live QuaLiKiz" if live else "recorded flux" if args.recorded_flux else "recorded transport"),
              "live_boundaries": args.boundaries if args.refresh_boundaries else [],
              "replayed_boundaries": args.boundaries if args.boundary_file else [],
              "boundary_file_sha256": digest(args.boundary_file) if args.boundary_file else None,
              "driver_sha256": digest(out / "qlk_reference/src/qlk_repeat") if live or args.refresh_boundaries else None,
              "flux_file_sha256": digest(record / "physical_fluxes.npz") if args.recorded_flux else None,
              "max_relative_l2": {}}
    if args.sampled_flux:
        original = str(args.sampled_flux) == "archive"
        report["sample_source"] = "archive" if original else "independent"
        flux_path = record / "physical_fluxes.npz" if original else args.sampled_flux
        report["flux_file_sha256"] = digest(flux_path)
        report["mode"] = "sampled flux sensitivity with other coefficients held fixed"
    with np.load(grid, allow_pickle=False) as archive:
        for key, y in got.items():
            ref = archive[key][:len(times)]
            require(y.shape == ref.shape and np.isfinite(y).all(), f"Invalid {key}")
            delta = np.linalg.norm(y - ref, axis=1) / np.maximum(np.linalg.norm(ref, axis=1), 1e-30)
            report["max_relative_l2"][key] = float(delta.max())
    report["close_at_1e_minus_7"] = max(report["max_relative_l2"].values()) <= 1e-7
    if args.export_frames:
        require(len(frames) == 41, "Incomplete native restart history")
        np.testing.assert_array_equal([float(s.t) for s, _ in frames], np.arange(0, 81, 2))
        # A diagnostic replay has its own provenance. Never certify it as an
        # independently accepted replacement for the original paired grids.
        package = {
            "power_MW": args.power, "complete": True, "verified": False,
            "states": [s for s, _ in frames], "posts": [p for _, p in frames],
            "metadata": {"origin": "diagnostic replay", "mode": report["mode"],
                         "grid_sha256": digest(grid), "matches_five_fields": report["close_at_1e_minus_7"],
                         "dt_nominal": 2.0, "boundary_file_sha256": report["boundary_file_sha256"]}}
        path = out / "replayed_states_2s.pkl"
        with path.open("xb") as stream:
            pickle.dump(package, stream, protocol=5)
        report["replay_frame_count"] = len(frames)
        report["replay_states_sha256"] = digest(path)
    (out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    require(not args.strict or report["close_at_1e_minus_7"], "Numerical drift. Inspect comparison.json.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New working directory, unique for each grid and power")
    parser.add_argument("--power", type=int, choices=range(17, 24), default=20)
    parser.add_argument("--grid", choices=("coarse", "fine"), default="coarse")
    parser.add_argument("--cores", type=int, default=2)
    parser.add_argument("--build", type=Path, default=Path("reproduced/build"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--recorded-transport", action="store_true",
                      help="Use saved coefficients. Only --refresh-boundaries needs MPI.")
    mode.add_argument("--recorded-flux", action="store_true", help="Use saved flux inputs. No MPI execution.")
    mode.add_argument("--use-archived", action="store_true", help="Only on compatible cloud CPUs with the original ABI")
    boundary = parser.add_mutually_exclusive_group()
    boundary.add_argument("--refresh-boundaries", action="store_true",
                          help="Rerun all logged extra endpoint evaluations on an interleaved grid")
    boundary.add_argument("--boundary-file", type=Path, help="Additional spectra from tools/boundary_flux.py")
    boundary.add_argument("--sampled-flux", type=Path, metavar="archive|NPZ",
                          help="Diagnostic only. Re-evaluate transport from the 41 sampled fluxes.")
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--steps", type=int, default=2, help="Number of internal steps, starting at 0 s")
    length.add_argument("--full", action="store_true", help="Very expensive: all accepted internal steps through 80 s")
    parser.add_argument("--export-frames", action="store_true",
                        help="Write 41 native state/post pairs for restart and window checks. Fine grid only.")
    parser.add_argument("--strict", action="store_true", help="Require max relative profile L2 error <= 1e-7")
    replay(parser.parse_args())
