"""Checkpoint live TORAX + QuaLiKiz integration along one accepted time grid.

Each new spectrum uses a fresh MPI process group and working directory.
The restart, SBDF memory and previous spectrum must come from the same run.
Use --resume only with your own trusted data. Checkpoints contain Pickles.
"""
import argparse
import json
from pathlib import Path
import pickle
import sys
from tempfile import mkdtemp

import numpy as np

from check_qualikiz import REFERENCE, engines, require_mpi
from replay_reference import FIELDS, prepare_driver, snapshot
from run_stage import isolated_torax
from verify import ROOT, digest, require, verify_manifest


def read(p):
    return json.loads(p.read_bytes())


def write(p, obj):
    with p.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def signature(args, case, grid):
    import importlib.metadata as meta
    _, exe = engines(args.build)
    return {
        "power_MW": args.power, "grid": args.grid, "mpi_ranks": args.cores,
        "config_sha256": digest(case / "configuration.json"), "grid_sha256": digest(grid),
        "archive_sha256": digest(ROOT / "provenance/coursework.sha256"),
        "driver_sha256": digest(exe), "python": sys.version.split()[0],
        "packages": {p: meta.version(p) for p in ("torax", "numpy", "jax", "jaxlib", "scipy")},
        "scripts": {n: digest(Path(__file__).with_name(n)) for n in
                    ("live_segments.py", "replay_reference.py", "run_stage.py")},
    }


def chain(out, expected, times):
    """Check the entire chain before opening any binary state."""
    root = out / "run.json"
    require(read(root) == expected, "Use the original power, grid, driver, MPI rank count and software")
    previous, current, blocks = digest(root), 0, []
    for folder in sorted(out.glob("block_*")):
        require(folder.is_dir() and not folder.is_symlink(), "Unexpected checkpoint location")
        stamp = folder / "complete.json"
        rec = read(stamp)
        stop = rec["end_step"]
        require(rec["parent"] == previous and rec["start_step"] == current and current < stop < len(times)
                and folder.name == f"block_{stop:06}" and rec["time_s"] == times[stop]
                and 0 <= rec["maximum_residual"] <= 1e-8, "Broken integration chain")
        for file in ("state.pkl", "fields.npz"):
            require(not (folder / file).is_symlink() and digest(folder / file) == rec["hashes"][file],
                    f"Checkpoint mismatch at step {stop}: {file}")
        blocks.append(folder)
        current, previous = stop, digest(stamp)
    return current, blocks, previous


def save(out, start, stop, times, states, current, prior_spectrum, residual, parent):
    temp = Path(mkdtemp(prefix=".partial_", dir=out))
    first = start + int(start != 0)
    require(len(states) == stop-first+1 and float(current[0].t) == times[stop], "Wrong checkpoint index")
    with (temp / "state.pkl").open("xb") as f:
        pickle.dump((current, prior_spectrum), f, protocol=5)
    fields = {k: np.stack(v) for k, v in zip(FIELDS, zip(*states))}
    np.savez_compressed(temp / "fields.npz", t_s=times[first:stop+1], **fields)
    write(temp / "complete.json", {
        "start_step": start, "end_step": stop, "time_s": float(times[stop]), "parent": parent,
        "maximum_residual": float(residual),
        "hashes": {f: digest(temp / f) for f in ("state.pkl", "fields.npz")}})
    folder = out / f"block_{stop:06}"
    require(not folder.exists(), "A checkpoint already exists. Run one process per directory.")
    temp.rename(folder)
    return digest(folder / "complete.json")


class IndependentSpectra:
    """Use the same lifetime for MPI on both sides of an interruption.

    Each distinct plasma state gets its own Fortran process and scratch
    directory. A persistent worker can give a different spectrum for an
    identical input after a different sequence of previous evaluations.
    """

    def __init__(self, factory, cores):
        self.factory, self.cores = factory, cores
        self.count = 0

    def evaluate(self, plan, maxruns=1):
        import atexit
        require(maxruns == 1, "This mode requires a full contour search")
        worker = self.factory(self.cores)
        try:
            result = worker.evaluate(plan, maxruns)
            self.output, self.mode = worker.output, worker.mode
            require(self.mode == 1 and worker.count == 1, "Unexpected solver mode")
            self.elapsed = worker.elapsed
            self.count += 1
            return result
        finally:
            atexit.unregister(worker.close)
            worker.close()


def advance(args, case, out, times, start, stop, blocks, parent):
    from absl import flags
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["live_segments"])
    attempt = Path(mkdtemp(prefix="calls_", dir=out))
    args.recorded_flux = args.recorded_transport = args.use_archived = False
    with isolated_torax(attempt, trainable=False):
        cfg = prepare_driver(attempt, args, case)
        import advance_series as engine
        engine.root.mkdir()
        rg = engine.rg
        rg.jax.config.update("jax_disable_jit", False)
        rg.jax.config.update("jax_enable_x64", True)
        rg.qtm.QualikizTransportModel._run_qualikiz = engine.alg.realflux
        worker = engine.p.w = IndependentSpectra(engine.Worker, args.cores)
        init, post, step = rg.prepare_simulation(rg.torax.ToraxConfig.from_dict(cfg))
        engine.step = step
        engine.fn = rg.jax.jit(lambda x, y, h: step(x, y, max_dt=h))
        current, states = (init, post, None, None), [snapshot(init)]
        if blocks:
            with (blocks[-1] / "state.pkl").open("rb") as f:
                current, preceding = pickle.load(f)
            # Keep the original solver's equality check for an output state
            # encountered again as the next step's input.
            engine.alg.cache.clear()
            engine.alg.cache[0] = preceding
            states = []
            require(float(current[0].t) == times[start] and
                    float(current[2][3]) == times[start]-times[start-1], "Wrong SBDF restart")
            with np.load(blocks[-1] / "fields.npz", allow_pickle=False) as saved:
                for k, value in zip(FIELDS, snapshot(current[0])):
                    np.testing.assert_array_equal(saved[k][-1], value)
        residual = 0.
        for i in range(start+1, stop+1):
            before = worker.count
            current = engine.one(current, float(times[i]), args.grid, "live_segments")
            require(float(current[0].t) == times[i] and worker.mode == 1 and
                    worker.count-before >= 1 and worker.count in engine.alg.cache,
                    "No fresh full-contour solve at this step")
            states.append(snapshot(current[0]))
            residual = max(residual, *current[3]["res"])
            if i-start == args.block_size or i == stop:
                parent = save(out, start, i, times, states, rg.jax.device_get(current),
                              engine.alg.cache[worker.count], residual, parent)
                print(f"Saved step {i}/{len(times)-1} at {times[i]:.10g} s", flush=True)
                states, start, residual = [], i, 0.


def compare(out, grid, times, expected):
    stop, blocks, last = chain(out, expected, times)
    require(blocks, "No completed blocks")
    dest = out / f"through_{stop:06}"
    if dest.exists():
        report = read(dest / "comparison.json")
        require(report["last_block"] == last and report["result_sha256"] == digest(dest / "states.npz"),
                "Changed existing result")
        return report
    fields = {k: [] for k in ("t_s", *FIELDS)}
    for block in blocks:
        with np.load(block / "fields.npz", allow_pickle=False) as records:
            for k in fields:
                fields[k].append(records[k])
    results = {k: np.concatenate(vals) for k, vals in fields.items()}
    np.testing.assert_array_equal(results["t_s"], times[:stop+1])
    # Access target profiles only for comparison, after the integration.
    errors = {}
    with np.load(grid, allow_pickle=False) as z:
        for k in FIELDS:
            x, y = results[k], z[k][:stop+1]
            require(x.shape == y.shape and np.isfinite(x).all(), f"Invalid output: {k}")
            errors[k] = float(np.max(np.linalg.norm(x-y, axis=1) / np.maximum(np.linalg.norm(y, axis=1), 1e-30)))
    temp = Path(mkdtemp(prefix=".summary_", dir=out))
    np.savez_compressed(temp / "states.npz", **results)
    report = {"power_MW": expected["power_MW"], "grid": expected["grid"], "last_block": last,
              "driver_sha256": expected["driver_sha256"], "integrated_steps": stop, "end_s": float(times[stop]),
              "mode": "live QuaLiKiz, independent MPI workers", "blocks": len(blocks), "result_sha256": digest(temp / "states.npz"),
              "max_residual": max(read(f / "complete.json")["maximum_residual"] for f in blocks),
              "max_relative_l2": errors, "close_at_1e_minus_7": max(errors.values()) <= 1e-7}
    write(temp / "comparison.json", report)
    temp.rename(dest)
    return report


def run(args):
    require_mpi(args.cores)
    require(not sys.flags.optimize and args.block_size > 0, "Use a positive block size and Python without -O")
    verify_manifest()
    sys.dont_write_bytecode = True
    out = args.output.resolve()
    require(not out.is_relative_to(ROOT) and not ROOT.is_relative_to(out), "Work outside the checkout")
    case = REFERENCE / "deliverables" / f"{args.power}MW"
    grid = case / f"{args.grid}_all_steps.npz"
    expected = signature(args, case, grid)
    with np.load(grid, allow_pickle=False) as z:
        times = z["t_s"]
    stop = len(times)-1 if args.full else args.steps
    require(times[0] == 0 and times[-1] == 80 and np.all(np.diff(times) > 0)
            and 0 < stop < len(times), "Invalid grid or step count")
    if not args.resume:
        out.mkdir(parents=True)
        write(out / "run.json", expected)
    # The OS releases this lock when a worker exits, including after interruption.
    import fcntl
    with (out / "run.json").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start, blocks, parent = chain(out, expected, times)
        require(stop >= start, f"Already completed through step {start}")
        if start < stop:
            advance(args, case, out, times, start, stop, blocks, parent)
        report = compare(out, grid, times, expected)
    print(json.dumps(report, indent=2))
    require(not args.strict or report["close_at_1e_minus_7"], "Numerical drift. See comparison.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new external directory or the trusted run to resume")
    parser.add_argument("--power", type=int, choices=range(17, 24), default=20)
    parser.add_argument("--grid", choices=("coarse", "fine"), default="coarse")
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--cores", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=25)
    parser.add_argument("--resume", action="store_true", help="Continue this exact trusted local run")
    parser.add_argument("--strict", action="store_true", help="Fail on any maximum profile drift above 1e-7")
    length = parser.add_mutually_exclusive_group(required=True)
    length.add_argument("--steps", type=int, help="Cumulative internal step count from 0 s")
    length.add_argument("--full", action="store_true", help="Continue to the 80 s end of this grid")
    run(parser.parse_args())
