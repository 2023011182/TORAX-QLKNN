"""Check the TORAX conversion from recorded spectra to face coefficients in isolation.

Each evaluation starts at one of the 287 original states. No forecast or
integration is performed. --run requires Linux and the pinned CPU environment.
"""
import argparse
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from recorded_transport import FIELDS
from recheck_fluxes import DELIVERY
from replay_reference import prepare_driver
from run_stage import isolated_torax
from saved_flux import SavedFlux
from verify import ROOT, digest, require, verify_manifest

TIMES = np.arange(0., 81., 2.)
POWERS = range(17, 24)
DEFAULT = ROOT / "provenance/reference/conversion.npz"


def indices(times):
    idx = np.searchsorted(times, TIMES)
    np.testing.assert_array_equal(times[idx], TIMES)
    return idx


def convert(engine, config, power):
    from torax._src.config import build_runtime_params
    import jax
    import jax.numpy as jnp

    folder = DELIVERY / f"{power}MW"
    with np.load(folder / "fine_all_steps.npz", allow_pickle=False) as z:
        worker = SavedFlux.samples(folder, z["t_s"], "archive")
    worker.attach(engine.rg.qtm.QualikizTransportModel)
    cfg = engine.rg.torax.ToraxConfig.from_dict(config)
    provider = build_runtime_params.RuntimeParamsProvider.from_config(cfg)
    model = cfg.transport.build_transport_model()

    @jax.jit
    def coefficients(t, geo, core, pedestal, old_transport_state):
        params = provider(t)
        structure = cfg.pedestal.structure_model.build_runtime_params(t)
        boundary = pedestal.to_internal_boundary_conditions(
            geo=geo, core_profiles=core, pedestal_profile_form=structure.pedestal_profile_form)
        mask = jnp.logical_and(pedestal.is_active, boundary.get_two_point_face_mask(geo))
        tr, _ = model(params, geo, core, pedestal, mask, old_transport_state)
        total = tr.total
        return jnp.stack((total.chi_face_ion, total.chi_face_el, total.d_face_el, total.v_face_el))

    with (folder / "torax_states_2s.pkl").open("rb") as stream:
        pack = pickle.load(stream)
    require(pack["verified"] and pack["complete"] and pack["power_MW"] == power
            and pack["metadata"]["config_sha256"] == digest(folder / "configuration.json"),
            "Unexpected restart file")
    values = []
    for i, st in enumerate(pack["states"]):
        require(st.t == TIMES[i], "Wrong restart time")
        result = coefficients(st.t, st.geometry, st.core_profiles, st.pedestal_output,
                              st.model_state.transport)
        values.append(np.asarray(result))
        require(worker.count == i + 1, "Expected exactly one spectrum per input state")
    require(worker.count == 41, "Missing flux conversions")
    return np.stack(values)


def run(out):
    from absl import flags
    require(sys.platform == "linux" and not sys.flags.optimize, "Use Linux without -O")
    require(not out.exists() and not out.resolve().is_relative_to(ROOT / "coursework"), "Use a new file")
    verify_manifest()
    out.parent.mkdir(parents=True, exist_ok=True)
    options = SimpleNamespace(recorded_flux=True, recorded_transport=False, use_archived=False,
                              cores=2, power=17)
    with TemporaryDirectory(dir=out.parent) as tmp, isolated_torax(out.parent, trainable=False):
        conf = prepare_driver(Path(tmp), options, DELIVERY / "17MW")
        import advance_series as engine
        if not flags.FLAGS.is_parsed():
            flags.FLAGS(["check_conversion"])
        engine.rg.jax.config.update("jax_disable_jit", False)
        engine.rg.jax.config.update("jax_enable_x64", True)
        source = json.loads((DELIVERY / "17MW/configuration.json").read_bytes())
        all_cases = []
        for p in POWERS:
            settings = json.loads((DELIVERY / f"{p}MW/configuration.json").read_bytes())
            require(settings["sources"]["generic_heat"]["P_total"] == p * 1e6, "Power mismatch")
            conf["sources"] = settings["sources"]
            settings["sources"] = source["sources"]
            require(settings == source, "Non-source configuration changed")
            values = convert(engine, conf, p)
            print(f"{p} MW, {len(values)} conversions complete", flush=True)
            all_cases.append(values)
    with out.open("xb") as stream:
        np.savez_compressed(stream, power_MW=list(POWERS), t_s=TIMES, fields=FIELDS, values=all_cases)


def check(path=DEFAULT):
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["power_MW"], list(POWERS))
        np.testing.assert_array_equal(z["fields"], FIELDS)
        np.testing.assert_array_equal(z["t_s"], TIMES)
        got = z["values"]
    require(got.shape == (7, 41, 4, 26) and np.isfinite(got).all(), "Unexpected conversion arrays")
    expected = []
    for p in POWERS:
        with np.load(DELIVERY / f"{p}MW/fine_all_steps.npz", allow_pickle=False) as z:
            keep = indices(z["t_s"])
            expected.append(np.stack([z[name][keep] for name in FIELDS], axis=1))
    target = np.stack(expected)
    passed = np.isclose(got, target, rtol=1e-7, atol=1e-9)
    absolute = np.abs(got-target)
    result = {"values": got.size, "passed_values": int(passed.sum()), "frames": 287,
              "passed_frames": int(passed.all(axis=(2, 3)).sum()), "fields": {}}
    for j, name in enumerate(FIELDS):
        v = absolute[:, :, j, :]
        a, b, face = np.unravel_index(np.argmax(v), v.shape)
        detail = {"max_abs": float(v.max()), "power_MW": int(POWERS[a]), "time_s": int(TIMES[b]),
                  "face": int(face), "outside_tolerance": int((~passed[:, :, j, :]).sum())}
        result["fields"][name] = detail
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, nargs="?", help="Comparison array, or new .npz file with --run")
    p.add_argument("--run", action="store_true")
    p.add_argument("--strict", action="store_true", help="Fail on any element outside tolerance")
    args = p.parse_args()
    if args.run:
        require(args.path is not None and args.path.suffix == ".npz", "Specify a new .npz destination")
        run(args.path.resolve())
    report = check(args.path or DEFAULT)
    print(json.dumps(report, indent=2, allow_nan=False))
    require(not args.strict or report["passed_frames"] == 287, "Coefficient mismatch")
