"""Condition TORAX on the archived turbulent coefficients at the accepted times.

Only the four face-coefficient arrays and their time coordinates are read.
No state, derivative, profile, or history is supplied by this adapter.
"""
import json
from pathlib import Path

import numpy as np

from verify import require

FIELDS = ("chi_i_m2s", "chi_e_m2s", "D_e_m2s", "V_e_ms")


def paired_boundaries(record, grid, times):
    """Find all extra input evaluations in an interleaved coarse/fine call log.

    An uninterrupted paired interval evaluates [coarse, fine, fine] per primary
    step. In a fresh worker the first pair also evaluates both old states, before
    evaluating each new state. Require this pattern for the *entire* interval.
    Only acquisition indices and times are used. No flux or state values enter.
    """
    require(grid in {"coarse", "fine"}, "Invalid grid")
    runs = json.loads((record / "accepted_timesteps.json").read_bytes())
    with np.load(record / "physical_fluxes.npz", allow_pickle=False) as saved:
        ids, half = saved["base_spectrum_id"], saved["half_spectrum_id"]
        coords = saved["base_t_s"]
        np.testing.assert_array_equal(coords, saved["half_t_s"][::2])
        np.testing.assert_array_equal(times, saved["base_t_s" if grid == "coarse" else "half_t_s"][:len(times)])
    offset = 0
    refresh = []
    for item in runs:
        n = item["base"]
        require(item["passed"] and n > 0 and item["half"] == 2*n and
                item["t0"] == coords[offset] and item["t"] == coords[offset+n], "Invalid interval")
        start = int(item["trial"].split("_")[-1])
        primary = ids[offset+1:offset+n+1] - start
        refined = half[2*offset+1:2*(offset+n)+1] - start
        extra = int(refined[-1] - 3*n)
        require(extra in {0, 2}, "Non-paired grid schedule. Use plain --recorded-transport.")
        expected = np.arange(1, 3*n+1).reshape(n, 3) + extra
        if extra:
            expected[0, 0] -= 1
        require(np.array_equal(primary, expected[:, 0]) and
                np.array_equal(refined, expected[:, 1:].ravel()),
                "Non-interleaved grid. Use plain --recorded-transport.")
        if extra and item["t0"] < times[-1]:
            refresh.append({"time_s": item["t0"], "preceding_spectrum":
                            int(ids[offset] if grid == "coarse" else half[2*offset]),
                            "additional_spectrum": start + (1 if grid == "coarse" else 3)})
        offset += n
    require(offset == len(coords)-1, "Missing intervals")
    return refresh


class RecordedTransport:
    def __init__(self, path: Path, times):
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["t_s"][:len(times)], times)
            self.values = np.stack([z[key][:len(times)] for key in FIELDS], axis=1)
        self.times = np.asarray(times)
        require(self.values.shape == (len(times), 4, 26) and np.isfinite(self.values).all(),
                "Invalid turbulent transport archive")
        self.used = set()

    def lookup(self, time):
        t = float(time)
        i = int(np.searchsorted(self.times, t))
        candidates = [k for k in (i-1, i) if 0 <= k < len(self.times) and abs(t-self.times[k]) < 1e-10]
        require(len(candidates) == 1, f"Unrecognized coefficient time {t}")
        self.used.add(candidates[0])
        return self.values[candidates[0]]

    @property
    def count(self):
        return len(self.used)

    def attach(self, refresh=()):
        import jax
        from torax._src.transport_model import transport_coeffs as tc
        from torax._src.transport_model.transport_model import TransportModel
        source = self
        original = TransportModel.__call__
        refresh_times = np.array([row["time_s"] for row in refresh], dtype=np.float64)

        def recorded(model, runtime_params, geo, core_profiles, pedestal_model_output,
                     two_point_mask, transport_state):
            spec = jax.ShapeDtypeStruct((4, 26), np.float64)
            def archived():
                return jax.pure_callback(source.lookup, spec, runtime_params.t)

            if refresh:
                import jax.numpy as jnp

                def live(operands):
                    # Pass the state through cond so any cached cell-face
                    # values stay in the branch's local PyTree.
                    turb, _ = original(model, *operands)
                    full = turb.total
                    return jnp.stack((full.chi_face_ion, full.chi_face_el, full.d_face_el, full.v_face_el))

                # Recompute the endpoint and the RHS on this state. The live
                # evaluator caches the exact repeated inputs as in the original.
                active = jnp.any(jnp.abs(runtime_params.t - refresh_times) < 1e-10)
                operands = (runtime_params, geo, core_profiles, pedestal_model_output,
                            two_point_mask, transport_state)
                channels = jax.lax.cond(active, live, lambda _: archived(), operands)
            else:
                channels = archived()
            chi_i, chi_e, d_e, v_e = channels
            total = tc.TransportCoeffs(chi_face_ion=chi_i, chi_face_el=chi_e, d_face_el=d_e, v_face_el=v_e)
            # Only turbulent.total is used by the solver. Per-component contributions
            # were not stored separately, so do not claim to have reconstructed them.
            return tc.TurbulentTransport(core=total, pedestal=tc.TransportCoeffs.zeros(geo)), transport_state

        TransportModel.__call__ = recorded

    def close(self):
        pass
