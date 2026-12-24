"""Replay the exact three QuaLiKiz channels read by TORAX, without a Fortran call."""
import numpy as np

from verify import require


class SavedFlux:
    """Map calls to the successive archived flux vectors, never to stored states."""

    def __init__(self, record, name, times):
        with np.load(record / "physical_fluxes.npz", allow_pickle=False) as data:
            prefix = "base" if name == "coarse" else "half"
            np.testing.assert_array_equal(data[prefix + "_t_s"][:len(times)], times)
            np.testing.assert_array_equal(data["channels"], ["efi_GB_main_ion", "efe_GB", "pfe_GB"])
            self.rho = data["rho_face"]
            self.flux = data[prefix + "_flux_GB"][:len(times)]
        require(self.flux.shape == (len(times), 3, 17) and np.isfinite(self.flux).all(), "Invalid flux inputs")
        self._start(times)

    @classmethod
    def samples(cls, record, times, source):
        """Use a matched pair of inputs at 41 export times for a sensitivity check."""
        frames = np.arange(0., 81., 2.)
        item = cls(record, "fine", times)
        idx = np.searchsorted(times, frames)
        np.testing.assert_array_equal(times[idx], frames)
        item.flux = item.flux[idx]
        if str(source) != "archive":
            with np.load(source, allow_pickle=False) as z, \
                    np.load(record / "physical_fluxes.npz", allow_pickle=False) as base:
                np.testing.assert_array_equal(z["t_s"], frames)
                np.testing.assert_array_equal(z["spectrum_id"], base["half_spectrum_id"][idx])
                np.testing.assert_array_equal(z["rho"], np.tile(item.rho, (41, 1)))
                new = z["flux_GB"]
                require(new.shape == item.flux.shape and np.isfinite(new).all(), "Bad sampled fluxes")
                item.flux = new
        item._start(frames)
        item.maxindex = len(frames)-1
        return item

    @classmethod
    def boundaries(cls, path, grid, nodes):
        from boundary_flux import read_check
        times, rho, flux = read_check(path, grid, nodes)
        worker = cls.__new__(cls)
        worker.rho = rho
        worker.flux = flux
        worker._start(times)
        worker.maxindex = len(times)-1
        return worker

    def _start(self, times):
        self.count = 0
        self.maxindex = 0
        self.last = None
        self.exported = []
        self.times = times
        self.flux_now = None

    def attach(self, klass):
        import jax.numpy as jnp
        store = self

        def load(model, qualikiz_plan, n_processes, verbose=False):
            scan = qualikiz_plan["scan_dict"]
            keep = (scan["rho"] > .25) & (scan["rho"] <= .95)
            require(np.array_equal(store.rho, scan["rho"][keep]), "Flux grid differs")
            # As in compare_verified.py, the last state can appear twice: as
            # the preceding output and as the next step's starting condition.
            inside = np.stack([scan[k][keep] for k in sorted(scan)])
            indices = [sorted(scan).index(k) for k in ("Te", "Ti0", "q")]
            if (store.last is not None and np.array_equal(store.last[indices], inside[indices])
                    and np.allclose(store.last, inside, rtol=1e-13, atol=2e-12)):
                return
            require(store.count <= store.maxindex, f"Unexpected state in flux sequence at {store.count}")
            t = store.times[store.count]
            if t % 2 == 0:
                store.exported.append((float(t), {k: np.asarray(v).copy() for k, v in scan.items()}))
            store.last = inside
            full = np.zeros((3, len(keep)))
            full[:, keep] = store.flux[store.count]
            store.flux_now = full
            store.count += 1

        def extract(model, qualikiz_inputs, transport, geo, core_profiles, two_point_mask):
            # This duplicates only _extract_run_data's unpacking of efi[:,0],
            # efe and pfe. The original TORAX coefficient calculation is used.
            require(store.flux_now is not None, "No flux supplied")
            qi, qe, pfe = map(jnp.asarray, store.flux_now)
            return model._make_transport_coeffs(qi=qi, qe=qe, pfe=pfe, qualikiz_inputs=qualikiz_inputs,
                                               transport=transport, geo=geo, core_profiles=core_profiles,
                                               two_point_mask=two_point_mask)

        klass._run_qualikiz = load
        klass._extract_run_data = extract

    def save_scans(self, path):
        times = [t for t, _ in self.exported]
        np.testing.assert_array_equal(times, self.times[self.times % 2 == 0])
        names = sorted(self.exported[0][1])
        require(all(sorted(row) == names for _, row in self.exported), "Input channel names changed")
        values = {k: np.stack([row[k] for _, row in self.exported]) for k in names}
        require(all(v.shape == (len(times), 26) and np.isfinite(v).all() for v in values.values()),
                "Invalid scan array")
        np.savez_compressed(path, t_s=times, **values)

    def close(self):
        pass
