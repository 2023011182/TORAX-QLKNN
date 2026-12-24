"""Release checks. Run python -m unittest discover -s tests -v from the checkout."""
import csv
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import audit_experiment as audit
import build_qualikiz
import cpu_qlknn
import prepare_training as train
import rebuild_tables
import render_feedback
import replay_reference
from saved_flux import SavedFlux
from recorded_transport import RecordedTransport
import check_supplement
import check_development
import check_figures
import check_receipts
import boundary_flux
import history17
import check_flux_response
import compare_run
import setup_environment
import verify


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = ROOT / "coursework"
        cls.ex = cls.src / train.EXP
        cls.records = verify.verify_manifest()
        cls.grid = audit.audit_grid(cls.src)

    def test_source_inventory(self):
        self.assertEqual(len(self.records), 1187)
        verify.check_weights()
        verify.check_sources(audit.data(ROOT / "provenance/study.json"), self.src)
        train.confirm_selection(self.src)
        libs = build_qualikiz.support_sources()
        self.assertEqual(sum(map(len, libs.values())), 16)
        self.assertEqual(len(build_qualikiz.MODULES), 24)
        packages, pins = setup_environment.dependencies("cpu")
        self.assertIn("torax==2.0.0\n", pins)
        self.assertIn("jax", packages)
        self.assertNotIn(" @ ", pins)
        self.assertNotIn("nvidia-", pins)
        self.assertNotIn("jax-cuda", pins)
        self.assertIn("jax[cuda12]", setup_environment.dependencies("cuda12")[0])

    def test_figures_and_earlier_study(self):
        plots = ROOT / "figures"
        en = {p.name for p in (plots / "en").glob("*.tex")}
        self.assertEqual(en, {p.name for p in (plots / "zh").glob("*.tex")})
        self.assertEqual(len(en - {"plot_styles.tex"}), 14)
        index = (plots / "gallery.tex").read_text(encoding="utf-8")
        for name in en - {"plot_styles.tex"}:
            self.assertIn(r"\showplot{" + Path(name).stem + "}", index)
        old = ROOT / "legacy/reduced_transport"
        records = audit.data(old / "manifest.json")["files"]
        self.assertEqual(len(records), 112)
        for name, row in records.items():
            path = verify.child(old, name)
            self.assertEqual(path.stat().st_size, row["bytes"], name)
            self.assertEqual(verify.digest(path), row["sha256"], name)

    def test_only_training_and_validation_inputs(self):
        names = train.training_files(self.records)
        refs = {name for name in names if name.startswith(train.EXP + "references/")}
        self.assertEqual(len(refs), 4)
        for mw in (18, 19, 20, 22):
            tag = "val" if mw == 19 else "train"
            name = train.EXP + f"references/ref_{tag}_{mw}.pkl"
            self.assertIn(name, refs)
            self.assertEqual(self.records[name], self.records[train.REF + f"{mw}MW/torax_states_2s.pkl"])
        for name in names:
            self.assertFalse(name.startswith((train.REF, "data/", train.EXP + "runs/",
                                              train.EXP + "results/", train.EXP + "metrics/")))
            self.assertNotIn("point_test.npz", name)
        reports = audit.data(self.ex / "checks/training_windows.json")
        self.assertEqual((reports["training"], reports["validation"]), (117, 39))
        self.assertEqual({z["power"] for z in reports["windows"] if z["group"] == "train"}, {18, 20, 22})
        self.assertEqual({z["power"] for z in reports["windows"] if z["group"] == "val"}, {19})

    def test_restarts_must_be_real_anchors(self):
        for power in range(17, 24):
            grid = self.src / train.REF / f"{power}MW/fine_all_steps.npz"
            with np.load(grid, allow_pickle=False) as saved:
                times = saved["t_s"]
            pos = sorted(replay_reference.sample_indices(times))
            np.testing.assert_array_equal(times[pos], np.arange(0, 81, 2))
            with self.assertRaises(ValueError):
                replay_reference.sample_indices(np.delete(times, pos[20]))
        with self.assertRaises(ValueError):
            replay_reference.sample_indices(np.arange(0., 80., 2.))

    def test_missing_selection_denies_test_release(self):
        with TemporaryDirectory() as folder, patch.object(train, "verify_manifest", return_value=self.records):
            base = Path(folder).resolve() / "fit"
            train.prepare(base)
            with self.assertRaises((ValueError, FileNotFoundError)):
                train.prepare(base, evaluation=True)
            self.assertFalse((base / "data/point_test.npz").exists())
            self.assertFalse((base / "qlk_reference").exists())
            with self.assertRaises(ValueError):
                train.prepare(base)

    def test_changed_schedule_is_rejected(self):
        with TemporaryDirectory() as folder:
            base = Path(folder) / train.EXP
            for name in ("configs/comparison_protocol.json", "checks/locked_models.json"):
                (base / name).parent.mkdir(parents=True, exist_ok=True)
                (base / name).write_bytes((self.ex / name).read_bytes())
            (base / "checks/paired_schedule.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Schedule changed"):
                train.confirm_selection(Path(folder))

    def test_recorded_flux_alignment(self):
        n = 0
        for mw in range(17, 24):
            root = self.src / train.REF / f"{mw}MW"
            for grid in ("coarse", "fine"):
                with np.load(root / (grid + "_all_steps.npz"), allow_pickle=False) as z:
                    times = z["t_s"]
                flux = SavedFlux(root, grid, times)
                n += len(flux.flux) - 1
                with self.assertRaises(AssertionError):
                    SavedFlux(root, grid, times[:4][::-1])
        self.assertEqual(n, 70881)

    def test_no_state_in_recorded_transport_input(self):
        source = self.src / train.REF / "20MW/fine_all_steps.npz"
        with np.load(source, allow_pickle=False) as z:
            t = z["t_s"][:6]
            arrays = {k: z[k][:6] for k in ("chi_i_m2s", "chi_e_m2s", "D_e_m2s", "V_e_ms")}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "transport.npz"
            np.savez(path, t_s=t, **arrays)
            coeff = RecordedTransport(path, t)
            for i in (0, 1, 1, 4):
                np.testing.assert_array_equal(coeff.lookup(t[i]), np.stack([x[i] for x in arrays.values()]))
            self.assertEqual(coeff.count, 3)
            with self.assertRaisesRegex(ValueError, "Unrecognized coefficient time"):
                coeff.lookup((t[1]+t[2])/2)
            with self.assertRaises(AssertionError):
                RecordedTransport(path, t[::-1])

    def test_selection_rejects_changed_validation_case(self):
        record = audit.data(self.ex / "checks/locked_models.json")
        result = audit.data(self.ex / "runs/random/result.json")
        read = train.read

        def wrong_input(path):
            data = read(path)
            if path.name == "val_single_000.json":
                data["power"] = 17
            return data

        with patch.object(train, "read", side_effect=wrong_input):
            with self.assertRaisesRegex(ValueError, "Unexpected selection input"):
                train.verify_choice(self.ex, "random", result, record["paths"])

    def test_supplement(self):
        self.assertEqual(check_supplement.spatial_masks(), 1722)
        self.assertEqual(check_supplement.refinements()["17MW_matched_times"], 160)
        self.assertEqual(check_supplement.flux_comparisons()["identical"], 282)
        summary = check_supplement.history()
        self.assertEqual(summary["models"], 8)
        self.assertEqual(summary["revised_17MW_frames_recomputed"], 36)

    def test_supplementary_17_grid(self):
        blocks = history17.schedule()
        self.assertEqual((len(blocks), sum(len(t) for _, t in blocks)), (41, 1628))
        with np.load(history17.GRID, allow_pickle=False) as z:
            start = np.searchsorted(z["t_s"], 66)
            fields = np.stack([z[k][start] for k in replay_reference.FIELDS[:3]], axis=-1)
        check = history17.compare_profiles(np.array([66.]), fields[None])
        self.assertEqual(check["matched_region_time_rows"], 2)
        self.assertEqual(max(check["max_abs_difference_percentage_points"].values()), 0.)

    def test_sampling_uses_real_spectrum_ids(self):
        grid = self.src / train.REF / "17MW"
        with np.load(grid / "fine_all_steps.npz", allow_pickle=False) as rec:
            t = rec["t_s"]
        item = SavedFlux.samples(grid, t, "archive")
        self.assertEqual(item.flux.shape, (41, 3, 17))
        with np.load(grid / "physical_fluxes.npz", allow_pickle=False) as z:
            ids = z["half_spectrum_id"][np.searchsorted(t, item.times)]
        with TemporaryDirectory() as temp:
            dest = Path(temp) / "check.npz"
            for shift in (0, 1):
                np.savez(dest, t_s=item.times, spectrum_id=ids+shift,
                         flux_GB=item.flux, rho=np.tile(item.rho, (41, 1)))
                if shift:
                    with self.assertRaises(AssertionError):
                        SavedFlux.samples(grid, t, dest)
                else:
                    np.testing.assert_array_equal(SavedFlux.samples(grid, t, dest).flux, item.flux)
        actual = check_flux_response.scores(17, {"same": self.grid[0][17]}, self.grid)
        self.assertAlmostEqual(actual["same"]["point_gain_percent"], 1.079914336374)

    def test_boundary_inputs(self):
        extra = boundary_flux.compare_check()
        self.assertEqual(extra["times_s"], [26.75, 27.5, 28.0, 78.0])
        self.assertAlmostEqual(extra["max_abs_delta_GB_per_time_and_channel"][0][0], 8.9821)
        self.assertEqual(extra["max_abs_delta_GB_per_time_and_channel"][-1], [0.0, 0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "scan order"):
            boundary_flux.read_check(boundary_flux.CHECK, self.src / "unused", [])

    def test_earlier_fit_and_preliminary_status(self):
        edition = check_development.check()
        self.assertEqual(edition["checked_files"], 63)
        self.assertEqual(edition["selection"]["step"], 975)
        self.assertEqual(edition["preliminary_reference_status"], "incomplete_quality_not_accepted")

    def test_comparison_coverage(self):
        self.assertEqual(compare_run.point_outputs(self.ex, self.ex)["n_values"], 256000)
        self.assertEqual(compare_run.validation(self.ex, self.ex)["candidates_per_limit"], 42)
        first = compare_run.primary(self.ex)
        report, rows = compare_run.all_profiles(self.ex, self.ex, first, first)
        self.assertEqual(len(rows), 72)
        self.assertFalse(report["differences"])
        self.assertEqual(sum(line[3] < 80 for line in rows), 4)

    def test_cpu_reports(self):
        checks = check_receipts.check(self.grid)
        fresh, frozen = (checks[k]["fixed"] for k in ("retrain", "frozen"))
        self.assertEqual(frozen["matching_cases"], 24)
        self.assertEqual(fresh["matching_cases"], 15)
        self.assertAlmostEqual(frozen["point_relative_gain_percent"], 1.263849, places=6)
        self.assertAlmostEqual(fresh["point_relative_gain_percent"], 1.263849, places=6)

    def test_plot_sources_and_labels(self):
        report = check_figures.check(self.grid)
        self.assertEqual(report["common_scans"], {"ITG": 79, "TEM": 18, "ETG": 76})
        self.assertEqual(len(report["vector_source_hashes_verified"]), 9)
        self.assertEqual(report["languages"], ["en", "zh"])

    def test_all_point_predictions(self):
        rows, worst = cpu_qlknn.run(self.src)
        self.assertEqual(len(rows), 64)
        self.assertLess(worst, 1e-8)

    def test_recompute_tables_and_detect_changed_cell(self):
        values, scores = rebuild_tables.compute(self.src, self.grid)
        tables = rebuild_tables.render(values)
        self.assertEqual(len(tables), 6)
        self.assertEqual(sum(len(list(csv.reader(io.StringIO(v))))-1 for v in tables.values()), 55)
        self.assertEqual(len(scores), 960)
        chart = render_feedback.render(scores)
        self.assertEqual(chart, (ROOT / "results/paper/feedback.svg").read_text(encoding="utf-8"))
        self.assertEqual(ElementTree.fromstring(chart).tag, "{http://www.w3.org/2000/svg}svg")
        values["test_128_mean"][0][-1] = "9.999999"
        with self.assertRaisesRegex(ValueError, "row 2 differs"):
            rebuild_tables.render(values)

    def test_profile_statistics_exclude_initial_frame_and_edge(self):
        ref = np.zeros((3, 3, 3))
        prediction = ref.copy()
        prediction[0] = 100.
        prediction[:, 2] = 100.
        prediction[1:, 1] = (2., 4., 2e19)
        volumes = np.tile([3., 1., 100.], (3, 1))
        keep = np.array([True, True, False])
        scales = np.array([1., 2., 1e19])
        rmse, trace = rebuild_tables.profile_stats(prediction, ref, volumes, keep, scales)
        np.testing.assert_allclose(rmse, [1., 2., 1.])
        np.testing.assert_allclose(trace, [1., 1.])


if __name__ == "__main__":
    unittest.main()
