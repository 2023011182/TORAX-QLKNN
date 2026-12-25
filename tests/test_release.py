"""Release checks. Run python -m unittest discover -s tests -v from the checkout."""
import csv
import io
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from urllib.parse import unquote
from xml.etree import ElementTree
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "examples"))

import iter_rampup
import live_segments

import audit_experiment as audit
import build_qualikiz
import cpu_qlknn
import prepare_training as train
import rebuild_tables
import render_feedback
import report_run
import replay_reference
from saved_flux import SavedFlux
from recorded_transport import RecordedTransport
import check_standalone
import check_conversion
import check_supplement
import check_development
import check_figures
import check_plot_data
import check_receipts
import check_replays
import check_scans
import prediction_bundle
import check_training_repeat
import boundary_flux
import history17
import check_flux_response
import compare_run
import compare_diagnostics
import replay_development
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

    def test_initial_case_on_the_profile_grid(self):
        case = iter_rampup.read_case()
        self.assertEqual(case["time_step_calculator"]["t_final"], 80)
        self.assertEqual(case["sources"]["generic_heat"]["P_total"], 20e6)
        sample = ROOT / "examples/iter_rampup_cpu.npz"
        with np.load(sample, allow_pickle=False) as handle:
            data = dict(handle)
        np.testing.assert_array_equal(data["time"], np.arange(0., 81., 2.))
        self.assertEqual(data["chi_turb_i"].shape, (41, 26))
        self.assertEqual(data["n_e"].shape, (41, 27))
        self.assertEqual(iter_rampup.compare_profiles(data), 5494)
        data["T_e"][8, 17] += 0.1
        with self.assertRaises(AssertionError):
            iter_rampup.compare_profiles(data)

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

    def test_standalone_spectrum(self):
        cold = check_standalone.checks()
        self.assertEqual((cold["input_channels"], cold["faces"], cold["active"]), (20, 26, 17))
        self.assertEqual((cold["changed_channel"], cold["rho"]), ("efe_GB", 0.72))
        self.assertAlmostEqual(cold["relative_percent"], 0.002931524474)

    def test_original_history_rejects_unverified_files(self):
        with TemporaryDirectory() as d:
            home = Path(d)
            out = home / "extracted"
            (home / "check_68.json").write_bytes(b"{}")
            (home / "interval_68.pkl").write_bytes(b"unverified")
            with patch.object(history17.pickle, "loads") as decode:
                with self.assertRaisesRegex(ValueError, "hashes differ"):
                    history17.original(home, out)
                decode.assert_not_called()
                self.assertFalse(out.exists())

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
        self.assertEqual(edition["nonlinear"]["iterations"], 233)
        self.assertEqual(edition["nonlinear"]["snapshots"], 34)
        self.assertEqual(edition["nonlinear"]["last_below_threshold"], 10)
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

    def test_auxiliary_diagnostics(self):
        report = compare_diagnostics.compare(self.ex)
        self.assertTrue(report["matched"])
        self.assertEqual(report["groups"]["gradient_windows"]["common"], 351)
        self.assertEqual(report["groups"]["profiles"]["common"], 264)
        self.assertEqual(report["groups"]["horizon_arrays"]["checked"], 64)
        mismatch = compare_diagnostics.compare_rows({"a": [0.1, 0.2]}, {"a": [0.1, 0.8], "b": []})
        self.assertFalse(mismatch["matched"])
        self.assertEqual(mismatch["different"], ["a"])
        self.assertEqual(mismatch["only_in_original"], ["b"])

    def test_preliminary_inputs_are_isolated(self):
        result = replay_development.calibration(replay_development.FIRST)
        self.assertEqual(result["jacobian_shape"], [100, 100])
        self.assertFalse(result["anderson_success"])
        with TemporaryDirectory() as tmp:
            run = Path(tmp).resolve() / "earlier"
            replay_development.prepare(run)
            self.assertTrue((run / "data/point_val.npz").is_file())
            self.assertFalse((run / "data/point_test.npz").exists())
            self.assertFalse((run / "weights/B.pkl").exists())
            cfg = json.loads((run / "configs/baseline.json").read_bytes())
            self.assertEqual(Path(cfg["geometry"]["geometry_directory"]), run / "vendor")

    def test_paired_snapshot_comparison(self):
        left = check_training_repeat.collect(self.src)
        right = json.loads(json.dumps(left))
        rerun = check_training_repeat.compare(left, right)
        self.assertTrue(rerun["matched"])
        self.assertEqual(rerun["equal_parameters"], 42)
        right["candidates"]["random_multi/20"]["parameters"] = "0" * 64
        right["candidates"]["point_single/40"]["score"] += 1e-10
        changed = check_training_repeat.compare(left, right)
        self.assertFalse(changed["matched"])
        self.assertEqual(changed["differences"]["parameters"], ["random_multi/20"])
        self.assertEqual(changed["differences"]["validation"], ["point_single/40"])
        del right["candidates"]["point_single/0"]
        with self.assertRaisesRegex(ValueError, "42 candidates"):
            check_training_repeat.compare(left, right)

    def test_independent_flux_inputs_and_errors(self):
        result = check_scans.check(self.grid)
        self.assertEqual(result["inputs"]["identical_sha256"], 287)
        self.assertEqual(result["inputs"]["different_MW_s"], [])
        stats = result["spectra"]
        self.assertEqual((stats["scans"], stats["exact"], stats["close"]), (287, 222, 224))
        self.assertEqual(stats["historical_identical_count"], 282)
        self.assertEqual(len(stats["relative_l2_above_1e_minus_4"]), 12)
        self.assertAlmostEqual(stats["max_difference_from_original_exception_maxima"], 1e-6)
        self.assertAlmostEqual(result["fixed_predictions"]["published"]["point_gain_percent"], 1.263849, places=6)
        self.assertAlmostEqual(result["fixed_predictions"]["independent"]["point_gain_percent"], 1.263907, places=6)
        self.assertAlmostEqual(result["gain_change_percentage_points"], 5.787607e-5, places=10)

    def test_spectral_conversion_isolated_from_rollout(self):
        report = check_conversion.check()
        self.assertEqual(report["passed_frames"], 287)
        self.assertEqual(report["passed_values"], 29848)
        self.assertEqual(max(x["max_abs"] for x in report["fields"].values()), 0.)
        with TemporaryDirectory() as td:
            with np.load(check_conversion.DEFAULT, allow_pickle=False) as handle:
                content = dict(handle)
            content["values"][3, 22, 1, 9] += 0.1
            bad = Path(td) / "changed.npz"
            np.savez_compressed(bad, **content)
            result = check_conversion.check(bad)
            self.assertEqual(result["passed_frames"], 286)
            self.assertEqual(result["passed_values"], 29847)
            case = result["fields"]["chi_e_m2s"]
            self.assertEqual((case["power_MW"], case["time_s"], case["face"]), (20, 44, 9))

    def test_isolated_spectrum_lifetimes(self):
        seen = []

        class Stub:
            def __init__(self, cores):
                self.cores = cores
                self.closed = False
                seen.append(self)

            def evaluate(self, plan, maxruns):
                self.output, self.elapsed, self.count, self.mode = b"", 0., 1, maxruns
                if plan is None:
                    raise ArithmeticError()
                return plan

            def close(self):
                self.closed = True

        worker = live_segments.IndependentSpectra(Stub, 2)
        for val in (72, 64):
            self.assertEqual(worker.evaluate(val), val)
        with self.assertRaises(ArithmeticError):
            worker.evaluate(None)
        with self.assertRaisesRegex(ValueError, "full contour"):
            worker.evaluate(54, maxruns=2)
        self.assertEqual((worker.count, len(seen)), (2, 3))
        self.assertTrue(all(w.closed and w.cores == 2 for w in seen))

    def test_live_solver_restart_validation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            times = np.array([0., 0.1, 0.3, 0.4])
            metadata = {"power_MW": 20, "grid": "coarse", "driver_sha256": "test"}
            live_segments.write(root / "run.json", metadata)
            states = [tuple(np.full(size, t) for size in [25, 25, 25, 25, 26]) for t in times]
            target = root / "target.npz"
            np.savez(target, **dict(zip(live_segments.FIELDS, map(np.stack, zip(*states)))))
            start, folders, parent = live_segments.chain(root, metadata, times)
            self.assertEqual((start, folders), (0, []))
            for i, j in [(0, 1), (1, 3)]:
                block = states[i + int(i>0):j+1]
                parent = live_segments.save(root, i, j, times, block, (SimpleNamespace(t=times[j]),),
                                            {}, 1e-12, parent)
            self.assertEqual(live_segments.chain(root, metadata, times)[0], 3)
            report = live_segments.compare(root, target, times, metadata)
            self.assertEqual((report["integrated_steps"], report["blocks"]), (3, 2))
            self.assertEqual(max(report["max_relative_l2"].values()), 0.)
            with self.assertRaisesRegex(ValueError, "original power"):
                live_segments.chain(root, dict(metadata, power_MW=22), times)
            (root / "block_000001/state.pkl").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Checkpoint mismatch"):
                live_segments.chain(root, metadata, times)

    def test_integrated_reference_errors(self):
        report = check_replays.check("transport")
        self.assertEqual((report["passed"], report["steps"]), (14, 70881))
        self.assertLess(report["largest_relative_l2"], check_replays.LIMIT)
        flux = check_replays.check("flux")
        self.assertEqual((flux["passed"], flux["steps"]), (9, 70881))
        self.assertEqual(flux["outside_tolerance"],
                         ["19/coarse", "20/fine", "22/coarse", "22/fine", "23/coarse"])
        self.assertEqual(flux["worst_case"], [20, "fine", "n_e_m3"])
        self.assertAlmostEqual(flux["largest_relative_l2"], 0.02651500564, places=9)
        live = check_replays.check("live")
        self.assertEqual((live["steps"], live["profile_values"]), (98, 14112))
        self.assertEqual((live["exact"], live["passed"]), (13, 13))
        self.assertEqual(live["outside_tolerance"], ["17/fine"])
        self.assertAlmostEqual(live["largest_relative_l2"], 2.2820785535e-5, places=13)
        self.assertEqual(live["driver_sha256"],
                         audit.data(ROOT / "provenance/reproduction.json")["build"]["binaries"]["qlk_repeat"])
        times = np.arange(3.)
        self.assertIsNone(check_replays.first_exceedance(times, np.full(3, check_replays.LIMIT)))
        self.assertEqual(check_replays.first_exceedance(times, np.array([0., 1e-6, 1e-14])), 1.)

    def test_check_file_list(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            example = dest / "fields.csv"
            example.write_bytes(b"example\n")
            checksum = verify.digest(example)
            listed = f"{checksum}  fields.csv\n"
            f = dest / "inventory"
            f.write_text(listed, encoding="ascii")
            values, size = verify.verify_entries(dest, f)
            self.assertEqual((values, size), ({"fields.csv": checksum}, 8))
            for lines in (listed + listed, listed.replace("fields.csv", "../fields.csv")):
                f.write_text(lines, encoding="ascii")
                with self.assertRaisesRegex(ValueError, "Unsafe or repeated"):
                    verify.verify_entries(dest, f)
            f.write_text(listed, encoding="ascii")
            example.write_bytes(b"changed\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify.verify_entries(dest, f)

    def test_cpu_predictions(self):
        for name, complete in (("frozen", 20), ("retrain", 18)):
            location = verify.ROOT / "provenance/cpu" / name
            stats = prediction_bundle.check(location, self.grid)
            self.assertEqual(stats["primary_completed"], complete)
            self.assertEqual(sum(x == 80 for x in stats["primary_valid_until_s"].values()), complete)
            self.assertEqual(stats["point_outputs"]["n_values"], 256000)

    def test_cpu_reports(self):
        checks = check_receipts.check(self.grid)
        fresh, frozen = (checks[k]["fixed"] for k in ("retrain", "frozen"))
        self.assertEqual(frozen["matching_cases"], 24)
        self.assertEqual(fresh["matching_cases"], 15)
        self.assertAlmostEqual(frozen["point_relative_gain_percent"], 1.263849, places=6)
        self.assertAlmostEqual(fresh["point_relative_gain_percent"], 1.263849, places=6)
        self.assertEqual(checks["development"]["validation_fields"], 54)
        live = checks["live_restart"]
        self.assertEqual(live["identical_profile_values"], 1008)
        self.assertEqual(live["max_relative_l2_vs_archive"], 0.)
        worker = live["worker_control"]
        self.assertEqual(worker["binary_input_files"], 53)
        self.assertEqual(worker["exact_control"], {"full": True, "restart": False})
        self.assertGreater(worker["relative_l2_at_step_5"]["T_i_keV"], 1e-7)
        self.assertEqual(worker["max_abs_vs_full"], {"fresh": [0.]*3, "restart": [0.]*3})
        repeat = checks["training_repeat"]
        self.assertTrue(repeat["cpu_vs_cpu"]["matched"])
        self.assertEqual(repeat["cpu_vs_cpu"]["equal_parameters"], 42)
        self.assertEqual(repeat["cpu_vs_cpu"]["equal_selections"], 8)
        self.assertEqual(repeat["original_vs_cpu"]["equal_parameters"], 4)
        for name in ("frozen", "retrain"):
            tables = checks[name]["printed_tables"]
            self.assertEqual(tables["frames"], 960)
            self.assertEqual(tables["different_except_timing"], 0 if name == "frozen" else 68)
            self.assertEqual(tables["by_table"]["feedback_20s"]["changed_cells"], 0)
            d = checks["additional_diagnostics"][name]
            self.assertEqual(d["gradient_windows"]["out_of_tolerance"], 2)
            self.assertEqual(d["horizon_arrays"]["compared"], 64)

    def test_new_run_tables_separate_timings(self):
        tables = {p.stem: p.read_text(encoding="utf-8-sig") for p in (ROOT / "results/paper").glob("*.csv")}
        totals, changes = report_run.compare_cells(tables)
        self.assertFalse(changes)
        self.assertEqual(sum(v["rows"] for v in totals.values()), 55)
        rows = list(csv.reader(io.StringIO(tables["test_16_by_power"])))
        rows[1][-1] = "10.22"
        rows[2][3] = "4.2050"
        tables["test_16_by_power"] = rebuild_tables.csv_text(" ".join(rows[0]), rows[1:])
        counts, changes = report_run.compare_cells(tables)
        self.assertEqual(counts["test_16_by_power"]["changed_cells"], 1)
        self.assertEqual([c[-1] for c in changes], ["timing", "result"])

    def test_new_run_plot_limits(self):
        old = [-1., 0., 1.]
        self.assertEqual(render_feedback.limits([0., 0.1], old), old)
        for values in ([-4., 0.01], [1.2, 5.2], [-11., -4.]):
            ticks = render_feedback.limits(values, old)
            self.assertLessEqual(ticks[0], min(values))
            self.assertGreaterEqual(ticks[-1], max(values))
            self.assertIn(0., ticks)

    def test_guide_links(self):
        guides = [ROOT / "README.md", ROOT / "REPRODUCING.md", *sorted((ROOT / "legacy").glob("*/README.md"))]
        self.assertEqual(len(guides), 4)
        for page in guides:
            body = page.read_text(encoding="utf-8")
            for link in re.findall(r"\]\((?!https?://)([^)\n]+)\)", body):
                target, _, anchor = unquote(link).partition("#")
                file = (page.parent / target if target else page).resolve()
                self.assertTrue(file.is_relative_to(ROOT) and file.exists(), f"{page.name}: missing {link}")
                if anchor:
                    self.assertIn(f'id="{anchor}"', file.read_text(encoding="utf-8"))

    def test_plot_sources_and_labels(self):
        report = check_figures.check(self.grid)
        self.assertEqual(report["common_scans"], {"ITG": 79, "TEM": 18, "ETG": 76})
        self.assertEqual(len(report["vector_source_hashes_verified"]), 9)
        self.assertEqual(report["languages"], ["en", "zh"])
        for lang in ("en", "zh"):
            series = [v for k, v in report["plotted_curves"].items() if k.startswith(lang + "/")]
            self.assertEqual(sum(v["series"] for v in series), 218)
            self.assertEqual(sum(v["source_points"] for v in series), 8345)
            self.assertEqual(sum(v["simplified_paths"] for v in series), 7)
            self.assertEqual(sum(v["medians"] for v in series), 6)

    def test_plot_check_rejects_changed_vertex(self):
        text = (ROOT / "figures/en/05_profiles_21MW.tex").read_text(encoding="utf-8")
        altered = text.replace("(44.02,289.422)", "(44.02,291.422)", 1)
        self.assertNotEqual(text, altered)
        panels = check_plot_data.source_curves(self.grid)[5]
        with self.assertRaisesRegex(ValueError, "Figure 5 panel 1"):
            check_plot_data.compare_figure(5, altered, panels)
        unsimplified = np.array([[0., 0.], [1., 1.], [2., 0.]])
        self.assertAlmostEqual(check_plot_data.difference(unsimplified, unsimplified[[0, 2]], True), 1.)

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
