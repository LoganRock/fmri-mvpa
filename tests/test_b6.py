"""Run with python -m unittest discover -s tests -p test_b6.py -v."""
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
from scipy import stats
from sklearn.metrics import balanced_accuracy_score

import mvpa


def participant(index, eligible=(True, True, True)):
    contrast = 0.05 + 0.004 * index
    return ({
        "id": str(index),
        "spatial_status": "available",
        "regions": [{
            "eligible": is_eligible,
            "eligible_centers": 3,
            "four_class_centers": 3,
            "four_class_mean": 0.60,
            "pink_minus_natural": -contrast if tier == 2 else contrast,
            "spatial_significant_centers": dict.fromkeys(mvpa.CLASSES, int(tier != 2)),
            "ovr_valid_centers": dict.fromkeys(mvpa.CLASSES, 3),
        } for tier, is_eligible in enumerate(eligible)],
    }, np.array([[0.6, 0.6, 0.6], [0.4, 0.4, 0.4]]))


def valid_draw_summary(records, weights, inference, randomized):
    return mvpa.group_summary(records, weights, inference, randomized, h1_mode="valid_draws")


class InferenceAudit(unittest.TestCase):
    def test_01_h1_fixed_tier_sets_and_equal_participant_weight(self):
        records = [participant(i) for i in range(15)]
        extra = participant(15, (False, True, False))
        extra[0]["regions"][1]["four_class_mean"] = 0.8
        extra[1][:, 1] = [0.8, 0.9]
        extra[1][:, [0, 2]] = np.nan
        summary = valid_draw_summary([*records, extra], np.array([0.2, 0.8]), True, True)
        core, belt, parabelt = summary["tests"][:3]
        self.assertEqual(summary["retained_by_tier"], dict(core=15, belt=16, parabelt=15))
        self.assertEqual(core["ids"], [str(i) for i in range(15)])
        self.assertIn("15", belt["ids"])
        self.assertNotIn("15", parabelt["ids"])
        self.assertAlmostEqual(belt["mean"], (15 * 0.6 + 0.8) / 16)
        self.assertAlmostEqual(core["p"], 0.2)
        self.assertAlmostEqual(belt["p"], 0.2)

    def test_02_h1_unresolved_statistics_do_not_drop_participants(self):
        records = [participant(i) for i in range(15)]
        records[0][0]["regions"][0]["four_class_mean"] = None
        records[1][1][1, 1] = np.nan
        core, belt, parabelt = valid_draw_summary(records, np.array([0.2, 0.8]), True, True)["tests"][:3]
        self.assertEqual(core["status"], "unresolved_observed_regional_mean")
        self.assertEqual(belt["status"], "conditional_valid_draws")
        for item in (core, belt):
            self.assertEqual(item["n"], 15)
            self.assertIsNone(item["holm_p"])
        self.assertIsNone(core["p"])
        self.assertIsNone(belt["p"])
        self.assertEqual(belt["conditional_p"], 1.0)
        self.assertEqual(belt["discarded_draws"], 1)
        self.assertAlmostEqual(belt["retained_assignment_mass"], 0.2)
        self.assertEqual(parabelt["status"], "available")

    def test_03_sample_size_boundary_and_two_tier_denominator(self):
        records = [participant(i) for i in range(15)]
        records[14][0]["regions"][1]["spatial_significant_centers"]["forest"] = 0
        one_tier = participant(15, (True, False, False))
        for n in (14, 15):
            with self.subTest(n=n):
                selected = records[:n]
                result = valid_draw_summary(selected, np.array([0.2, 0.8]), True, True)
                status = "available" if n == 15 else "insufficient_eligible_participants"
                self.assertTrue(all(t["status"] == status for t in result["tests"]))
                forest = result["H2_spatial_presence"]["forest"]
                self.assertEqual(forest["eligible_n"], n)
                self.assertEqual(forest["proportion_bounds"], [1, 1] if n == 14 else [14 / 15, 14 / 15])
                self.assertEqual(forest["minimum_n_met"], n == 15)
        with_one_tier = valid_draw_summary([*records, one_tier], np.array([0.2, 0.8]), True, True)
        self.assertEqual(with_one_tier["H2_spatial_presence"]["forest"]["eligible_n"], 15)

    def test_04_h2_presence_unresolved_when_whole_class_tier_missing(self):
        records = [participant(i) for i in range(15)]
        belt = records[0][0]["regions"][1]
        belt["spatial_significant_centers"]["forest"] = 0
        belt["ovr_valid_centers"]["forest"] = 0
        summary = valid_draw_summary(records, np.array([0.2, 0.8]), True, True)["H2_spatial_presence"]
        self.assertEqual(summary["forest"], {
            "eligible_n": 15, "resolved_n": 14, "known_meeting_criterion_n": 14,
            "known_non_success_n": 0, "unresolved_n": 1,
            "proportion_bounds": [14 / 15, 1.0], "unresolved_ids": ["0"], "minimum_n_met": True,
        })
        self.assertEqual(summary["office"]["proportion_bounds"], [1, 1])

    def test_13_partial_missing_h2_tier_is_unresolved_if_it_can_change_status(self):
        records = [participant(i) for i in range(15)]
        belt = records[0][0]["regions"][1]
        belt["spatial_significant_centers"]["forest"] = 0
        belt["ovr_valid_centers"]["forest"] = 2
        result = valid_draw_summary(records, np.array([0.2, 0.8]), True, True)
        forest = result["H2_spatial_presence"]["forest"]
        self.assertEqual(forest["resolved_n"], 14)
        self.assertEqual(forest["unresolved_n"], 1)
        self.assertEqual(forest["known_non_success_n"], 0)
        self.assertEqual(forest["proportion_bounds"], [14 / 15, 1])
        self.assertNotIn("proportion", forest)

    def test_05_h2a_direction_uncertainty_and_missing_contrast(self):
        records = [participant(i) for i in range(16)]
        records[-1][0]["regions"][0]["pink_minus_natural"] = None
        output = valid_draw_summary(records, np.array([0.2, 0.8]), True, True)
        for item, n in zip(output["tests"][3:], (15, 16)):
            x = 0.05 + 0.004 * np.arange(n)
            expected = stats.ttest_1samp(x, 0, alternative="greater")
            ci = stats.ttest_1samp(x, 0).confidence_interval(confidence_level=0.95)
            self.assertEqual(item["n"], n)
            self.assertAlmostEqual(item["mean"], float(x.mean()))
            self.assertAlmostEqual(item["sd"], float(x.std(ddof=1)))
            np.testing.assert_allclose(item["ci95"], ci)
            np.testing.assert_allclose(item["p"], expected.pvalue)
            self.assertEqual(item["df"], n - 1)
            self.assertAlmostEqual(item["t"], expected.statistic)
            self.assertAlmostEqual(item["cohen_dz"], float(x.mean() / x.std(ddof=1)))
            self.assertIsNotNone(item["skewness"])
            self.assertEqual(len(item["leave_one_out_mean_range"]), 2)
        self.assertEqual(output["tests"][3]["undefined_contrast_ids"], ["15"])
        self.assertTrue(output["H2A_fully_supported"])

    def test_06_h2a_zero_variance_and_both_required(self):
        records = [participant(i) for i in range(15)]
        for record, _ in records:
            record["regions"][2]["pink_minus_natural"] = -0.1
        output = valid_draw_summary(records, np.array([0.2, 0.8]), True, True)
        self.assertEqual(output["tests"][4]["status"], "zero_variance_t_test_undefined")
        self.assertIsNone(output["tests"][4]["holm_p"])
        self.assertIsNone(output["H2A_fully_supported"])
        for i, (record, _) in enumerate(records):
            record["regions"][2]["pink_minus_natural"] = 0.05 + 0.004 * i
        output = valid_draw_summary(records, np.array([0.2, 0.8]), True, True)
        self.assertGreater(output["tests"][4]["p"], 0.95)
        self.assertFalse(output["H2A_fully_supported"])

    def test_07_fixed_holm_family_and_explicitly_unavailable_assignments(self):
        self.assertEqual(mvpa.holm([0.01, None, None, None, None]), [0.05, None, None, None, None])
        np.testing.assert_allclose(mvpa.holm([0.03, 0.01, 0.011, 0.04, 0.8]),
                                   [0.09, 0.05, 0.05, 0.09, 0.8])
        records = [participant(i) for i in range(15)]
        for record, _ in records:
            record["spatial_status"] = "randomization_not_run"
        output = valid_draw_summary(records, None, True, False)
        self.assertEqual(len(output["tests"]), 5)
        self.assertTrue(all(t["status"] == "assignment_inference_unavailable" for t in output["tests"][:3]))
        self.assertTrue(all(t["p"] is None and t["holm_p"] is None for t in output["tests"][:3]))
        self.assertIsNone(output["H1_supported"])
        self.assertLessEqual(output["tests"][3]["holm_p"], 0.05)
        self.assertEqual(output["H2_spatial_presence"]["forest"]["proportion_bounds"], [0, 1])

    def test_08_exact_mc_ties_and_assignment_contract(self):
        self.assertAlmostEqual(mvpa.mc_or_exact(0.6, np.array([0.6, 0.4, 0.8]), np.array([0.2, 0.3, 0.5])), 0.7)
        self.assertEqual(mvpa.mc_or_exact(0.6, np.array([0.6, 0.6, 0.4]), None), 0.75)
        self.assertEqual(mvpa.mc_or_exact(1.0, np.zeros(10_000), None), 1 / 10_001)
        spec = dict(assignment_verified=True, documentation="Synthetic independent example",
                    mode="independent_uniform_within_block")
        draws, weights = mvpa.assignments_for(spec, ["a", "b"], [], Path("."))
        repeat, _ = mvpa.assignments_for(spec, ["a", "b"], [], Path("."))
        self.assertEqual(draws.shape, (10_000, 2, 24))
        self.assertIsNone(weights)
        np.testing.assert_array_equal(draws, repeat)
        self.assertTrue(np.all(np.sort(draws.reshape(-1, 4), axis=-1) == np.arange(4)))
        with self.assertRaisesRegex(ValueError, "verified"):
            mvpa.assignments_for(dict(spec, assignment_verified=False), ["a"], [], Path("."))

    def test_09_h1_requires_one_adjusted_significant_tier(self):
        records = [participant(i) for i in range(15)]
        counts = [np.full((2, 3), 3) for _ in records]
        strong_weights = np.array([0.005, 0.995])
        output = mvpa.group_summary(records, strong_weights, True, True, "fixed_centers", counts)
        self.assertTrue(output["H1_supported"])
        output = mvpa.group_summary(records, np.array([0.2, 0.8]), True, True, "fixed_centers", counts)
        self.assertFalse(output["H1_supported"])
        diagnostic = valid_draw_summary(records, strong_weights, True, True)
        self.assertIsNone(diagnostic["H1_supported"])
        self.assertTrue(all(row["p"] == 0.005 and row["holm_p"] is None for row in diagnostic["tests"][:3]))


    def test_14_h1_fixed_centers_and_unselected_paths(self):
        weights = np.array([0.2, 0.8])
        records = [participant(i) for i in range(15)]
        counts = [np.full((2, 3), 3) for _ in records]
        counts[0][1, 0] = 2
        records[1][0]["regions"][1]["four_class_centers"] = 2
        output = mvpa.group_summary(records, weights, True, True, "fixed_centers", counts)
        self.assertEqual([r["status"] for r in output["tests"][:3]],
                         ["unresolved_fixed_center_set", "unresolved_fixed_center_set", "available"])
        self.assertEqual(output["tests"][2]["p"], 0.2)
        valid = valid_draw_summary(records, weights, True, True)
        self.assertEqual(output["tests"][2]["p"], valid["tests"][2]["p"])
        records[0][1][1, 0] = np.nan
        mc = valid_draw_summary(records, None, True, True)["tests"][0]
        self.assertEqual(mc["conditional_p"], 1.0)
        self.assertIsNone(mc["holm_p"])
        output = mvpa.group_summary(records, weights, True, True)
        self.assertTrue(all(t["status"] == "h1_mode_unselected" for t in output["tests"][:3]))


class SpatialAudit(unittest.TestCase):
    def test_10_joint_max_common_centers_percent_and_fold_diagnostics(self):
        observed = np.tile(np.arange(4), 6)
        shuffled = np.roll(observed, 1)
        weights = np.array([0.04, 0.96])
        ref = mvpa.image_like(np.zeros((4, 1, 1), dtype=np.uint8), nib.Nifti1Image(
            np.zeros((4, 1, 1), dtype=np.uint8), np.eye(4)
        ))
        prepared = (ref, np.array([[i, 0, 0] for i in range(4)]), np.array([0, 0, 0, 1]),
                    np.ones(4, dtype=int), [[0], [1], [2], [3]], np.array([True, True, False, True]),
                    np.tile(np.arange(4), (24, 1)))
        qc = {"regions": [{"eligible": True}, {"eligible": True}, {"eligible": False}]}
        obs_by_center = {0: [0.4, 0.95, 0.6, 0.5, 0.8], 1: [0.8, np.nan, 0.99, 0.99, 0.99],
                         3: [0.5, 0.55, 0.6, 0.65, 0.93]}
        null_by_center = {0: [0.5, 0.7, 0.72, 0.75, 0.79], 1: [np.nan, 0.6, 0.7, 0.78, 0.81],
                          3: [0.25, 0.65, 0.70, 0.91, 0.7]}

        def run_case(folder, missing_null=False, partial_null=False):
            calls = dict.fromkeys([0, 1, 3], 0)

            def decode(x, labels, binary, fits, cached=None):
                center = int(x[0, 0])
                task = calls[center] // 2
                calls[center] += 1
                if cached is not None:
                    failed = (missing_null and binary) or (partial_null and center == 3 and task == 3)
                    score = np.nan if failed else null_by_center[center][task]
                else:
                    score = obs_by_center[center][task]
                prediction = labels.copy()
                if binary:
                    prediction[0] = 1 - prediction[0]
                return (score, prediction, [1.0] * 6) if np.isfinite(score) else (np.nan, None, None)

            folder.mkdir()
            setup = dict(minimum=1, coverage=0.7, cross_tier=False, anatomy_only=False)
            with patch.object(mvpa, "load_participant", return_value=(qc, prepared)), patch.object(mvpa, "decode", decode):
                report, null_means = mvpa.subject(
                    {"id": "toy"}, folder, folder, setup, observed, np.stack([observed, shuffled]), weights
                )
            return folder / "toy", report, null_means

        with tempfile.TemporaryDirectory() as directory:
            folder, summary, null = run_case(Path(directory) / "available")
            core = summary["regions"][0]
            self.assertAlmostEqual(core["four_class_mean"], 0.6)
            np.testing.assert_allclose(null[:, 0], [0.6, 0.5])
            self.assertEqual(core["eligible_centers"], 2)
            self.assertEqual(core["common_centers"], 1)
            self.assertEqual(core["common_center_coverage"], 0.5)
            self.assertEqual(core["ovr_valid_centers"]["underwater"], 2)
            self.assertAlmostEqual(core["pink_minus_natural"], 0.8 - (0.95 + 0.6 + 0.5) / 3)
            self.assertEqual(core["spatial_significant_center_percent"]["forest"], 50.0)
            with np.load(folder / "null_summaries.npz") as archive:
                np.testing.assert_allclose(archive["spatial_max"], [1.0, 0.91])
                np.testing.assert_array_equal(archive["four_class_center_counts"][:, 0], [2, 1])
            pmap = nib.load(folder / "fwer_p_forest.nii.gz").get_fdata().ravel()
            np.testing.assert_allclose(pmap, [0.04, np.nan, np.nan, 1.0])
            diagnostics = json.loads((folder / "fold_diagnostics.json").read_text())
            self.assertEqual(len(diagnostics), 90)
            first = next(r for r in diagnostics if r["tier"] == "core" and r["task"] == "forest")
            self.assertEqual(first["confusion"], [[3, 0], [1, 0]])
            self.assertEqual(first["prediction_counts"], [4, 0])
            self.assertEqual(first["sensitivity"], 0.0)
            self.assertEqual(first["specificity"], 1.0)
            self.assertEqual(first["balanced_accuracy"], 0.5)
            rows = json.loads((folder / "fold_summary.json").read_text())
            forest = next(r for r in rows if r["tier"] == "core" and r["task"] == "forest")
            np.testing.assert_allclose(forest["balanced_accuracy"]["sd"], np.std([0.5] + [1.] * 5, ddof=1))
            folder, summary, _ = run_case(Path(directory) / "missing", missing_null=True)
            self.assertEqual(summary["spatial_status"], "available")
            self.assertEqual(summary["spatial_draws_with_ceiling"], 2)
            with np.load(folder / "null_summaries.npz") as archive:
                np.testing.assert_allclose(archive["spatial_max"], [1.0, 1.0])
                np.testing.assert_array_equal(archive["spatial_ceiling_applied"], [True, True])

            folder, summary, _ = run_case(Path(directory) / "partial", partial_null=True)
            self.assertEqual(summary["spatial_status"], "available")
            with np.load(folder / "null_summaries.npz") as archive:
                np.testing.assert_allclose(archive["spatial_max"], [1.0, 1.0])
                self.assertEqual(archive["spatial_center_counts"][1, 2], 2)

    def test_11_native_geometry_coverage_and_cross_tier(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            ref = nib.Nifti1Image(np.zeros((7, 7, 7), dtype=np.uint8), np.diag([2.4, 2.4, 2.4, 1]))
            tier_mask = np.ones(ref.shape, dtype=np.uint8)
            tier_mask[4:] = 2
            hemispheres = np.ones(ref.shape, dtype=np.uint8)
            hemispheres[:, 3:] = 2
            for name, value in (("tiers", tier_mask), ("hemispheres", hemispheres)):
                nib.save(mvpa.image_like(value, ref), base / f"{name}.nii.gz")
            spec = dict(tiers="tiers.nii.gz", hemispheres="hemispheres.nii.gz", tier_qc=[True, True, False])
            primary = mvpa.load_participant(spec, base, 17, 0.7, False, True)[0]
            cross = mvpa.load_participant(spec, base, 17, 0.7, True, True)[0]
            failed_belt = mvpa.load_participant(
                dict(spec, tier_qc=[True, False, False]), base, 17, 0.7, True, True
            )[0]
            self.assertEqual(failed_belt["regions"][0]["neighborhood_voxel_counts"],
                             primary["regions"][0]["neighborhood_voxel_counts"])
            self.assertFalse(failed_belt["regions"][1]["eligible"])
            strict = mvpa.load_participant(spec, base, 25, 0.8, False, True)[0]
            self.assertEqual(primary["unmasked_lattice_voxels"], 33)
            self.assertGreater(cross["regions"][0]["coverage"], primary["regions"][0]["coverage"])
            self.assertLess(strict["regions"][0]["coverage"], primary["regions"][0]["coverage"])
            core = primary["regions"][0]
            self.assertAlmostEqual(core["mask_volume_mm3"], 4 * 7 * 7 * 2.4**3, places=3)
            self.assertEqual(sum(side["valid_centers"] for side in core["hemispheres"].values()),
                             core["geometrically_valid_centers"])
            histogram = dict(enumerate(core["neighborhood_voxel_counts"]))
        self.assertEqual(sum(histogram.values()), 196)
        self.assertAlmostEqual(core["truncated_fraction"], 1 - histogram.get(33, 0) / 196)

    def test_12_pooled_predictions_and_fit_failure_use_missing(self):
        labels = np.tile(np.arange(4), 6)
        counts = np.zeros(3, dtype=int)

        def predictor(y, train, test, c):
            self.assertTrue(set(train).isdisjoint(test))
            prediction = y[test].copy()
            prediction[0] = (prediction[0] + 1) % len(np.unique(y))
            return prediction

        for y, binary in ((labels, False), ((labels == 0).astype(int), True)):
            score, pred, chosen = mvpa.decode(np.zeros((24, 1)), y, binary, counts, cached=predictor)
            self.assertAlmostEqual(score, balanced_accuracy_score(y, pred))
            self.assertEqual(len(pred), 24)
            self.assertEqual(chosen, [mvpa.GRID[0]] * 6)
        missing = mvpa.decode(np.zeros((24, 1)), labels, False, counts, cached=lambda *_: None)
        self.assertTrue(np.isnan(missing[0]))
        self.assertIsNone(missing[1])


    def test_15_diagnose_failed_fits_before_spatial_fallback(self):
        counts = np.zeros(len(mvpa.FIT_COLUMNS), dtype=int)
        indices = np.arange(4)
        features = np.column_stack((indices, np.ones(4)))
        self.assertIsNone(mvpa.predict(features, np.zeros(4, dtype=int), indices, indices, 1.0, True, counts))
        self.assertEqual(counts[3], 1)
        self.assertEqual(counts[0], 0)

        class WarnedFit:
            def fit(self, x, y):
                self.coef_ = np.ones((1, 2))
                self.intercept_ = np.zeros(1)
                warnings.warn("configured test failure", mvpa.ConvergenceWarning)
                return self

            def __getitem__(self, _):
                return self

            def predict(self, x):
                return (x[:, 0] >= 2).astype(int)

        with patch.object(mvpa, "make_pipeline", side_effect=lambda *_: WarnedFit()):
            self.assertIsNone(mvpa.predict(features, np.array([0, 0, 1, 1]), indices, indices, 1, True, counts))
        by_reason = dict(zip(mvpa.FIT_COLUMNS, counts))
        self.assertEqual(by_reason["convergence_warning"], 2)
        self.assertEqual(by_reason["perfect_training_prediction_on_failed_fit"], 2)
        self.assertEqual(by_reason["constant_feature_on_failed_fit"], 2)
        self.assertEqual(by_reason["all_features_constant_on_failed_fit"], 0)
        # Constant features alone do not invalidate an otherwise successful regularized fit.
        prediction = mvpa.predict(np.ones_like(features), np.array([0, 0, 1, 1]), indices, indices, 1, True, counts)
        self.assertIsNotNone(prediction)


if __name__ == "__main__":
    unittest.main()
