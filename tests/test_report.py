import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import nibabel as nib
import numpy as np

from mvpa import CLASSES, TIERS, image_like
from report import TEST_NAMES, write_report


class ResultsReportTests(unittest.TestCase):
    def test_completed_inference_report(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            results = base / "results"
            results.mkdir()
            (results / "COMPLETE").touch()
            scores = dict(zip(CLASSES, [.5, .6, .7, .9]))

            def save_json(path, obj):
                path.write_text(json.dumps(obj))

            save_json(results / "run.json", {"phase": "inference", "variant": "primary",
                                             "participant_ids": ["one", "two"]})
            tests = [{"test": name, "n": 16, "p": .01, "holm_p": .03,
                      "status": "available"} for name in TEST_NAMES]
            tests[1].update(p=None, holm_p=None, status="unresolved_fixed_center_set")
            tests[4].update(p=.07, holm_p=.14)
            presence = {"eligible_n": 2, "known_meeting_criterion_n": 0,
                        "known_non_success_n": 1, "unresolved_n": 1,
                        "proportion_bounds": [0, .5], "minimum_n_met": False}
            save_json(results / "group.json", {"tests": tests, "h1_mode": "fixed_centers",
                      "H2_spatial_presence": dict.fromkeys(CLASSES, presence)})
            for participant, count, correct in (("one", 100, True), ("two", 1, False)):
                dest = results / participant
                dest.mkdir()
                matrix = np.eye(2, dtype=int) * count
                if not correct:
                    matrix = matrix[:, ::-1]
                save_json(dest / "fold_diagnostics.json", [
                    {"tier": tier, "task": "forest", "confusion": matrix.tolist()} for tier in TIERS
                ])
                save_json(dest / "results.json", {"regions": [
                    {"tier": tier, "eligible": True, "ovr_common_center_means": scores} for tier in TIERS
                ]})

            shape = (7, 8, 9)
            reference = nib.Nifti1Image(np.zeros(shape), np.eye(4))
            labels = np.zeros(shape, dtype=np.uint8)
            for i in range(1, 4):
                labels[i, 2:4, 2:4] = i
            template, tiers = base / "template.nii.gz", base / "tiers.nii.gz"
            nib.save(image_like(np.ones(shape), reference), template)
            nib.save(image_like(labels, reference), tiers)

            output = base / "report"
            write_report(results, output, template=template, tiers=tiers, space="Synthetic template")
            for name in ("confusion_four_class.png", "confusion_forest.png", "rq2_sounds.png",
                         "h2a_comparisons.png", "h1_holm_p.png", "h2a_holm_p.png"):
                self.assertGreater((output / name).stat().st_size, 0)
            html = (output / "index.html").read_text()
            self.assertIn("Figure 7", html)
            self.assertIn("Table 4", html)

            h1 = nib.load(output / "h1_holm_p.nii.gz").get_fdata()
            h2a = nib.load(output / "h2a_holm_p.nii.gz").get_fdata()
            np.testing.assert_allclose(h1[np.isin(labels, [1, 3])], .03)
            self.assertTrue(np.isnan(h1[np.isin(labels, [0, 2])]).all())
            np.testing.assert_allclose(h2a[labels == 3], .14)
            self.assertTrue(np.isnan(h2a[labels == 2]).all())
            with (output / "decoding_descriptives.csv").open(newline="") as handle:
                summary = next(csv.DictReader(handle))
            self.assertEqual(int(summary["n"]), 2)
            self.assertAlmostEqual(float(summary["mean"]), .5)
            with (output / "h2a_participant_contrasts.csv").open(newline="") as handle:
                contrasts = list(csv.DictReader(handle))
            np.testing.assert_allclose([float(row["directional_difference"]) for row in contrasts],
                                       [.3, .3, -.3, -.3])

            shifted = np.eye(4)
            shifted[0, 3] = 1
            nib.save(image_like(labels, nib.Nifti1Image(labels, shifted)), tiers)
            with self.assertRaisesRegex(ValueError, "expected grid"):
                write_report(results, base / "invalid", template=template, tiers=tiers,
                             space="Synthetic template")
            self.assertFalse((base / "invalid").exists())
