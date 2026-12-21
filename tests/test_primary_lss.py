"""Synthetic regression checks for the MEMRI2 primary LSS profile."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np
import pandas as pd

from lss import lss_design

ROOT = Path(__file__).resolve().parents[1]


class PrimaryLssTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.n = 295
        self.trial = 4
        self.voxel = (1, 0, 0)
        self.affine = np.diag([2.4, 2.4, 2.4, 1.0])
        self.events = pd.DataFrame({"onset": 3 + 12 * np.arange(24), "duration": 8})
        self.events.to_csv(self.root / "trials.tsv", sep="\t", index=False)
        self.cols = ["tx", "ty", "tz", "rx", "ry", "rz"]
        self.motion = pd.DataFrame(np.random.default_rng(16).normal(0, .01, (self.n, 6)),
                                   columns=self.cols)
        self.motion["fd_mm"] = 0.0
        mask = np.ones((2, 2, 2), dtype=np.uint8)
        nib.save(nib.Nifti1Image(mask, self.affine), self.root / "mask.nii.gz")
        self.spec = {
            "input_profile": "memri2_primary",
            "intake": {"verified": True, "bold_stage": "native_tedana_prefilter",
                       "documentation": "Synthetic clean post-tedana fixture, frame reference at 0.5 s."},
            "bold": "bold.nii.gz", "mask": "mask.nii.gz", "trials": "trials.tsv",
            "confounds": "motion.tsv", "motion_columns": self.cols, "rotation_units": "radians",
            "verified_power_fd_column": "fd_mm",
            "hrf": "glover", "drift": "cosine_0.008", "frame_time_reference_seconds": .5,
        }

    def fit(self, name, spikes=()):
        self.motion.loc[list(spikes), "fd_mm"] = .51
        self.motion.to_csv(self.root / "motion.tsv", sep="\t", index=False)
        (self.root / "settings.json").write_text(json.dumps(self.spec))
        empty = pd.DataFrame(index=range(self.n))
        target = lss_design(self.events, np.arange(self.n) + .5, empty, empty, "glover", self.trial)
        rng = np.random.default_rng(43)
        bold = 100 + rng.normal(0, .003, (2, 2, 2, self.n))
        bold[self.voxel] += 3 * target["target"].to_numpy()
        bold[..., list(spikes)] += 25
        image = nib.Nifti1Image(bold, self.affine)
        image.header.set_xyzt_units("mm", "sec")
        nib.save(image, self.root / "bold.nii.gz")
        output = self.root / name
        proc = subprocess.run(
            [sys.executable, str(ROOT / "lss.py"), str(self.root / "settings.json"), str(output)],
            text=True, capture_output=True,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
        )
        return output, proc

    def test_motion_free_and_motion_heavy_recover_planted_beta(self):
        # 35 adjacent flags plus independent scattered flags total exactly 20%.
        flags = list(range(114, 149)) + list(range(2, 98, 4))
        self.assertEqual(len(flags), 59)
        for name, spikes in (("clean", []), ("motion_heavy", flags)):
            with self.subTest(name=name):
                output, proc = self.fit(name, spikes)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                betas = nib.load(output / "betas.nii.gz").get_fdata()
                self.assertEqual(betas.shape[-1], 24)
                self.assertAlmostEqual(betas[self.voxel + (self.trial,)], 3.0, places=2)
                design = pd.read_csv(output / "design_04.tsv", sep="\t")
                np.testing.assert_array_equal(design["frame_time"], np.arange(self.n) + .5)
                np.testing.assert_allclose(
                    design["motion_tx_diff"], np.diff(self.motion["tx"], prepend=self.motion["tx"][0])
                )
                for index in spikes:
                    np.testing.assert_array_equal(
                        design[f"censor_spike_{index}"], np.arange(self.n) == index
                    )
                qc = json.loads((output / "design_qc.json").read_text())
                self.assertEqual(qc["fit_thresholds"], {
                    "maximum_scaled_condition_number": 1000, "minimum_residual_df_nominal": 1,
                })
                self.assertTrue(all(row["scaled_condition_number"] <= 1000 for row in qc["designs"]))
                self.assertTrue(all(row["finite_in_mask"] for row in qc["designs"]))

    def test_guardrails_stop_before_beta_output(self):
        original_motion = self.motion.copy()
        original_spec = self.spec.copy()
        cases = [
            ("too_much_motion", "B2 run motion limit"),
            ("unverified", "Verify B3 derivative provenance"),
            ("prior_filter", "Verify B3 derivative provenance"),
            ("misaligned_motion", "one aligned row"),
            ("rank_deficient", "Rank-deficient design"),
            ("near_collinear", "condition-number threshold"),
        ]
        for name, message in cases:
            with self.subTest(name=name):
                self.motion = original_motion.copy()
                self.spec = original_spec.copy()
                flags = []
                if name == "too_much_motion":
                    flags = list(range(60))
                elif name == "unverified":
                    self.spec["frame_time_reference_seconds"] = None
                elif name == "prior_filter":
                    self.spec["intake"] = {**self.spec["intake"], "bold_stage": "pre_filtered"}
                elif name == "misaligned_motion":
                    self.motion = self.motion.iloc[:-1].copy()
                elif name == "rank_deficient":
                    self.motion["tz"] = self.motion["ty"]
                elif name == "near_collinear":
                    self.motion["tz"] = self.motion["ty"] + 1e-5 * self.motion["tx"] ** 2
                output, proc = self.fit(name, flags)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(message, proc.stderr)
                self.assertFalse((output / "betas.nii.gz").exists())
                self.assertFalse((output / "COMPLETE").exists())
