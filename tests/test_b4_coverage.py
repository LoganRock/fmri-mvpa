"""Exercise the study bilateral rule on synthetic native-grid masks."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import nibabel as nib
import numpy as np

from mvpa import load_participant


class BilateralCoverageTests(unittest.TestCase):
    def test_tier_requires_both_hemispheres_in_addition_to_coverage(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            affine = np.diag([2.4, 2.4, 2.4, 1])

            def save(name, labels):
                image = nib.Nifti1Image(labels, affine)
                image.header.set_xyzt_units("mm")
                nib.save(image, root / name)

            labels = np.ones((7, 7, 7), dtype=np.uint8)
            sides = labels.copy()
            save("tiers.nii.gz", labels)
            save("hemispheres.nii.gz", sides)
            spec = {
                "tiers": "tiers.nii.gz",
                "hemispheres": "hemispheres.nii.gz",
                "tier_qc": [True, False, False],
            }
            primary = dict(minimum=17, coverage=0.70, cross_tier=False, anatomy_only=True,
                           require_bilateral_centers=True)
            qc, _ = load_participant(spec, root, **primary)
            core = qc["regions"][0]
            self.assertEqual(qc["unmasked_lattice_voxels"], 33)
            self.assertGreaterEqual(core["coverage"], 0.70)
            self.assertFalse(core["eligible"])
            self.assertEqual(core["hemispheres"]["right"]["valid_centers"], 0)

            sides[4:] = 2
            save("hemispheres.nii.gz", sides)
            qc, _ = load_participant(spec, root, **primary)
            core = qc["regions"][0]
            self.assertTrue(core["eligible"])
            self.assertGreater(core["hemispheres"]["right"]["valid_centers"], 0)
            self.assertEqual(core["coverage"], core["geometrically_valid_centers"] / labels.size)

            strict = primary | {"minimum": 25, "coverage": 0.80}
            qc, _ = load_participant(spec, root, **strict)
            self.assertFalse(qc["regions"][0]["eligible"])
