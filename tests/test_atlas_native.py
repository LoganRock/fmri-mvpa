"""Synthetic checks for mask labeling and external command wiring."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np

from atlas_native import PARCEL_GROUPS, SIDES, assign_labels, check_grid, create_masks


class NativeAtlasTests(unittest.TestCase):
    def test_threshold_ties_and_gray_matter(self):
        maps = np.asarray([
            [0.8, 0.8, 0.1, 0, 0, 0],
            [0, 0.8, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0.51],
            [0, 0, 0, 0.9, 0.71, 0.5],
            [0, 0, 0, 0, 0.8, 0],
            [0, 0, 0, 0, 0, 0],
        ])
        gray = np.array([True, True, True, False, True, True])
        tiers, sides, ambiguous = assign_labels(maps, gray, 0.5, 0.015)
        np.testing.assert_array_equal(tiers, [1, 0, 0, 0, 3, 0])
        np.testing.assert_array_equal(sides, [1, 0, 0, 0, 1, 0])
        self.assertEqual(ambiguous, 2)

    def test_grid_rejects_world_coordinate_shift(self):
        image = nib.Nifti1Image(np.zeros((3, 3, 3)), np.eye(4))
        affine = np.eye(4)
        affine[0, 3] = 2.4
        shifted = nib.Nifti1Image(np.zeros((3, 3, 3)), affine)
        shifted.header.set_xyzt_units("mm")
        with self.assertRaisesRegex(ValueError, "expected grid"):
            check_grid(shifted, image, "test")

    def test_atlas_command_wiring_and_native_mask_outputs(self):
        with tempfile.TemporaryDirectory(prefix="mvpa input ") as temp:
            root = Path(temp)
            voxels = (3, 3, 3)
            affine = np.diag([2.4, 2.4, 2.4, 1])

            def save(path, data):
                image = nib.Nifti1Image(data, affine)
                image.header.set_xyzt_units("mm")
                nib.save(image, path)

            save(root / "template.nii.gz", np.zeros(voxels))
            save(root / "t1.nii.gz", np.ones(voxels))
            save(root / "gray.nii.gz", np.full(voxels, 3, dtype=np.uint8))
            save(root / "reference.nii.gz", np.zeros(voxels))
            save(root / "bold.nii.gz", np.zeros((*voxels, 4)))
            (root / "fnirt.cnf").touch()
            parcels = {}
            for tier, group in enumerate(PARCEL_GROUPS):
                for h, side in enumerate(SIDES):
                    for parcel in group:
                        filename = f"{side}_{parcel}.nii.gz"
                        p = np.zeros(voxels, dtype=np.uint8)
                        p[tier, h, 0] = 80
                        save(root / filename, p)
                        parcels[f"{side}:{parcel}"] = filename

            config = root / "atlas.json"
            spec = dict(atlas_release="synthetic", template_space="synthetic",
                        atlas_template="template.nii.gz", fnirt_config="fnirt.cnf",
                        native_t1="t1.nii.gz", native_bold="bold.nii.gz",
                        bold_reference="reference.nii.gz", gray_matter="gray.nii.gz",
                        gray_matter_labels=[3], probability_scale=100,
                        probability_threshold=0.25, tie_tolerance=0, parcels=parcels)
            config.write_text(json.dumps(spec))
            commands = []

            def stub(argv, **kwargs):
                del kwargs
                commands.append(argv)
                cmd = argv[0]
                named = dict(a.split("=", 1) for a in argv[1:] if a.startswith("--") and "=" in a)
                if cmd == "mri_convert":
                    shutil.copyfile(argv[1], argv[2])
                if cmd == "flirt":
                    if "-omat" in argv:
                        Path(argv[argv.index("-omat") + 1]).touch()
                    if "-out" in argv:
                        shutil.copyfile(argv[argv.index("-in") + 1], argv[argv.index("-out") + 1])
                if cmd == "fnirt":
                    Path(named["--cout"]).touch()
                if cmd in ("invwarp", "convertwarp"):
                    Path(named["--out"]).touch()
                if cmd == "convert_xfm":
                    Path(argv[argv.index("-omat") + 1]).touch()
                if cmd == "applywarp" and Path(named["--warp"]).name == "bridge.nii.gz":
                    self.assertIn("--rel", argv)
                    self.assertIn("--interp=nn" if "gray" in named["--in"] else "--interp=trilinear", argv)
                    shutil.copyfile(named["--in"], named["--out"])
                elif cmd == "applywarp":
                    self.assertIn("--interp=trilinear", argv)
                    self.assertIn("--datatype=float", argv)
                    self.assertIn("--rel", argv)
                    self.assertEqual(Path(named["--ref"]), root / "reference.nii.gz")
                    self.assertEqual(Path(named["--warp"]).name, "atlas_to_bold_relwarp.nii.gz")
                    shutil.copyfile(named["--in"], named["--out"])
                return subprocess.CompletedProcess(argv, 0)

            output = root / "atlas output"
            with patch("atlas_native.shutil.which", return_value="/mock/tool"), patch(
                "atlas_native.subprocess.run", side_effect=stub
            ):
                create_masks(config, output)
                self.assertTrue((output / "COMPLETE").is_file())
                with self.assertRaises(FileExistsError):
                    create_masks(config, output)
            self.assertEqual(sum(cmd[0] == "applywarp" for cmd in commands), 16)
            inverse = next(cmd for cmd in commands if cmd[0] == "invwarp")
            self.assertIn(f"--ref={output / 't1_native.nii.gz'}", inverse)
            composed = next(cmd for cmd in commands if cmd[0] == "convertwarp")
            self.assertIn(f"--postmat={output / 't1_to_bold.mat'}", composed)
            tier_img = nib.load(output / "tiers.nii.gz")
            sides_img = nib.load(output / "hemispheres.nii.gz")
            np.testing.assert_array_equal(tier_img.get_fdata()[:, :2, 0], [[1, 1], [2, 2], [3, 3]])
            np.testing.assert_array_equal(sides_img.get_fdata()[:, :2, 0], [[1, 2], [1, 2], [1, 2]])
            qc = json.loads((output / "atlas_qc.json").read_text())
            self.assertEqual(qc["registration_qc"], "pending_visual_review")
            self.assertAlmostEqual(qc["tier_hemisphere_counts"]["core"]["left"]["volume_mm3"],
                                   13.824, places=4)

            commands.clear()
            save(root / "bridge.nii.gz", np.zeros((*voxels, 3)))
            spec["parcels"]["left:Te2.1"] = None
            save(root / "right_TPJ.nii.gz", np.zeros(voxels))
            spec["t1_to_bold_transform"] = {
                "kind": "relative_warp", "path": "bridge.nii.gz",
                "documentation": "Mock bridge to the distortion-matched run reference.",
            }
            config.write_text(json.dumps(spec))
            output = root / "atlas output bridge"
            with patch("atlas_native.shutil.which", return_value="/mock/tool"), patch(
                "atlas_native.subprocess.run", side_effect=stub
            ):
                create_masks(config, output)
            self.assertEqual(sum(cmd[0] == "applywarp" for cmd in commands), 17)
            self.assertFalse(any(cmd[0] == "convert_xfm" for cmd in commands))
            composed = next(cmd for cmd in commands if cmd[0] == "convertwarp")
            self.assertIn(f"--warp2={root / 'bridge.nii.gz'}", composed)
            self.assertIn("--rel", composed)
            qc = json.loads((output / "atlas_qc.json").read_text())
            self.assertEqual(qc["missing_source_parcels"], ["left:Te2.1"])
            self.assertEqual(qc["tiers_withheld_for_missing_source_parcels"], ["belt"])
            counts = qc["gray_matter_voxels_above_threshold_by_parcel"]
            self.assertIsNone(counts["left:Te2.1"])
            self.assertEqual(counts["right:TPJ"], 0)
            labels = nib.load(output / "tiers.nii.gz").get_fdata()
            np.testing.assert_array_equal(labels[:, :2, 0], [[1, 1], [0, 0], [3, 3]])

    def test_b4_inclusive_threshold_and_cross_label_tolerance(self):
        maps = np.zeros((6, 4))
        maps[0] = [0.25, 0.24999, 0.7, 0.7]
        maps[2] = [0, 0, 0.6999995, 0.699998]
        tiers, sides, ambiguous = assign_labels(maps, np.ones(4, dtype=bool), 0.25, 1e-6)
        np.testing.assert_array_equal(tiers, [1, 0, 0, 1])
        np.testing.assert_array_equal(sides, [1, 0, 0, 1])
        self.assertEqual(ambiguous, 1)


if __name__ == "__main__":
    unittest.main()
