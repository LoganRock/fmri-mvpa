"""Generate independent synthetic beta series for the group-inference smoke test."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

CLASSES = np.array(["forest", "underwater", "office", "pink_noise"])
WEIGHTS = [0.01, 0.11, 0.28, 0.60]
N_PARTICIPANTS = 16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    root = parser.parse_args().output
    root.mkdir(parents=True, exist_ok=False)
    affine = np.diag([2.4, 2.4, 2.4, 1.0])
    shape = (13, 3, 2)
    clusters = [(1, slice(0, 3), 0), (6, slice(0, 3), 0), (11, slice(0, 3), 0)]
    tiers = np.zeros(shape, dtype=np.uint8)
    hemispheres = np.zeros(shape, dtype=np.uint8)
    for tier, cluster in enumerate(clusters, 1):
        tiers[cluster] = tier
        hemispheres[cluster] = 1 + tier % 2

    def save(array, path):
        image = nib.Nifti1Image(array, affine)
        image.header.set_xyzt_units("mm", "sec")
        nib.save(image, root / path)

    save(tiers, "tiers.nii.gz")
    save(hemispheres, "hemispheres.nii.gz")

    # In core, pink is distinct. In parabelt, pink lies inside the triangle
    # formed by the natural classes, so the linear pink contrast is weaker.
    profiles = [
        np.array([[0, 0, 0], [.05, 0, 0], [0, .05, 0], [3, 3, 3]]),
        np.array([[2, 0, 0], [0, 2, 0], [0, 0, 2], [-1, -1, -1]]),
        np.array([[3, 0, 0], [0, 3, 0], [0, 0, 3], [1, 1, 1]]),
    ]
    schedules = [{"probability": mass, "labels": {}} for mass in WEIGHTS]
    participants = []
    for index, seed in enumerate(np.random.SeedSequence(2604).spawn(N_PARTICIPANTS), 1):
        rng = np.random.default_rng(seed)
        subject = f"toy-{index:02d}"
        (root / subject).mkdir()
        labels = np.concatenate([rng.permutation(4) for _ in range(6)])
        pd.DataFrame({
            "onset": 3 + 12 * np.arange(24), "duration": 8,
            "block": np.repeat(np.arange(6), 4), "category": CLASSES[labels],
        }).to_csv(root / subject / "trials.tsv", sep="\t", index=False)
        betas = rng.normal(0, 0.14 + 0.025 * index, (*shape, 24))
        for cluster, profile in zip(clusters, profiles):
            betas[cluster] += profile[labels].T
        save(betas.astype(np.float32), f"{subject}/betas.nii.gz")
        for draw, schedule in enumerate(schedules):
            assignment = np.concatenate([rng.permutation(4) for _ in range(6)]) if draw else labels
            schedule["labels"][subject] = CLASSES[assignment].tolist()
        participants.append({
            "id": subject, "tiers": "tiers.nii.gz", "hemispheres": "hemispheres.nii.gz",
            "trials": f"{subject}/trials.tsv", "betas": f"{subject}/betas.nii.gz",
            "participant_qc_pass": True, "all_24_betas_usable": True, "tier_qc": [True, True, True],
        })
    manifest = {
        "h1_mode": "fixed_centers",
        "participants": participants,
        "anatomy": {"minimum_voxels": 1, "minimum_coverage": 1, "thresholds_finalized": True},
        "qc_documentation": "Multi-participant synthetic fixture only.",
        "randomization": {
            "mode": "exact_joint", "assignment_verified": True,
            "documentation": "Four synthetic joint schedules with declared exact weights.",
            "schedules": schedules,
        },
    }
    with (root / "manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2)


if __name__ == "__main__":
    main()
