"""Generate the tiny synthetic BOLD dataset used in the README smoke test."""

import argparse
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lss import lss_design
from mvpa import CLASSES, dump, image_like


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    base = parser.parse_args().output
    base.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(17)
    affine = np.diag([2.4, 2.4, 2.4, 1.])
    shape = (9, 2, 2)
    ref = nib.Nifti1Image(np.zeros(shape), affine)
    voxels = [(0, 0, 0), (4, 0, 0), (8, 0, 0)]
    tiers = np.zeros(shape, np.uint8)
    hemispheres = np.zeros(shape, np.uint8)
    for tier, voxel in enumerate(voxels, 1):
        tiers[voxel] = tier
        hemispheres[voxel] = 1 + tier % 2
    mask = (tiers > 0).astype(np.uint8)
    for name, array in [('tiers', tiers), ('hemispheres', hemispheres), ('mask', mask)]:
        nib.save(image_like(array, ref), base / f'{name}.nii.gz')
    labels = np.array([rng.permutation(4) for _ in range(6)]).ravel()
    labels[0:4] = np.arange(4)
    n_frames = 295
    events = pd.DataFrame({'onset': 3 + 12 * np.arange(24), 'duration': 8,
                           'block': np.repeat(np.arange(6), 4), 'category': np.array(CLASSES)[labels]})
    events.to_csv(base / 'trials.tsv', sep='\t', index=False)
    time = np.arange(n_frames, dtype=float)
    empty = pd.DataFrame(index=range(n_frames))
    signals = np.stack([lss_design(events, time, empty, empty, 'glover', i)['target']
                        for i in range(24)])
    bold = rng.normal(0, .03, (*shape, n_frames))
    for i, voxel in enumerate(voxels):
        bold[voxel] += 100 + (labels * (i + 1) + 1) @ signals
    image = image_like(bold.astype(np.float32), ref)
    image.header.set_xyzt_units('mm', 'sec')
    nib.save(image, base / 'bold.nii.gz')
    glm = {'bold': 'bold.nii.gz', 'mask': 'mask.nii.gz', 'trials': 'trials.tsv',
           'hrf': 'glover', 'frame_time_reference_seconds': 0, 'drift': 'cosine_0.008',
           'confound_columns': [], 'spike_volumes': [10]}
    dump(base / 'lss.json', glm)
    schedules = []
    for i, mass in enumerate([.4, .25, .35]):
        assigned = labels.reshape(6, 4).copy()
        if i:
            assigned[i] = np.roll(assigned[i], i)
        schedules.append({'probability': mass, 'labels': {'toy': np.array(CLASSES)[assigned.ravel()].tolist()}})
    manifest = {'participants': [{'id':'toy', 'tiers':'tiers.nii.gz', 'hemispheres':'hemispheres.nii.gz',
                                  'trials':'trials.tsv', 'betas':'betas/betas.nii.gz',
                                  'participant_qc_pass':True, 'all_24_betas_usable':True,
                                  'tier_qc':[True, True, True]}],
                'anatomy':{'minimum_voxels':1,'minimum_coverage':1,'thresholds_finalized':True},
                'qc_documentation':'Synthetic fixture.',
                'randomization':{'mode':'exact_joint','assignment_verified':True,
                                 'documentation':'A synthetic three-schedule assignment design.',
                                 'schedules':schedules}}
    dump(base / 'manifest.json', manifest)


if __name__ == "__main__":
    main()
