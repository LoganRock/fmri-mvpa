# B2 quality-control rules

Apply these checks without inspecting decoding outcomes. Record the participant, failed rule, measured value when available, whether failure affects the run or a tier, and the source of the evidence. Recover missing required inputs from verified acquisition or preprocessing records before exclusion.

## Motion

Use Power FD from the six rigid-body realignment parameters. Rotation differences are scaled using a 50 mm radius. Verify that a supplied FD column uses this definition and is aligned to the retained BOLD volumes. If a supplied column cannot be verified, recompute FD using aligned motion parameters. An undefined first-frame difference is treated as zero.

Flag volumes with **FD > 0.50 mm**. Fail the run if **more than 20%** of the volumes are flagged, using all volumes after protocol-specified dummy-volume removal and before motion censoring as the denominator. Exactly 20% passes. Missing or invalid aligned motion inputs fail the check if they cannot be recovered. B3 determines how flagged frames enter the GLM. The 20% decision is study-specific. [Power et al. (2012)](https://doi.org/10.1016/j.neuroimage.2011.10.018) · [Siegel et al. (2014)](https://doi.org/10.1002/hbm.22307)

Run one of these commands with the actual retained BOLD volume count and column names:

```bash
python qc_motion.py motion.tsv --n-frames 295 --fd-column framewise_displacement > motion_qc.json
python qc_motion.py motion.tsv --n-frames 295 \
  --translation-columns trans_x trans_y trans_z \
  --rotation-columns rot_x rot_y rot_z --rotation-units radians > motion_qc.json
```

The count 295 is an example, not a study requirement. The script exits with status 1 for a failed check and records the reason in JSON. Flagged indices are zero-based on the retained frame grid. Enter the verified run QC outcome in the manifest's existing `participant_qc_pass` and `exclusion_reason` fields. Motion passing is one part of run eligibility.

## Other evidence and exclusions

| Check | Decision |
| --- | --- |
| Event timing | Require 24 correctly timed trials in six complete blocks, one trial per category per block, and verified event-to-volume alignment. Unrecoverable missing trials, truncated stimuli, and unresolved timing mismatches make the run ineligible. |
| Denoising | Require the verified native-space tedana-denoised derivative and a completed report or component table with at least one accepted BOLD-like component. Failed denoising or unverifiable provenance makes the run ineligible. Record component counts and percentage variance descriptively. |
| Registration and dropout | Inspect laterality and the T1/BOLD and atlas overlays in at least two views around the auditory landmarks. Global misalignment or a left–right reversal fails atlas-dependent analyses for the participant. Local misalignment or dropout fails the affected tier only when the other tiers pass. Record the three tier decisions in `tier_qc`. Numeric neighborhood and coverage rules are tracked under B4. |
| Trial estimates | Require all 24 usable LSS betas, finite within the GLM mask and meeting the B3 design and fit criteria. A flagged frame alone does not invalidate a trial. A missing or unusable beta makes the run ineligible for primary decoding. |
| Group inference | Keep the 15-participant minimum for confirmatory group tests. |

The motion helper passed three synthetic tests and CLI checks for exact cutoff boundaries, Power FD and degree conversion, invalid FD, and mismatched frame counts. tedana and registration checks require the delivered evidence at intake. The helper does not change the GLM or set study QC flags automatically.
