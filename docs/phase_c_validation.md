# Phase C implementation and validation

## C1. Trace the preregistration to the pipeline

The [study input templates](../README.md#inputs-and-execution) start downstream of MEMRI2 preprocessing. Keep input provenance, run and tier eligibility, and assignment-law evidence in the analysis records before confirmatory decoding.

| Draft rule | Repository implementation and checks |
| --- | --- |
| A2 and B3. Native, optimally combined and ICA-denoised 4D tedana output before filtering and smoothing. Verify derivative provenance, retained-volume alignment, frame-time reference and six motion columns. | [LSS template](../lss.example.json) and [LSS runner](../lss.py). The study profile checks documented intake confirmation, the native BOLD and mask grid, given timing and aligned confounds. Actual provenance and event-to-volume alignment are confirmed from records at E1 and E2. |
| B2 and B3. Power FD greater than 0.50 mm flags a volume. More than 20% fails run QC. Fit 24 category-blind Glover LSS models with 0.008 Hz cosine drift, AR(1), motion regressors and spike columns on the retained time grid. | [Motion QC](../qc_motion.py), [LSS runner](../lss.py), and [primary LSS checks](../tests/test_primary_lss.py). Rank, positive nominal residual degrees of freedom, condition number and finite betas gate completion. Input or fit failure prevents a complete beta series. Enter failed participant QC in the analysis manifest and log the reason. |
| B4. Generate native tier and hemisphere masks and validate registration before decoding. | [Atlas template](../atlas.example.json), [atlas runner](../atlas_native.py) and [server instructions](server_pipeline.md). The runner composes template-to-T1 and T1-to-BOLD transforms, applies the gray-matter restriction, labels eligible probabilities, and writes overlays, mask counts and registration QC records. The analyst records the visual QC decision per tier. The [atlas tests](../tests/test_atlas_native.py) mock FSL and FreeSurfer. |
| B4. Apply the 4.8 mm native-affine sphere, within-tier 17-voxel and 70% coverage minima, and a valid center in each hemisphere. Run strict and cross-tier variants separately. | [Analysis manifest](../manifest.example.json), [decoder](../mvpa.py), and [anatomy checks](../tests/test_b4_coverage.py). Strict uses 25 voxels and 80% coverage. Cross-tier uses features from registration-QC-passing tiers. Tiers that fail their eligibility checks are excluded from the corresponding output. |
| B5. Use all six complete blocks with nested leave-one-block-out and common observed and reassigned fold indices. | [Trial parser and decoder](../mvpa.py) and [fold checks](../tests/test_b5_folds.py). The parser rejects malformed schedules. Exclude runs that cannot supply the required folds during input QC. Primary scores describe within-run decoding. |
| B1, B6 and B6a. Use verified within-block assignment, 10,000 draws at seed 2026 for the study Monte Carlo path, fixed H1 centers, H2 joint spatial correction, H2A common-center contrasts and the five-test Holm family. | [Manifest and reporting options](../README.md#statistical-implementation-and-outputs), [decoder and group summaries](../mvpa.py) and [inference checks](../tests/test_b6.py). The manifest gates inference on assignment and QC documentation. Unavailable results retain the preregistered missingness and Holm handling. |

The study handoff and production verification follow E1–E3. The study-level timing and description records under A1 and A3 are tracked independently of synthetic validation.

## C2. Synthetic validation

Earlier checks are recorded in the [group inference validation notes](group_inference_validation.md). The current check uses the full 29-file tree fetched at commit `027c5df85ac3706d2f0cd4d3ad1787fbd769a0cd` in a fresh working directory. Every tracked file was verified against its Git blob hash. Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.8.0, Nilearn 0.12.1, and nibabel 5.5.0 were used.

- All 28 unit tests passed. The suite covers motion QC, the primary GLM and failure gates, atlas command wiring, label and coverage rules, shared folds, missing fits, assignment handling, H1, H2, H2A and Holm adjustment. Both shell launchers passed Bash syntax validation.
- The one-participant fixture ran through trial beta estimation, exact inference, and separate observed cross-tier and strict outputs. The 24 event onsets and labels matched the design and classification volume order. Exact inference wrote five accuracy maps and four spatially corrected p-value maps. A prepared participant job followed by resume reproduced the serial anatomy, participant and group JSON and native maps. Both result trees were 60,097 bytes. A second resume run processed a missing participant and reproduced the serial participant and group results. A resume attempt with a changed variant was rejected. The cross-tier and strict observed output trees were 58,436 and 54,891 bytes respectively.
- The 16-participant exact group fixture passed its verifier in 3.3 minutes using four workers. It checked the fixed-center failure, conditional valid-draw diagnostic, H2A contrasts, unresolved H2 presence, the minimum participant count and the five-test Holm family. The result tree occupied 873,407 bytes.
- The [native-grid fixture](../examples/check_native_beta.py) used an 80 × 80 × 60 grid at 2.4 mm with 2,058 labeled voxels. Primary had 550 valid centers per tier and all three tiers passed. Cross-tier had 590 core, 630 belt, and 590 parabelt centers and all three tiers passed. Strict had 250 valid centers per tier and each tier failed 80% coverage. All 10,000 generated schedules preserved the four classes per block.
- On that grid, six bilateral 33-feature centers across the three tiers ran the five decoding tasks on the observed schedule and eight sampled reassignments in 71.49 seconds under a single-thread limit. The synthetic input masks and betas occupied 385,731 bytes compressed. The capped solver run and tiny exact fixture provide separate evidence for decoder workload and output storage. Study-scale runtime and storage measurements remain open.

Run from the repository root in a configured Python environment.

```bash
python -m unittest discover -s tests -q
bash -n server_pipeline.sh batch_atlas_to_t1.sh
python examples/make_synthetic_data.py demo
bash server_pipeline.sh lss demo/lss.json demo/betas
bash server_pipeline.sh inference demo/manifest.json demo/serial
bash server_pipeline.sh inference demo/manifest.json demo/staged --prepare
bash server_pipeline.sh inference demo/manifest.json demo/staged --participant toy
bash server_pipeline.sh inference demo/manifest.json demo/staged --resume
bash server_pipeline.sh observed demo/manifest.json demo/cross-tier --variant cross-tier
bash server_pipeline.sh observed demo/manifest.json demo/strict --variant strict
python examples/check_native_beta.py
python examples/make_group_fixture.py group-demo
python mvpa.py group-demo/manifest.json group-demo/results --phase inference --jobs 4
python examples/check_group_inference.py group-demo group-demo/results
```

After release, check actual timing and provenance, atlas and registration QC, eligibility, FSL/FreeSurfer and MATLAB execution, and full-scale decoding throughput, storage and resume behavior under E1–E3.

## C3. Beta checkpoint

The synthetic-tested checkpoint is `v0.1.0-beta.1`. The analysis code and study templates are the verified [pipeline snapshot](https://github.com/LoganRock/fmri-mvpa/commit/027c5df85ac3706d2f0cd4d3ad1787fbd769a0cd). The matching version entry is in [preregistration draft 4.3.16](https://chatgpt.com/library?file_id=libfile_96baa1d7fed48191be23e05fed1c4de1&account_id=personal). The added native-grid fixture and this record accompany the checkpoint.
