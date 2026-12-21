# Auditory fMRI searchlight MVPA

**Synthetic-tested beta (v0.1.0-beta.1)**

Python implementation of the preregistered analysis in Sections 18–24. The input is one native functional run or one 24-volume trial-beta series per participant. The project includes trial-level LSS, observed decoding, and group inference. It starts downstream of MEMRI2/tedana preprocessing. The project will receive the Jülich atlas and generate participant-specific atlas-to-native-BOLD transforms and ROI masks. The server atlas stage generates those masks for the analysis.

The [Phase C validation record](docs/phase_c_validation.md) links the tested revision to its configurations, checks, and remaining study-data verification.

The numbered Word drafts are in the [preregistration archive](docs/preregistration/README.md).

Logan Rock, the lead analyst, made the final analysis decisions. Logan Rock and Dr. Jordan Poppenk jointly developed the formal analysis plan and research questions. OpenAI’s ChatGPT and Codex assisted with drafting, documentation, code and synthetic validation (OpenAI, 2026a, 2026b). The disclosure describes the scope of that assistance. [AI use and references](docs/ai_use.md)

## Setup

Use Python 3.11 or newer with compatible dependency wheels. Python 3.13 was used for the Apple Silicon smoke test. From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Copy `lss.example.json` and `manifest.example.json` to study-specific configurations. Paths are relative to their respective JSON file, or can be absolute.

## Linux server and MATLAB

Use the [lab quick start](docs/lab_quickstart.md) for setup, the combined analysis command, and the rationale for each software dependency.

Use the [server pipeline guide](docs/server_pipeline.md) for FreeSurfer/FSL atlas registration, Freeview QC, and running the existing analysis stages from LXTerminal or MATLAB.

## Try the synthetic example

Run these commands from the repository root after installing the dependencies:

```bash
python examples/make_synthetic_data.py demo
python lss.py demo/lss.json demo/betas
python mvpa.py demo/manifest.json demo/results --phase inference
```

The example exercises the GLM, all five searchlight maps and exact spatial inference with three weighted schedules. It uses one synthetic participant and deliberately tiny masks. Expect five accuracy maps and four corrected p-value maps in `demo/results/toy/`. The group tests report insufficient eligible participants. Study prerequisites and thresholds are described below.

### Try the group inference fixture

```bash
python examples/make_group_fixture.py group-demo
python mvpa.py group-demo/manifest.json group-demo/results --phase inference --jobs 4
python examples/check_group_inference.py group-demo group-demo/results
```

The fixture generates independent beta series for 16 synthetic participants. The verifier checks group p-values, fixed-center failures, H2A contrasts, the minimum participant count and Holm correction. See the [group inference validation record](docs/group_inference_validation.md).

## Inputs and execution

### 1. Review anatomy and upstream QC

Apply the [B2 QC rules](docs/b2_quality_control.md) before decoding. The motion helper records flagged frames and whether the run passes the 20% cap. Use the timing, tedana, and registration evidence to set participant and tier QC separately.

The server atlas stage registers the supplied Jülich atlas to each participant’s native BOLD grid and writes 3D NIfTI masks with spatial units in mm. Review its alignment overlays before marking a tier as passing registration QC. The categorical tier image must use 0 for excluded/background, 1 for core, 2 for belt and 3 for parabelt. A separate image on the same grid uses 1 for left and 2 for right at every labeled tier voxel. The intended bilateral definitions are core (Te1.0, Te1.1), lateral belt (Te1.2, Te2.1, Te2.2) and parabelt (Te3, STS1, TPJ). TeI is excluded. Study mask settings follow the [B4 atlas protocol](docs/server_pipeline.md). Verify the delivered release, matching template and all 16 maps at intake. Use `atlas_qc_notes` for uncertain or excluded voxels and registration findings. Check participant-level QC separately and enter the three tier-specific QC decisions in core/belt/parabelt order.

```bash
python mvpa.py manifest.json results/anatomy --phase anatomy
```

Anatomy mode reads the masks and reports tier and hemisphere coverage, voxel counts, physical volumes and neighborhood truncation without requiring beta images or trial labels. The primary cutoffs are at least 17 within-tier feature voxels per center and 70% tier coverage. The study manifest also requires at least one valid center per hemisphere in every variant. Voxel distances are computed directly in native affine coordinates, with a 4.8 mm inclusive radius and a 0.00001 mm tolerance for rounding. This gives 33 lattice voxels on an unmasked 2.4 mm isotropic grid. The implementation uses Nilearn for native beta masking and SciPy for neighborhood membership. The denominator for tier coverage is the number of assigned anatomical voxels.

### 2. Estimate the 24 trial betas

Prepare one tab-separated trial table in acquisition order with columns `onset` (seconds relative to the first retained BOLD volume), `duration`, `block` (integer), and `category`. The category spellings are `forest`, `underwater`, `office`, and `pink_noise`. Use six contiguous blocks, each with one of each class, 8-second on-periods, and 12 seconds between trial onsets. The same table defines the beta volume order. At intake, confirm trial timing and completeness, event alignment, and any leading or trailing volumes using the task and scanner records. Record and exclude a run that cannot supply the planned folds. Set its input QC status in the manifest before decoding.

For the `memri2_primary` profile, provide the unsmoothed native tedana-denoised BOLD, the binary native-grid GLM mask, the timed trial table, and a confounds TSV with one row per retained BOLD frame. At release, verify that the BOLD is from before temporal filtering, nuisance regression, censoring, and whitening. Set `intake.verified` only after documenting the derivative and the within-TR frame-time reference, then enter that reference in `frame_time_reference_seconds`. The example leaves intake unverified and the frame reference unset.

Map `motion_columns` to the three translations in millimetres followed by the three rotations. Set `rotation_units` to `radians` or `degrees`. The profile derives first differences and flags spikes using the B2 motion gate. Set `verified_power_fd_column` only for a verified, aligned Power FD column. Otherwise the profile recomputes FD. The primary model uses Glover, 0.008 Hz cosine drift, AR(1), and one spike per flagged volume on the retained 1-second time grid. The profile requires a full-rank design, positive nominal residual degrees of freedom, scaled condition number at most 1,000, and finite target betas throughout the GLM mask. Any unusable trial leaves the run without a complete beta series. See [draft 4.3.10](docs/preregistration/Preregistration_rough_draft_4.3.10.docx) and [B2 QC](docs/b2_quality_control.md).

Older synthetic and exploratory configurations can still supply `confound_columns` and `spike_volumes` explicitly. A previously filtered input is outside the primary profile. The synthetic B3 check uses a planted beta, tests a clean run and exactly 20% scattered and clustered flagged frames, and verifies that missing intake confirmation, prior filtering, misaligned confounds, excessive motion, deficient rank, and severe collinearity prevent beta output. Run it with `python -m unittest discover -s tests -p 'test_primary_lss.py' -v`.

```bash
python lss.py sub-01.lss.json lss/sub-01
```

Each Nilearn `FirstLevelModel` returns one target effect-size image. The script stacks the images into `betas.nii.gz` in event order and writes the design matrices and `design_qc.json`. If supplying externally generated beta maps, confirm the same category-blind estimation and ordering. [Nilearn first-level GLM documentation](https://nilearn.github.io/stable/glm/first_level_model.html)

### 3. Decode and run inference

Set `all_24_betas_usable` once the GLM QC is complete. The participant manifest may include excluded participants with failed QC flags and an `exclusion_reason`. Inputs for those participants are skipped. Malformed or inconsistent inputs with passing QC flags stop the run and identify the failed input.

```bash
python mvpa.py manifest.json results/observed --phase observed --jobs 4
python mvpa.py manifest.json results/primary --phase inference --jobs 4
```

Use observed mode for development and pipeline validation. Fix the remaining protocol decisions before inspecting study decoding or interpreting confirmatory results. Inference mode requires documented QC, finalized anatomical thresholds, and an explicit randomization configuration. The study template records the approved primary thresholds. Set its inference gate only after completing decoding-blind verification of the supplied atlas and anatomy QC. The study team confirmed six four-trial blocks, one trial per class per block, a probability of 1/24 for each order, and independent draws across blocks and participants. The template selects the matching uniform-independent mode. The study template records the confirmed assignment and sharp-null sign-off. Current-sound inference assumes no category-specific carryover into later trial estimates. Keep the final GLM and nuisance regressors category-blind so the same betas can be used for every assignment. Study inference still requires verification of the GLM input provenance and documented anatomical QC. [Draft 4.3.7](docs/preregistration/Preregistration_rough_draft_4.3.7.docx) records these conditions. The code accepts three ways to provide a verified assignment law:

| `randomization.mode` | Required details |
| --- | --- |
| `independent_uniform_within_block` | Use only if the original assignment was uniform across all 24 orders and independent across blocks and participants. Generates 10,000 joint draws with PCG64 and seed 2026. |
| `exact_joint` | Provide `schedules`, an array of objects each containing `probability` and `labels`. Each labels object maps participant IDs to 24 category strings in acquisition order. Probabilities must be positive and sum to one. Include the observed schedule. Masses are combined if distinct schedules coincide after QC exclusions. |
| `external_monte_carlo` | Provide `draws` as a path to an NPZ file containing `participant_ids` (Unicode strings) and `assignments` (a 10,000 × participants × 24 integer array). Codes 0–3 follow the category order above. Document the generator and version in `generator`, set `seed` to 2026, and use IID draws with replacement from the original joint assignment law. The code validates shape and complete blocks. The generating workflow supplies the design constraints and any dependence. |

Set `assignment_verified` to true only after documenting the actual assignment process, sharp null, and why the experiment permits the reassignment. `documentation` stores that rationale. If the reassignment tests are unavailable and that determination is documented, select `mode: "unavailable"` to compute H2A with the fixed five-test Holm family and leave H1 and H2 unavailable. Monte Carlo duplicates, including matches to the observed schedule, retain their weights and use `(1 + exceedances) / (1 + draws)`. Exact enumeration uses probability mass in the upper tail.

### 4. Run the sensitivity variants

Use separate outputs with `--variant cross-tier` (features can come from the combined, registration-QC-passing auditory mask) and `--variant strict` (within-tier features, at least 25 voxels and 80% coverage). Choose `--phase anatomy` first to assess feasibility and `observed` or `inference` for the corresponding sensitivity results. All variants require bilateral valid centers in the study manifest. Cross-tier features are limited to tiers that passed registration QC.

## Statistical implementation and outputs

For the B6 changes, see the [inference and reporting notes](docs/b6_follow_up.md).
Use `h1_mode: "fixed_centers"` for primary H1, as specified in [preregistration draft 4.3.5](docs/preregistration/Preregistration_rough_draft_4.3.5.docx). The study template sets it explicitly. Fix eligible participants and anatomical searchlight centers for each tier before decoding. Any unresolved required score makes confirmatory H1 unavailable for that tier. Use `valid_draws` only for diagnostic comparisons. Diagnostic H1 p-values stay outside confirmatory Holm in both complete and conditional valid-draw analyses. Manifests with an omitted or `unselected` mode leave H1 inference unavailable.

| Outcome | Computation and output |
| --- | --- |
| RQ1 | One native NIfTI map of four-class balanced accuracy from 24 pooled outer-fold predictions. Six outer held-out blocks and five inner held-out blocks per outer fold, without an added temporal buffer. Outer training has 20 trials (five per class) and inner training has 16 (four per class). Scaling and L2 logistic fits are training-only. The inner score averages balanced accuracy over all five valid splits and takes the smaller C on ties. |
| RQ2 | Four OvR native NIfTI maps from the same folds and grid. Training class weights are balanced. Observed predictions, trial labels, selected C and voxel coordinates are in `heldout.npz`. Fold diagnostics include confusion matrices, prediction frequencies, balanced accuracy, sensitivity and specificity per tier and task. |
| H1 | Regional means over the fixed, anatomically eligible unthresholded centers. Every assignment uses the same centers and participant sets. A missing required score makes the tier test unavailable. |
| H2 | Separate joint maximum-statistic reference for each participant across usable centers and all four OvR classes under the same assignment. A failed center is missing and other class-specific centers can still contribute. An incomplete null draw uses 1.0 as the upper bound on its joint maximum and retains its original weight. Corrected NIfTI maps and tier summaries report the results and use all eligible centers as the percentage denominator. Group presence reports exact counts and bounds against the full eligible denominator with a flag for the 15-participant minimum. Missing observed scores can make presence unresolved. |
| H2A | Common usable centers across all four classes within each participant/tier. Pink minus the three-class natural mean in core and the reverse in parabelt. One-sided one-sample t-tests, a two-sided 95% interval, contrast SD and sensitivity diagnostics for skew or influential participants. A constant contrast sample has an undefined t-test. |
| Multiplicity | One Holm correction over the three H1 and two H2A p-values. Unavailable tests contribute 1 to the adjustment and retain a missing reported p-value. H1 requires at least one significant tier. Full H2A support requires both significant contrasts. Group confirmatory tests require 15 eligible participants. |

The observed and reassigned analyses use identical block splits for all tasks. Report held-out-block scores as within-run decoding because the trial estimates share a continuous run. See [draft 4.3.12](docs/preregistration/Preregistration_rough_draft_4.3.12.docx).

If a fit fails to converge or has nonfinite coefficients, one retry uses 5,000 iterations. An inner C must finish all five splits and an unresolved outer fit leaves the center score missing. Cached null fits reuse only predictions from identical training data, training labels and hyperparameters within a center. The center summaries show fit and coverage counts. Unavailable NIfTI values are stored as NaN. `group.json` summarizes inference and tier retention. `run.json` records configurations, input hashes and versions. A `COMPLETE` file marks a finished run.

The full 10,000-draw searchlight is computationally intensive even with caching. Measure throughput on observed inputs and arrange compute before full inference. `--jobs` parallelizes participants. For cluster jobs, prepare once using the identical phase, variant and manifest across workers:

```bash
python mvpa.py manifest.json results/primary --phase inference --prepare
python mvpa.py manifest.json results/primary --phase inference --participant sub-01
python mvpa.py manifest.json results/primary --phase inference --summarize
```

Run one worker per scheduled participant, or use `--resume --jobs 4` to process outstanding participants and summarize. A completed participant is published as an atomic directory and reused. Restarting during a participant begins that participant again. Use separate output directories for separate runs or settings.

The single-run design tests held-out blocks within that run. Before confirmatory use, verify the timing, preprocessing and motion/denoising/registration QC, atlas construction, censor handling, GLM thresholds and actual stimulus-assignment process. These study-specific decisions cannot be inferred from the draft alone.

## Read and export results

Create an APA 7-style HTML report from a completed observed or inference result
directory. The analysis can finish on a server without a graphical session.

```bash
bash server_pipeline.sh report results/primary reports/primary
```

Open `reports/primary/index.html`. The report includes four-class and
one-versus-rest confusion matrices, RQ2 box plots by tier and sound, paired
box plots for the two H2A contrasts, regional test statistics, H2 presence
counts and bounds, and CSV exports. Confusion matrices weight participants
equally within each tier and task. RQ2 box plots use participant means over
shared centers for the four one-versus-rest scores. N labels identify the
participants contributing to each panel. Keep the report directory together
to retain its linked figures and exports.

For group-space maps of the Holm results from a fixed-center H1 inference run,
supply a verified [atlas configuration](atlas.example.json). Reporting uses its
template and probability maps to make display labels on the exact group grid.
The subject-specific paths in that configuration are unnecessary for this stage.

```bash
bash server_pipeline.sh report results/primary reports/primary-with-maps \
  --group-atlas config/verified_atlas.json
```

If categorical group tier labels already exist, use `--group-template
TEMPLATE.nii.gz --group-tiers TIERS.nii.gz --group-space "exact template version"`.
Both images must share the same millimetre grid. Labels 1, 2 and 3 represent
core, lateral belt and parabelt, respectively, with 0 outside the atlas.

The H1 and H2A PNG and NIfTI maps display one Holm-adjusted p value for each
regional test. The display masks illustrate where the tested tiers sit in
group space. Participant registration, coverage, and the tested participant
sets remain in the native-space analysis records. H2 spatial correction
uses a different, within-participant maximum-statistic family. Reports give
its group presence counts and bounds separately. Use a new report directory
for each analysis variant.
