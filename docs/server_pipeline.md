# Linux server and MATLAB pipeline

The Linux launcher uses FreeSurfer and FSL for native-space atlas preparation and the existing Python implementation for LSS beta estimates, decoding and inference. MATLAB calls the same launcher. Registration and analysis run without a graphical session. Freeview is a separate visual QC step.

## 1. Prepare the server and inputs

Load the server's FSL and FreeSurfer installations in your shell before starting Python or MATLAB. Use the administrator's module names or initialization scripts. Confirm that the expected executables are on your PATH.

```bash
command -v mri_convert flirt fnirt invwarp convert_xfm convertwarp applywarp
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export MVPA_PYTHON="$PWD/.venv/bin/python"
```

Copy [atlas.example.json](../atlas.example.json) to a participant-specific file. Its paths are relative to the configuration file. Supply:

- The supplied Jülich release, its exact reference template and the compatible FNIRT configuration. The parcel images and T1 template must share a 3D NIfTI grid in millimetres. For parcel images on a different lattice, prepare a compatible reference template and FNIRT configuration in the same template variant before using this runner. Two files named MNI152 can describe different template variants.
- All 16 left/right probability maps listed in the example. At intake, verify the atlas release, exact matching template, map identities and value scale (1 or 100). The study uses an inclusive 0.25 threshold and 0.000001 tie tolerance on the 0–1 scale. Use `null` for a source map only after confirming absence and seeking the matching map. The affected tier is withheld and recorded separately from warped parcels with zero eligible voxels.
- A native T1-weighted image and a cortical gray-matter image aligned to it. FreeSurfer MGZ and supported NIfTI inputs are converted with `mri_convert`. Use a binary mask or list the exact integer gray-matter labels in `gray_matter_labels`.
- A three-dimensional BOLD reference on the same grid as the native denoised four-dimensional BOLD run. Use the functional reference appropriate to the preprocessing and distortion-correction state of that run.

The FSL route estimates the native-T1-to-template nonlinear transform with FLIRT and FNIRT, reverses it with `invwarp`, and composes it with the verified T1-to-BOLD transform. Set `t1_to_bold_transform.kind` to `direct` for a distortion-matched reference and six-degree-of-freedom FLIRT fit, `affine` for a supplied T1-to-BOLD FLIRT matrix, or `relative_warp` for a supplied FSL-format relative displacement field on the BOLD target grid with three components in millimetres. For a supplied transform, enter its path. Document the exact source and target references and how the transform accounts for the analysis BOLD distortion state. Review the overlays per B2. The pipeline applies the composed warp once per probability map with trilinear interpolation and transfers participant-specific FreeSurfer cortical gray matter with nearest-neighbor interpolation. Within gray matter, the highest eligible parcel determines the tier and hemisphere. Cross-label ties within tolerance remain unassigned. See [draft 4.3.11](https://chatgpt.com/library?file_id=libfile_c4957c58b09481918f42f0d51cc4c790&account_id=personal). [FSL nonlinear registration guide](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/fnirt/user_guide.html) · [FreeSurfer mri_convert](https://surfer.nmr.mgh.harvard.edu/fswiki/mri_convert)

## 2. Run from LXTerminal or SSH

Run the atlas stage separately for each participant. Output directories must be new. Inspect `registration.log` if a command fails.

```bash
bash server_pipeline.sh atlas config/sub-01.atlas.json results/sub-01/atlas
bash server_pipeline.sh freeview results/sub-01/atlas
```

The atlas stage writes `tiers.nii.gz`, `hemispheres.nii.gz`, the transforms, warped parcel maps, the native BOLD reference, and T1 and gray-matter overlays. `atlas_qc.json` records counts, voxel volume, and input settings. Inspect the T1-to-template alignment as well as the atlas and structural overlays on the native BOLD reference. Review the auditory landmarks and coverage specified in the preregistration. Enter the actual decisions as `tier_qc` flags in the analysis manifest. The atlas stage leaves the review status pending. On a headless server, open the exported overlays in Freeview on a workstation with a graphical session. [Freeview command-line guide](https://surfer.nmr.mgh.harvard.edu/fswiki/FreeviewGuide/FreeviewReference/FreeviewCommandLineOptions)

### Batch atlas-to-native-T1 pilot

[Download or copy the standalone Bash runner](../batch_atlas_to_t1.sh) to the lab server. It needs Bash and FSL. From the derivatives `proc/` directory or its parent, run it with the MEMRI2 participant numbers you have permission to use. For example, these are placeholder numbers:

```bash
bash ~/batch_atlas_to_t1.sh 001 002 003
```

Set `MEMRI2_PROC_ROOT` once if launching from elsewhere. The runner expects `proc/sub-MEMR2-NNN/anat/sub-MEMR2-NNN_space-orig_desc-preproc_T1w.nii.gz` to be the whole-head native T1. Verify this anatomical handoff for the study. A standalone copy can be run without GitHub access on the lab server.

This pilot uses the FSL-bundled 2 mm Jülich atlas grid and matching MNI152 template. Each participant is processed in sequence with BET, wide-search FLIRT, 2 mm FNIRT, a brain-masked Jacobian check, and inversion onto that participant's native T1 grid. A missing input or failed fit is reported and the batch continues. Each attempt gets its own directory under `~/memri2-atlas-to-t1/sub-MEMR2-NNN/run.*` or `MEMRI2_ATLAS_T1_OUTPUT` if set.

Use the local `freeview_commands.txt` to inspect the affine and nonlinear alignment. `COMPLETE` means the warp and overlays were generated and visual QC is pending. After the overlay passes, retain `atlas_to_t1_warp.nii.gz` for that participant. Use it with probability maps on the matching 2 mm atlas grid and a separate verified T1-to-functional transform when targeting native BOLD. Confirm the supplied study atlas and its exact template at E2 before production use.

The batch runner's Bash syntax and command routing were checked with mock FSL tools. Tests covered ordered execution, missing T1, command failure, a negative Jacobian blocking inversion, grid mismatch, duplicate IDs, and retrying without overwriting an earlier attempt. The single-participant 2 mm pilot was reported successful on the lab server. The batch itself awaits an authorized server run.

### Batch atlas-to-functional pilot

This optional pilot uses the FSL-bundled 2 mm Jülich atlas and four core parcels. Use the participant-specific atlas configuration above for the study’s v3.0 registration.


Use the same runner with a **local** tab-separated file that lists a verified registration image for each target BOLD. Keep participant identifiers, image paths, and results on the lab server. The file has a header and three columns:

```text
participant_id	target_bold	registration_epi
sub-MEMR2-001	/absolute/path/to/native_bold.nii.gz	/absolute/path/to/registration_epi.nii.gz
```

The registration EPI must match the target BOLD's participant, coordinate grid and distortion state. Confirm those facts from the preprocessing record. Supply a 3D reference with tissue contrast or a compatible pre-high-pass 4D series that the runner can average before fitting. For the unrelated NORTAAM test only, a verified TOPUP-corrected, optimally combined pre-filter EPI from the corresponding Ruminate run is a candidate for a TOPUP-corrected target. The production study's inputs remain governed by its own preprocessing handoff.

From the same `proc/` working directory, list participant numbers in the order they should run:

```bash
bash ~/batch_atlas_to_t1.sh --functional-inputs ~/functional_inputs.tsv 001 002
```

The runner checks spatial geometry, generates the atlas-to-T1 warp, fits EPI-to-T1 with FSL `epi_reg`, and inverts that affine. It composes the atlas-to-T1 warp with the T1-to-functional affine and resamples the four pilot core parcels once. The resulting `atlas_to_functional_warp.nii.gz` uses relative FSL displacements. It can also be applied to other probability maps defined on the same 2 mm atlas grid. The bundled atlas XML supplies the volume indices for the core pilot.

Outputs are under `~/memri2-atlas-to-functional/sub-MEMR2-NNN/run.*` by default. Set `MEMRI2_ATLAS_FUNCTIONAL_OUTPUT` to change that location. Review the affine, nonlinear anatomy, EPI-to-T1 and native functional overlays using `freeview_commands.txt`. `COMPLETE` records command completion with visual QC pending. The four unthresholded probability maps are pilot outputs. Final tier masks still depend on the supplied atlas and the B4 rules. The mode uses a distortion-matched reference directly. An original distorted SBRef needs the separate distortion-aware transform chain when the target has been corrected.

The mock integration tests check transform direction and order, parcel index lookup, functional grid mismatch, continuation after a participant fails, and preservation of the atlas-only entry point. The real FSL functional chain awaits verification on the lab server.

Use [lss.example.json](../lss.example.json) for the BOLD run, design inputs, and binary GLM mask. The GLM mask should cover the full intended labeled ROI union. Add the generated masks and beta series to the [analysis manifest](../manifest.example.json), with the participant and tier flags required by the README. Run `anatomy` first to assess searchlight coverage. Run observed decoding separately from confirmatory inference.

```bash
bash server_pipeline.sh anatomy config/manifest.json results/anatomy
bash server_pipeline.sh lss config/sub-01.lss.json results/sub-01/lss
bash server_pipeline.sh observed config/manifest.json results/observed --jobs 4
bash server_pipeline.sh anatomy config/manifest.json results/anatomy-strict --variant strict
bash server_pipeline.sh anatomy config/manifest.json results/anatomy-cross-tier --variant cross-tier
bash server_pipeline.sh inference config/manifest.json results/inference --jobs 4
```

The `anatomy` stage needs the atlas masks and the anatomy QC flags. The observed and inference stages need beta series, trials and the remaining flags. Apply the documented finalization and randomization gates before using `inference` for confirmatory analysis. Existing `--prepare`, `--participant`, `--summarize`, and `--resume` options pass through to the analysis stages.

## 3. Call the same stages from MATLAB on Linux

Start MATLAB from the shell where FSL, FreeSurfer and `MVPA_PYTHON` were set, and add the repository directory to the MATLAB path.

```matlab
addpath('/path/to/fmri-mvpa')
run_mvpa_server('atlas', 'config/sub-01.atlas.json', 'results/sub-01/atlas')
run_mvpa_server('lss', 'config/sub-01.lss.json', 'results/sub-01/lss')
run_mvpa_server('anatomy', 'config/manifest.json', 'results/anatomy-strict', ...
                '--variant', 'strict')
run_mvpa_server('observed', 'config/manifest.json', 'results/observed', ...
                '--jobs', '4')
```

The function quotes file paths, echoes logs, optionally returns command output and raises an error on failure. It supports MATLAB sessions and noninteractive `matlab -batch` calls. For batch runs, use absolute paths or start MATLAB in the project directory. The function invokes the shared shell and Python implementation. [MATLAB system command](https://www.mathworks.com/help/matlab/ref/system.html) · [MATLAB Linux batch mode](https://www.mathworks.com/help/matlab/ref/matlablinux.html)

## Verification

Run the unit tests with `python -m unittest discover -s tests -v`. The atlas integration test uses synthetic NIfTI files and stub external commands to check command routing, transform direction arguments, native-space mask coding and QC output. The terminal launcher was also exercised with the actual GLM and inference code on synthetic data. Production registration, Freeview rendering and MATLAB execution require verification on the project server.
