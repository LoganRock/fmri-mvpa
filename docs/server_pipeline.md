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
- All 16 left/right probability maps listed in the example. Enter their value scale (1 or 100), the agreed threshold as a fraction, and the numerical tie tolerance on the 0–1 scale. The null values in the template require project-specific decisions.
- A native T1-weighted image and a cortical gray-matter image aligned to it. FreeSurfer MGZ and supported NIfTI inputs are converted with `mri_convert`. Use a binary mask or list the exact integer gray-matter labels in `gray_matter_labels`.
- A three-dimensional BOLD reference on the same grid as the native denoised four-dimensional BOLD run. Use the functional reference appropriate to the preprocessing and distortion-correction state of that run.

The FSL route estimates the native-T1-to-template nonlinear transform with FLIRT and FNIRT, reverses it with `invwarp`, and composes it with the inverse of a six-degree-of-freedom FLIRT BOLD-to-T1 registration. It saves the composed atlas-to-BOLD warp and applies it once per probability map with trilinear interpolation. The gray-matter mask is transferred from T1 with nearest-neighbor interpolation. Voxels in gray matter are assigned to the eligible parcel with the highest probability. Ties within tolerance across distinct tier/hemisphere pairs remain unassigned. This is an FSL adaptation of the reverse-normalization approach in draft 4.3.3. The preregistration still needs to confirm the exact B4 settings and registration procedure. [FSL nonlinear registration guide](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/fnirt/user_guide.html) · [FreeSurfer mri_convert](https://surfer.nmr.mgh.harvard.edu/fswiki/mri_convert)

## 2. Run from LXTerminal or SSH

Run the atlas stage separately for each participant. Output directories must be new. Inspect `registration.log` if a command fails.

```bash
bash server_pipeline.sh atlas config/sub-01.atlas.json results/sub-01/atlas
bash server_pipeline.sh freeview results/sub-01/atlas
```

The atlas stage writes `tiers.nii.gz`, `hemispheres.nii.gz`, the transforms, warped parcel maps, the native BOLD reference, and T1 and gray-matter overlays. `atlas_qc.json` records counts, voxel volume, and input settings. Inspect the T1-to-template alignment as well as the atlas and structural overlays on the native BOLD reference. Review the auditory landmarks and coverage specified in the preregistration. Enter the actual decisions as `tier_qc` flags in the analysis manifest. The atlas stage leaves the review status pending. On a headless server, open the exported overlays in Freeview on a workstation with a graphical session. [Freeview command-line guide](https://surfer.nmr.mgh.harvard.edu/fswiki/FreeviewGuide/FreeviewReference/FreeviewCommandLineOptions)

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
