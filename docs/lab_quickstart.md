# Run the study analysis on the lab server

Copy the repository release archive to the lab server and extract it. Keep study inputs, local JSON files and outputs in project storage. The launcher uses local files throughout, so the server needs no GitHub access. The lab’s FSL and FreeSurfer modules provide registration tools.

## 1. Set up the Python environment

From the extracted repository directory, load the lab modules and use Python 3.11 or newer.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export MVPA_PYTHON="$PWD/.venv/bin/python"
bash server_pipeline.sh preflight
```

For a server without package-index access, arrange a wheelhouse built for the server’s Python version, architecture and Linux platform. Transfer it alongside the code and install with `python -m pip install --no-index --find-links /path/to/wheelhouse -r requirements.txt`. The source archive contains the analysis code and examples.

## 2. Prepare native masks and review registration

Copy `atlas.example.json` for each participant. Fill in the confirmed Jülich-Brain v3.0 template, probability maps, scale, native structural inputs and distortion-matched functional inputs. See the [registration configuration and QC guide](server_pipeline.md#1-prepare-the-server-and-inputs).

```bash
bash server_pipeline.sh atlas /study/config/sub-01.atlas.json /study/work/sub-01/atlas
bash server_pipeline.sh freeview /study/work/sub-01/atlas
bash server_pipeline.sh glm-mask /study/work/sub-01/atlas /study/work/sub-01/glm-mask.nii.gz
```

Review the overlays and record the registration QC decision for each tier. Freeview can run on a workstation with access to a copy of the overlays. The GLM mask command uses Nilearn to binarize the union of assigned tier voxels on the native grid. Tier eligibility is recorded separately in the analysis manifest. The optional batch pilot uses the atlas bundled with FSL. Its documentation appears in the detailed guide.

## 3. Fit the 24 trial betas

Copy `lss.example.json` for each participant and enter the approved intake provenance, retained-volume timing, motion columns, and generated GLM mask. Use the same trial table for LSS and the analysis manifest.

```bash
bash server_pipeline.sh lss /study/config/sub-01.lss.json /study/work/sub-01/lss
```

Review motion and design QC. Enter the atlas tier label image, hemisphere image, trials and beta image paths, and each participant’s QC flags in a copy of `manifest.example.json`. Record failed participants and tiers with their reasons. Enter the QC documentation before inference.

## 4. Run the analysis and open the report

An observed run is the default. It provides a practical first check of coverage, decoding output and storage on the server.

```bash
bash server_pipeline.sh study /study/config/manifest.json /study/work/observed --jobs 4
```

After study intake and QC, use the verified group atlas configuration for Holm maps and request inference explicitly.

```bash
bash server_pipeline.sh study /study/config/manifest.json /study/work/primary \
  --phase inference --group-atlas /study/config/group_atlas.json --jobs 4
```

The workflow writes `anatomy/`, `results/`, and `report/` under the requested output. Open `report/index.html`. To resume an interrupted run, repeat the same command with `--resume`. The original manifest and phase, variant and atlas settings identify the run. One process at a time can use that output directory. For sensitivity analyses, use separate output directories and add `--variant cross-tier` or `--variant strict`. Existing cluster worker commands and the MATLAB launcher remain available. [Detailed server commands](server_pipeline.md)

The full 10,000-draw workload, actual registrations, and server-specific installation are production checks. The synthetic readiness record describes the local integration tests.


## Software used by each stage

| Step | Implementation and reason |
| --- | --- |
| Native atlas registration | FSL fits, composes and applies the spatial transforms. FreeSurfer provides the structural segmentation and converts its image formats. Freeview shows overlays for visual QC. |
| Mask, GLM and image display | Nilearn binarizes the GLM mask, estimates trial-level beta maps, extracts voxel data, and renders the group-space overlays. NiBabel writes the underlying NIfTI maps on the verified grid. |
| Atlas tier assignment | NumPy applies the preregistered winner, tie, missing-parcel and laterality rules together. This keeps each tier label and its QC record consistent with the same thresholds. |
| Searchlight decoding | SciPy finds neighborhoods in native affine coordinates. Scikit-learn handles classification, scaling and grouped folds. The repository coordinates tier-specific features, nested block tuning, pooled held-out predictions and the prespecified fit-failure rules. These requirements extend beyond a standard searchlight call. |
| Randomization and reporting | Python preserves the allowed block assignments and fixed centers, and SciPy handles regional t-tests. The reporting code links the preregistered estimators, unavailable tests, multiplicity families, figures and machine-readable exports. |
| MATLAB | The wrapper launches the same Bash stages and uses the same configurations and files. This keeps both entry points on one tested analysis implementation. |
