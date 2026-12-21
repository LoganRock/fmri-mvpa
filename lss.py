"""Fit category-blind least-squares-separate trial effects on a native BOLD run."""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.glm.first_level import FirstLevelModel, compute_regressor
from nilearn.glm.first_level.design_matrix import create_cosine_drift

from mvpa import dump, file_at, image_like, on_grid
from qc_motion import motion_qc, power_fd

TR, DURATION, SPACING, HIGH_PASS = 1.0, 8.0, 12.0, 0.008


def lss_design(events, frame_times, nuisance, drift, hrf, trial):
    indices = np.arange(len(events))
    effects = []
    for name, rows in (("target", indices == trial), ("other_trials", indices != trial)):
        onsets = events.loc[rows, "onset"].to_numpy()
        condition = (onsets, np.full(len(onsets), DURATION), np.ones(len(onsets)))
        regressor, _ = compute_regressor(condition, hrf, frame_times, con_id=name)
        effects.append(regressor[:, 0])
    return pd.concat(
        [pd.DataFrame({"target": effects[0], "other_trials": effects[1]}), nuisance, drift], axis=1
    ).set_axis(frame_times)


def primary_motion_design(spec, base, n_frames):
    """Build six motion regressors, their first differences, and B2 spike indices."""
    columns = spec.get("motion_columns", [])
    if len(columns) != 6 or len(set(columns)) != 6:
        raise ValueError("Specify three translation and three rotation columns, in that order.")
    units = spec.get("rotation_units")
    if units not in ("radians", "degrees"):
        raise ValueError("Document the motion rotations as radians or degrees.")
    table = pd.read_csv(file_at(base, spec["confounds"]), sep="\t")
    if len(table) != n_frames:
        raise ValueError("Motion confounds must have one aligned row per BOLD frame.")
    motion = table[columns].to_numpy(dtype=float, copy=True)
    if not np.isfinite(motion).all():
        raise ValueError("The six motion columns must contain only finite values.")
    if units == "degrees":
        motion[:, 3:] = np.deg2rad(motion[:, 3:])
    fd_column = spec.get("verified_power_fd_column")
    if fd_column:
        report = motion_qc(table[fd_column].to_numpy(dtype=float))
        report["method"] = "verified_power_fd_column"
    else:
        report = motion_qc(power_fd(motion[:, :3], motion[:, 3:]))
        report["method"] = "recomputed_power_fd"
    names = [
        "motion_tx", "motion_ty", "motion_tz", "motion_rx", "motion_ry", "motion_rz",
    ]
    deltas = np.diff(motion, axis=0, prepend=motion[:1])
    nuisance = pd.DataFrame(
        np.column_stack((motion, deltas)),
        columns=names + [f"{name}_diff" for name in names],
    )
    return nuisance, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec = json.loads(args.config.read_text())
    base = args.config.resolve().parent
    profile = spec.get("input_profile")
    if profile not in (None, "memri2_primary"):
        raise ValueError("Unknown LSS input profile.")
    primary = profile == "memri2_primary"
    if primary:
        intake = spec.get("intake", {})
        if (intake.get("verified") is not True or
                intake.get("bold_stage") != "native_tedana_prefilter" or
                not intake.get("documentation", "").strip() or
                spec.get("frame_time_reference_seconds") is None):
            raise ValueError("Verify B3 derivative provenance and document frame timing at intake.")
        if spec["hrf"] != "glover" or spec["drift"] != "cosine_0.008":
            raise ValueError("The primary profile uses Glover HRF and 0.008 Hz cosine drift.")
        if spec.get("confound_columns") or spec.get("spike_volumes"):
            raise ValueError("The primary profile builds confounds and spikes from verified motion inputs.")
    bold = nib.load(file_at(base, spec["bold"]))
    if len(bold.shape) != 4 or bold.header.get_xyzt_units()[0] != "mm":
        raise ValueError("Expected a 4D native BOLD image with spatial units in mm")
    time_unit = bold.header.get_xyzt_units()[1]
    seconds_per_unit = {"sec": 1.0, "msec": 1e-3, "usec": 1e-6}
    if time_unit in seconds_per_unit and not np.isclose(
        bold.header.get_zooms()[3] * seconds_per_unit[time_unit], TR, atol=1e-5, rtol=0
    ):
        raise ValueError("BOLD header TR does not match the preregistered 1 second")
    mask_img = on_grid(file_at(base, spec["mask"]), bold)
    mask = mask_img.get_fdata()
    if mask.ndim != 3 or not np.isin(mask, [0, 1]).all() or not mask.any():
        raise ValueError("Expected a nonempty binary native-space analysis mask")
    if not np.isfinite(bold.get_fdata()[mask == 1]).all():
        raise ValueError("BOLD contains nonfinite data inside the analysis mask")
    events = pd.read_csv(file_at(base, spec["trials"]), sep="\t")
    # Intentionally do not access the category column, including for GLM QC.
    onsets, durations = events["onset"].to_numpy(), events["duration"].to_numpy()
    if len(onsets) != 24 or not np.isfinite(onsets).all() or not np.allclose(durations, DURATION):
        raise ValueError("Expected exactly 24 timed eight-second trials")
    if not np.allclose(np.diff(onsets), SPACING, atol=1e-3, rtol=0):
        raise ValueError("Expected 12 seconds between successive onsets; verify the actual event schedule")
    n_frames = bold.shape[-1]
    reference = float(spec["frame_time_reference_seconds"])
    if not 0 <= reference < TR:
        raise ValueError("Frame-time reference must fall within the 1-second TR")
    frame_times = np.arange(n_frames) * TR + reference
    if onsets[0] < 0 or onsets[-1] + DURATION > n_frames * TR + 1e-3:
        raise ValueError("Stimulus events lie outside the acquired time series")
    hrf = spec["hrf"]
    if hrf not in ("glover", "spm"):
        raise ValueError("Select a single canonical basis: glover or spm")
    drift_model = spec["drift"]
    if drift_model == "cosine_0.008":
        values = create_cosine_drift(HIGH_PASS, frame_times)
        columns = [f"cosine_{i + 1}" for i in range(values.shape[1] - 1)] + ["constant"]
    elif drift_model == "constant_only":
        if not spec.get("filtering_documentation", "").strip():
            raise ValueError("Document the prior-filter handling before selecting constant_only")
        values, columns = np.ones((n_frames, 1)), ["constant"]
    else:
        raise ValueError("Choose the explicitly documented drift implementation")
    drift = pd.DataFrame(values, columns=columns)

    motion_report = None
    if primary:
        nuisance, motion_report = primary_motion_design(spec, base, n_frames)
        spikes = motion_report["flagged_volume_indices"]
        if not motion_report["motion_qc_pass"]:
            args.output.mkdir(parents=True, exist_ok=False)
            dump(args.output / "motion_qc.json", motion_report)
            raise ValueError("B2 run motion limit exceeded; see motion_qc.json.")
    else:
        selected_confounds = spec["confound_columns"]
        nuisance = pd.DataFrame(index=range(n_frames))
        if selected_confounds:
            nuisance = pd.read_csv(file_at(base, spec["confounds"]), sep="\t")[selected_confounds]
            if len(nuisance) != n_frames or not np.isfinite(nuisance.to_numpy(dtype=float)).all():
                raise ValueError("Selected confounds must be finite with one row per BOLD frame")
        spikes = spec["spike_volumes"]
    if len(set(spikes)) != len(spikes) or any(type(i) is not int or not 0 <= i < n_frames for i in spikes):
        raise ValueError("Spike volumes must be unique zero-based BOLD indices")
    for i in spikes:
        name = f"censor_spike_{i}"
        if name in nuisance.columns:
            raise ValueError(f"Confound conflicts with a generated spike column: {name}")
        nuisance[name] = (np.arange(n_frames) == i).astype(float)

    args.output.mkdir(parents=True, exist_ok=False)
    if motion_report is not None:
        dump(args.output / "motion_qc.json", motion_report)
    matrices, diagnostics = [], []
    for trial in range(24):
        design = lss_design(events, frame_times, nuisance, drift, hrf, trial)
        if not design.columns.is_unique:
            raise ValueError("Design column names must be unique")
        x = design.to_numpy()
        rank = int(np.linalg.matrix_rank(x))
        norm = np.linalg.norm(x, axis=0)
        scaled = np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)
        condition = float(np.linalg.cond(scaled))
        diagnostics.append({
            "trial_volume": trial, "onset": float(onsets[trial]), "columns": list(design.columns),
            "rank": rank, "residual_df_nominal": n_frames - rank,
            "scaled_condition_number": condition if np.isfinite(condition) else None,
        })
        matrices.append(design)
    max_condition = 1000 if primary else spec.get("maximum_scaled_condition_number")
    min_df = 1 if primary else spec.get("minimum_residual_df")
    qc = {"settings": spec, "tr_seconds": TR, "designs": diagnostics}
    if primary:
        qc["fit_thresholds"] = {"maximum_scaled_condition_number": max_condition,
                                "minimum_residual_df_nominal": min_df}
    dump(args.output / "design_qc.json", qc)
    if any(d["rank"] != len(d["columns"]) or d["residual_df_nominal"] <= 0 for d in diagnostics):
        raise ValueError("Rank-deficient design or no residual degrees of freedom; see design_qc.json")
    if max_condition is not None and (not np.isfinite(max_condition) or max_condition < 1):
        raise ValueError("maximum_scaled_condition_number must be finite and at least one")
    if min_df is not None and (type(min_df) is not int or min_df < 1):
        raise ValueError("minimum_residual_df must be a positive integer")
    if max_condition is not None and any(d["scaled_condition_number"] > max_condition for d in diagnostics):
        raise ValueError("An LSS design exceeded the configured condition-number threshold")
    if min_df is not None and any(d["residual_df_nominal"] < min_df for d in diagnostics):
        raise ValueError("An LSS design fell below the configured residual-df threshold")
    effects = []
    for i, design in enumerate(matrices):
        design.to_csv(args.output / f"design_{i:02d}.tsv", sep="\t", index_label="frame_time")
        model = FirstLevelModel(t_r=TR, mask_img=mask_img, smoothing_fwhm=None,
                                signal_scaling=False, standardize=False, noise_model="ar1",
                                random_state=2026)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(bold, design_matrices=design)
            effect = model.compute_contrast("target", output_type="effect_size").get_fdata()
        diagnostics[i]["fit_warnings"] = [str(item.message) for item in caught]
        diagnostics[i]["finite_in_mask"] = bool(np.isfinite(effect[mask == 1]).all())
        if not diagnostics[i]["finite_in_mask"]:
            dump(args.output / "design_qc.json", {"settings": spec, "designs": diagnostics})
            raise ValueError(f"Nonfinite target effect for trial {i}; no complete beta series written")
        effects.append(np.where(mask == 1, effect, np.nan))
    nib.save(image_like(np.stack(effects, axis=-1).astype(np.float32), bold), args.output / "betas.nii.gz")
    dump(args.output / "design_qc.json", qc)
    (args.output / "COMPLETE").touch()


if __name__ == "__main__":
    main()
