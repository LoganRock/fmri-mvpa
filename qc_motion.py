"""Apply the MEMRI2 B2 run-level motion rule to retained BOLD volumes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def power_fd(translations_mm, rotations_rad):
    """Return one FD value per frame, with frame zero set to zero."""
    values = np.column_stack((translations_mm, 50.0 * np.asarray(rotations_rad, dtype=float)))
    if not np.isfinite(values).all():
        raise ValueError("Motion parameters must be finite on every retained frame.")
    return np.r_[0.0, np.abs(np.diff(values, axis=0)).sum(axis=1)]


def motion_qc(fd):
    """Apply strict flag and exclusion boundaries using zero-based indices."""
    fd = np.asarray(fd, dtype=float).copy()
    if fd.size < 2:
        raise ValueError("At least two aligned volumes are required.")
    if np.isnan(fd[0]):
        fd[0] = 0
    if not np.isfinite(fd).all() or (fd < 0).any():
        raise ValueError("FD must be finite and nonnegative after the first frame.")
    indices = np.flatnonzero(fd > 0.50).tolist()
    flagged = len(indices)
    retained = int(fd.size)
    # Integer comparison keeps exactly 20 percent on the passing side.
    passed = flagged * 5 <= retained
    return {
        "motion_qc_pass": passed,
        "flagged_volume_indices": indices,
        "flagged_volumes": flagged,
        "retained_volumes_before_motion_censoring": retained,
        "flagged_fraction": flagged / retained,
        "maximum_flagged_fraction": 0.20,
        "fd_threshold_mm": 0.50,
        "maximum_fd_mm": float(fd.max()),
        "reason": None if passed else "more_than_20_percent_of_volumes_flagged",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion_tsv", type=Path, help="One row per retained BOLD volume.")
    parser.add_argument("--n-frames", type=int, required=True, help="Retained BOLD volume count.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fd-column", help="Verified Power FD column in mm.")
    source.add_argument("--translation-columns", nargs=3, metavar="COL", help="Translations in mm.")
    parser.add_argument("--rotation-columns", nargs=3, metavar="COL")
    parser.add_argument("--rotation-units", choices=("radians", "degrees"))
    args = parser.parse_args()
    if args.translation_columns and not (args.rotation_columns and args.rotation_units):
        parser.error("Raw motion requires three rotation columns and explicit rotation units.")
    if args.fd_column and (args.rotation_columns or args.rotation_units):
        parser.error("Use either verified Power FD or raw motion parameters.")
    try:
        table = pd.read_csv(args.motion_tsv, sep="\t", na_values=["n/a"])
        if len(table) != args.n_frames:
            raise ValueError("Motion TSV must have one row per retained BOLD volume.")
        if args.fd_column:
            fd = table[args.fd_column].to_numpy(dtype=float)
            method = "verified_power_fd_column"
        else:
            columns = args.translation_columns + args.rotation_columns
            if len(set(columns)) != 6:
                raise ValueError("Use six distinct rigid-body motion columns.")
            translations = table[args.translation_columns].to_numpy(dtype=float)
            rotations = table[args.rotation_columns].to_numpy(dtype=float)
            if args.rotation_units == "degrees":
                rotations = np.deg2rad(rotations)
            fd = power_fd(translations, rotations)
            method = "recomputed_power_fd"
        result = motion_qc(fd)
    except (KeyError, ValueError, OSError) as error:
        result = {"motion_qc_pass": False, "reason": "missing_or_invalid_motion_inputs",
                  "detail": str(error)}
    else:
        result["method"] = method
    print(json.dumps(result, indent=2))
    return 0 if result["motion_qc_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
