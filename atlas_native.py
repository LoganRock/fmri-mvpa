"""Build native BOLD ROI masks from bilateral Jülich probability maps."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

import nibabel as nib
import numpy as np

PARCEL_GROUPS = (("Te1.0", "Te1.1"), ("Te1.2", "Te2.1", "Te2.2"), ("Te3", "STS1", "TPJ"))
TIER_NAMES = ("core", "belt", "parabelt")
SIDES = ("left", "right")


def check_grid(image, reference, name, ndim=3):
    if (image.ndim != ndim or image.shape[:3] != reference.shape[:3]
            or image.header.get_xyzt_units()[0] != "mm"
            or not np.allclose(image.affine, reference.affine, rtol=0, atol=1e-4)):
        raise ValueError(f"{name} must be {ndim}D on the expected grid in millimetres")


def load_volume(path, ndim=3):
    image = nib.load(path)
    if (image.ndim != ndim or image.header.get_xyzt_units()[0] != "mm"
            or not np.isfinite(image.affine).all()
            or abs(np.linalg.det(image.affine[:3, :3])) < 1e-8):
        raise ValueError(f"Expected a {ndim}D NIfTI with a valid affine in millimetres: {path}")
    return image


def probabilities(image, scale):
    values = image.get_fdata(dtype=np.float32)
    tolerance = 1e-5 * scale
    if not np.isfinite(values).all() or np.any(values < -tolerance) or np.any(values > scale + tolerance):
        raise ValueError(f"Probability values outside the declared 0–{scale} scale: {image.get_filename()}")
    return np.clip(values / scale, 0, 1)


def assign_labels(maxima, gray, threshold, tolerance):
    # The six maps contain the best parcel within each tier–hemisphere pair.
    # Ties between parcels of the same pair therefore keep that pair.
    best = maxima.max(axis=0)
    candidate = gray & (best >= threshold)
    competing = ((best - maxima <= tolerance) & (maxima >= threshold)).sum(axis=0) > 1
    assigned = candidate & ~competing
    winner = maxima.argmax(axis=0)
    tiers = np.where(assigned, winner // 2 + 1, 0).astype(np.uint8)
    hemispheres = np.where(assigned, winner % 2 + 1, 0).astype(np.uint8)
    return tiers, hemispheres, int((candidate & competing).sum())


def write_label(path, values, reference):
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_slope_inter(1, 0)
    nib.save(nib.Nifti1Image(values, reference.affine, header), path)


def create_masks(config, output):
    spec = json.loads(config.read_text())
    base = config.resolve().parent
    out = output.resolve()

    def source(key):
        path = (base / spec[key]).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    try:
        threshold = float(spec["probability_threshold"])
        tie = float(spec["tie_tolerance"])
        scale = float(spec["probability_scale"])
    except (TypeError, ValueError) as error:
        raise ValueError("Set explicit probability_threshold, tie_tolerance and probability_scale values") from error
    if not 0 < threshold <= 1 or not 0 <= tie < 1 or scale not in (1, 100):
        raise ValueError("Use a threshold in (0, 1], tie tolerance in [0, 1), and probability scale 1 or 100")
    for key in ("atlas_release", "template_space"):
        if (not isinstance(spec.get(key), str) or not spec[key].strip()
                or spec[key].startswith("REPLACE_")):
            raise ValueError(f"Document {key}")
    exact_parcels = {f"{side}:{parcel}" for group in PARCEL_GROUPS for parcel in group for side in SIDES}
    if set(spec["parcels"]) != exact_parcels:
        raise ValueError(f"Required parcel entries: {', '.join(sorted(exact_parcels))}")

    template = source("atlas_template")
    template_image = load_volume(template)
    native_bold = source("native_bold")
    bold_ref = source("bold_reference")
    reference = load_volume(bold_ref)
    check_grid(load_volume(native_bold, ndim=4), reference, "Native BOLD", ndim=4)
    native_t1 = source("native_t1")
    gray_source = source("gray_matter")
    fnirt_config = source("fnirt_config")
    gray_labels = spec.get("gray_matter_labels")
    if gray_labels is not None and (
        not isinstance(gray_labels, list) or not gray_labels
        or any(type(label) is not int or label <= 0 for label in gray_labels)
    ):
        raise ValueError("gray_matter_labels must be a nonempty list of positive integers")
    parcels = {key: (base / filename).resolve()
               for key, filename in spec["parcels"].items() if filename is not None}
    missing_parcels = sorted(exact_parcels - parcels.keys())
    unavailable_tiers = [
        tier for tier, group in enumerate(PARCEL_GROUPS, 1)
        if any(f"{side}:{parcel}" in missing_parcels for parcel in group for side in SIDES)
    ]
    if len(unavailable_tiers) == len(TIER_NAMES):
        raise ValueError("No auditory tier has all required source parcel maps")
    if len(set(parcels.values())) != len(parcels):
        raise ValueError("Each hemisphere–parcel entry must refer to a distinct probability map")
    for key, path in sorted(parcels.items()):
        image = load_volume(path)
        check_grid(image, template_image, key)
        probabilities(image, scale)

    bridge = spec.get("t1_to_bold_transform")
    bridge_kind = "direct"
    bridge_path = None
    if "t1_to_bold_transform" in spec:
        if (not isinstance(bridge, dict)
                or bridge.get("kind") not in ("direct", "affine", "relative_warp")
                or not isinstance(bridge.get("documentation"), str)
                or not bridge["documentation"].strip()):
            raise ValueError("Specify a T1-to-BOLD transform and document distortion-state provenance")
        bridge_kind = bridge["kind"]
        if bridge_kind != "direct":
            filename = bridge.get("path")
            if not isinstance(filename, str) or not filename.strip():
                raise ValueError("Supply a T1-to-BOLD transform path")
            bridge_path = (base / filename).resolve()
            if not bridge_path.is_file():
                raise FileNotFoundError(bridge_path)
            if bridge_kind == "affine":
                matrix = np.loadtxt(bridge_path)
                if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                        or not np.allclose(matrix[3], [0, 0, 0, 1])
                        or np.linalg.matrix_rank(matrix) != 4):
                    raise ValueError("Expected a finite, nonsingular 4-by-4 FLIRT matrix")
            else:
                warp = load_volume(bridge_path, ndim=4)
                check_grid(warp, reference, "T1-to-BOLD warp", ndim=4)
                if warp.shape[3] != 3 or not np.isfinite(warp.get_fdata(dtype=np.float32)).all():
                    raise ValueError("T1-to-BOLD warp must have three finite displacement volumes")

    commands = ["mri_convert", "flirt", "fnirt", "invwarp", "convert_xfm", "convertwarp", "applywarp"]
    missing = [cmd for cmd in commands if shutil.which(cmd) is None]
    if missing:
        raise RuntimeError("Load FreeSurfer and FSL before running atlas. Missing: " + ", ".join(missing))
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, FSLOUTPUTTYPE="NIFTI_GZ")

    def run(*args):
        argv = [str(arg) for arg in args]
        with (out / "registration.log").open("a") as log:
            log.write(shlex.join(argv) + "\n")
            log.flush()
            result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, env=env)
        if result.returncode:
            raise RuntimeError(f"{argv[0]} exited {result.returncode}; see {out / 'registration.log'}")

    t1 = out / "t1_native.nii.gz"
    gray_t1 = out / "gray_t1_labels.nii.gz"
    run("mri_convert", native_t1, t1)
    run("mri_convert", gray_source, gray_t1)
    t1_image = load_volume(t1)
    gray_image = load_volume(gray_t1)
    check_grid(gray_image, t1_image, "T1 gray matter")
    native_gray = gray_image.get_fdata(dtype=np.float32)
    if not np.isfinite(native_gray).all() or not np.equal(native_gray, np.round(native_gray)).all():
        raise ValueError("T1 gray matter must contain finite integer labels")
    if gray_labels is None and not np.isin(native_gray, [0, 1]).all():
        raise ValueError("Provide binary gray matter or set explicit gray_matter_labels")
    gray_binary = out / "gray_t1_binary.nii.gz"
    mask = np.isin(native_gray, gray_labels if gray_labels is not None else [1])
    if not mask.any():
        raise ValueError("No voxels matched the configured gray-matter labels")
    write_label(gray_binary, mask.astype(np.uint8), t1_image)

    affine = out / "t1_to_atlas.mat"
    coefficients = out / "t1_to_atlas_coeff.nii.gz"
    reverse = out / "atlas_to_t1_warp.nii.gz"
    bold_to_t1 = out / "bold_to_t1.mat"
    t1_to_bold = out / "t1_to_bold.mat"
    composed = out / "atlas_to_bold_relwarp.nii.gz"
    run("flirt", "-in", t1, "-ref", template, "-dof", 12, "-omat", affine)
    run("fnirt", f"--in={t1}", f"--ref={template}", f"--aff={affine}",
        f"--config={fnirt_config}", f"--cout={coefficients}", f"--iout={out / 't1_in_atlas.nii.gz'}")
    run("invwarp", f"--warp={coefficients}", f"--ref={t1}", f"--out={reverse}")
    if bridge_kind == "direct":
        run("flirt", "-in", bold_ref, "-ref", t1, "-dof", 6, "-cost", "normmi", "-omat", bold_to_t1)
        run("convert_xfm", "-omat", t1_to_bold, "-inverse", bold_to_t1)
    else:
        t1_to_bold = bridge_path
    bridge_args = (("--rel", f"--warp2={t1_to_bold}") if bridge_kind == "relative_warp"
                   else (f"--postmat={t1_to_bold}",))
    run("convertwarp", f"--ref={bold_ref}", f"--warp1={reverse}", *bridge_args,
        "--relout", f"--out={composed}")
    t1_overlay = out / "t1_in_bold.nii.gz"
    gray_overlay = out / "gray_in_bold.nii.gz"
    for moving, dest, interp in ((t1, t1_overlay, "trilinear"), (gray_binary, gray_overlay, "nearestneighbour")):
        if bridge_kind == "relative_warp":
            warp_interp = "nn" if interp == "nearestneighbour" else interp
            run("applywarp", f"--in={moving}", f"--ref={bold_ref}", f"--warp={t1_to_bold}",
                "--rel", f"--interp={warp_interp}", f"--out={dest}")
        else:
            run("flirt", "-in", moving, "-ref", bold_ref, "-applyxfm", "-init", t1_to_bold,
                "-interp", interp, "-out", dest)
    gray_native = load_volume(gray_overlay)
    check_grid(gray_native, reference, "Native BOLD gray matter")
    gray = gray_native.get_fdata() == 1
    if not gray.any():
        raise ValueError("Gray-matter mask is empty on the BOLD reference grid")

    maxima = np.zeros((6, *reference.shape), dtype=np.float32)
    warped_dir = out / "parcel_probabilities"
    warped_dir.mkdir()
    parcel_counts = dict.fromkeys(missing_parcels)
    for tier, group in enumerate(PARCEL_GROUPS):
        for h, side in enumerate(SIDES):
            for parcel in group:
                key = f"{side}:{parcel}"
                if key not in parcels:
                    continue
                warped = warped_dir / f"{side}_{parcel}.nii.gz"
                run("applywarp", f"--in={parcels[key]}", f"--ref={bold_ref}",
                    f"--warp={composed}", "--rel", "--interp=trilinear", "--datatype=float", f"--out={warped}")
                image = load_volume(warped)
                check_grid(image, reference, f"Warped {side}:{parcel}")
                values = probabilities(image, scale)
                parcel_counts[key] = int(np.count_nonzero(gray & (values >= threshold)))
                tier_side_max = maxima[tier * 2 + h]
                np.maximum(tier_side_max, values, out=tier_side_max)
    tiers, hemispheres, ambiguous = assign_labels(maxima, gray, threshold, tie)
    withheld = np.isin(tiers, unavailable_tiers)
    tiers[withheld] = 0
    hemispheres[withheld] = 0
    write_label(out / "tiers.nii.gz", tiers, reference)
    write_label(out / "hemispheres.nii.gz", hemispheres, reference)
    nib.save(reference, out / "bold_reference.nii.gz")

    voxel_volume = float(abs(np.linalg.det(reference.affine[:3, :3])))
    counts = {}
    for tier, name in enumerate(TIER_NAMES, 1):
        counts[name] = {}
        for h, side in enumerate(SIDES, 1):
            n = int(np.count_nonzero((tiers == tier) & (hemispheres == h)))
            counts[name][side] = {"voxels": n, "volume_mm3": n * voxel_volume}
    qc = {
        "registration_qc": "pending_visual_review",
        "atlas_release": spec["atlas_release"],
        "template_space": spec["template_space"],
        "input_config": spec,
        "input_config_path": str(config.resolve()),
        "software_paths": {cmd: shutil.which(cmd) for cmd in commands},
        "t1_to_bold_transform_kind": bridge_kind,
        "missing_source_parcels": missing_parcels,
        "tiers_withheld_for_missing_source_parcels": [TIER_NAMES[i - 1] for i in unavailable_tiers],
        "gray_matter_voxels_above_threshold_by_parcel": parcel_counts,
        "bold_shape": list(reference.shape),
        "voxel_sizes_mm": list(reference.header.get_zooms()),
        "voxel_volume_mm3": voxel_volume,
        "ambiguous_gray_voxels": ambiguous,
        "unassigned_gray_voxels": int(np.count_nonzero(gray & (tiers == 0))),
        "tier_hemisphere_counts": counts,
    }
    (out / "atlas_qc.json").write_text(json.dumps(qc, indent=2, default=float) + "\n")
    (out / "COMPLETE").touch()
    print(f"Native masks written to {out}. Review registration before updating tier QC in the manifest.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        create_masks(args.config, args.output)
    except (KeyError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Atlas preparation failed: {error}\n")


if __name__ == "__main__":
    main()
