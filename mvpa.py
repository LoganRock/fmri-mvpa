"""Native-space auditory searchlight analysis for preregistration draft 4.3.1."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
import warnings
from functools import lru_cache, partial
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
from joblib import Parallel, delayed, parallel_config
from nilearn.masking import apply_mask
from scipy import stats
from scipy.spatial import cKDTree
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

CLASSES = ("forest", "underwater", "office", "pink_noise")
TASKS = ("four_class", *CLASSES)
TIERS = ("core", "belt", "parabelt")
GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
TESTS = ("H1_core", "H1_belt", "H1_parabelt", "H2A_core", "H2A_parabelt")
ALPHA, MIN_N, SEED, DRAWS = 0.05, 15, 2026, 10_000
RADIUS_MM, NOMINAL_SIZE = 4.8, 33
H1_MODES = ("unselected", "valid_draws", "fixed_centers")
FIT_COLUMNS = (
    "attempts", "failed_attempts", "invalid_fit", "missing_required_classes",
    "convergence_warning", "perfect_training_prediction_on_failed_fit",
    "constant_feature_on_failed_fit", "all_features_constant_on_failed_fit",
    "nonfinite_coefficients", "numerical_error",
)
PERMUTATIONS = np.array(list(itertools.permutations(range(4))), dtype=np.int8)
BLOCKS = np.repeat(np.arange(6), 4)


def nested_block_folds(blocks):
    splitter = LeaveOneGroupOut()
    for train, test in splitter.split(blocks, groups=blocks):
        train_blocks = blocks[train]
        # Map inner-fold indices back to the original trial positions.
        inner = [(train[fit], train[validate])
                 for fit, validate in splitter.split(train_blocks, groups=train_blocks)]
        yield train, test, inner


FOLDS = tuple(nested_block_folds(BLOCKS))


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def file_at(base, value):
    return (base / value).resolve()


def on_grid(path, reference):
    image = nib.load(path)
    if image.shape[:3] != reference.shape[:3] or not np.allclose(
        image.affine, reference.affine, rtol=0, atol=1e-4
    ):
        raise ValueError(f"Native functional grid mismatch: {path}")
    return image


def image_like(data, reference):
    image = nib.Nifti1Image(np.asarray(data), reference.affine)
    image.header.set_xyzt_units("mm")
    return image


def read_trials(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    try:
        # The file is in acquisition order and follows NIfTI volume order.
        blocks = [int(row["block"]) for row in rows]
        labels = np.array([CLASSES.index(row["category"]) for row in rows], dtype=np.int8)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Invalid trial TSV: {path}") from exc
    if len(rows) != 24 or any(len(set(blocks[i:i+4])) != 1 for i in range(0, 24, 4)):
        raise ValueError(f"Expected six consecutive four-trial blocks: {path}")
    if len(set(blocks)) != 6 or not np.all(np.sort(labels.reshape(6, 4)) == np.arange(4)):
        raise ValueError(f"Expected one trial per class per block: {path}")
    return labels


def load_participant(spec, base, minimum, coverage, cross_tier, anatomy_only,
                     require_bilateral_centers=False):
    reference = nib.load(file_at(base, spec["tiers"]))
    labels = reference.get_fdata()
    if labels.ndim != 3 or not np.isin(labels, [0, 1, 2, 3]).all():
        raise ValueError("Tier image must be a 3D array with values 0, 1, 2 and 3")
    if reference.header.get_xyzt_units()[0] != "mm":
        raise ValueError("Tier image must declare mm as its spatial unit")
    affine = reference.affine
    if not np.isfinite(affine).all() or np.linalg.matrix_rank(affine[:3, :3]) != 3:
        raise ValueError("Tier image requires a finite, nonsingular affine")
    mask = labels > 0
    ijk = np.argwhere(mask)
    xyz = nib.affines.apply_affine(affine, ijk)
    tiers = labels[mask].astype(np.int8) - 1
    raw_spheres = cKDTree(xyz).query_ball_point(xyz, RADIUS_MM + 1e-5, return_sorted=True)
    spheres = []
    for tier, sphere in zip(tiers, raw_spheres):
        indices = np.array(sphere, dtype=int)
        if cross_tier:
            spheres.append(indices[np.asarray(spec["tier_qc"])[tiers[indices]]])
        else:
            spheres.append(indices[tiers[indices] == tier])
    counts = np.array([len(sphere) for sphere in spheres], dtype=int)
    # Count the unmasked lattice sphere in the actual affine geometry.
    min_spacing = np.linalg.svd(affine[:3, :3], compute_uv=False)[-1]
    bound = int(np.ceil(RADIUS_MM / min_spacing))
    steps = np.array(list(itertools.product(range(-bound, bound + 1), repeat=3)))
    full_count = int(np.sum(np.linalg.norm(steps @ affine[:3, :3].T, axis=1) <= RADIUS_MM + 1e-5))
    hemispheres = on_grid(file_at(base, spec["hemispheres"]), reference).get_fdata()
    if hemispheres.ndim != 3 or not np.isin(hemispheres[mask], [1, 2]).all():
        raise ValueError("Hemisphere image must label all tier voxels 1 (left) or 2 (right)")
    hemispheres = hemispheres[mask]
    regions = []
    for tier, qc_pass in enumerate(spec["tier_qc"]):
        members = tiers == tier
        usable = members & (counts >= minimum)
        n = int(members.sum())
        fraction = float(usable.sum() / n) if n else 0.0
        sides = {}
        for code, side in enumerate(("left", "right"), 1):
            on_side = hemispheres == code
            side_voxels = int((members & on_side).sum())
            side_centers = int((usable & on_side).sum())
            sides[side] = {
                "tier_voxels": side_voxels,
                "valid_centers": side_centers,
                "coverage": side_centers / side_voxels if side_voxels else None,
            }
        bilateral = all(side["valid_centers"] > 0 for side in sides.values())
        regions.append({
            "tier": TIERS[tier], "tier_qc_pass": qc_pass, "tier_voxels": n,
            "mask_volume_mm3": n * abs(float(np.linalg.det(affine[:3, :3]))),
            "geometrically_valid_centers": int(usable.sum()), "coverage": fraction,
            "eligible": bool(qc_pass and n and usable.any() and fraction >= coverage
                             and (bilateral or not require_bilateral_centers)),
            "has_bilateral_valid_centers": bilateral,
            "neighborhood_voxel_counts": np.bincount(counts[members]).tolist(),
            "truncated_fraction": float(np.mean(counts[members] < full_count)) if n else None,
            "hemispheres": sides,
        })
    eligible = np.array([region["eligible"] for region in regions])
    valid = (counts >= minimum) & eligible[tiers]
    qc = {"regions": regions, "unmasked_lattice_voxels": full_count,
          "nominal_preregistration_voxels": NOMINAL_SIZE,
          "atlas_qc_notes": spec.get("atlas_qc_notes"),
          "voxel_sizes_mm": nib.affines.voxel_sizes(affine).tolist()}
    if anatomy_only:
        return qc, None
    beta_path = file_at(base, spec["betas"])
    betas = on_grid(beta_path, reference)
    if betas.ndim != 4 or betas.shape[-1] != 24:
        raise ValueError("Expected a 4D native-space image with exactly 24 beta volumes")
    if not np.isfinite(betas.get_fdata()[mask]).all():
        raise ValueError("Nonfinite beta values inside the atlas union")
    data = apply_mask(betas, image_like(mask.astype(np.uint8), reference)) if mask.any() else np.empty((24, 0))
    return qc, (reference, ijk, tiers, counts, spheres, valid, data)


def predict(x, labels, training, testing, c, binary, fits):
    x_train, y_train = x[training], labels[training]
    if np.unique(y_train).size != (2 if binary else 4):
        fits[2] += 1
        fits[3] += 1
        return None
    for limit in (1000, 5000):
        fits[0] += 1
        estimator = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c, solver="lbfgs", max_iter=limit, tol=1e-4,
                               class_weight="balanced" if binary else None),
        )
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                estimator.fit(x_train, y_train)
                coefficients = estimator[-1]
                converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
                finite = np.isfinite(coefficients.coef_).all() and np.isfinite(coefficients.intercept_).all()
                if converged and finite:
                    return estimator.predict(x[testing])
                fits[4] += not converged
                fits[8] += not finite
                if finite:
                    # Perfect training classification is a separation clue.
                    fits[5] += bool(np.all(estimator.predict(x_train) == y_train))
        except (FloatingPointError, np.linalg.LinAlgError):
            fits[9] += 1
        constant = np.all(x_train == x_train[0], axis=0)
        fits[6] += bool(constant.any())
        fits[7] += bool(constant.all())
        fits[1] += 1
    fits[2] += 1
    return None


def score_units(y, prediction, binary):
    # Each outer/inner held-out block contains one trial of each category.
    correct = y == prediction
    return int(correct.sum() + 2 * (correct & (y == 1)).sum()) if binary else int(correct.sum())


def cached_predictor(x, binary):
    # Predict every held-out row in one fit. In nested CV the same training
    # blocks recur for different validation blocks and assignment schedules.
    @lru_cache(maxsize=32_768)
    def fit(training, label_bytes, c):
        labels = np.zeros(24, dtype=np.int8)
        index = np.asarray(training)
        labels[index] = np.frombuffer(label_bytes, dtype=np.int8)
        return predict(x, labels, index, np.arange(24), c, binary, counts)

    counts = np.zeros(len(FIT_COLUMNS), dtype=np.int64)

    def cached(labels, train, test, c):
        predictions = fit(tuple(train), labels[train].astype(np.int8).tobytes(), c)
        return None if predictions is None else predictions[test]

    return cached, counts


def decode(x, labels, binary, fits, cached=None):
    if cached is None:
        cached = partial(predict, x, binary=binary, fits=fits)
    predictions = np.empty(24, dtype=np.int8)
    chosen = []
    for outer_train, outer_test, inner_folds in FOLDS:
        best_c, best_score = None, -1
        for c in GRID:
            score = 0
            for train, test in inner_folds:
                prediction = cached(labels, train, test, c)
                if prediction is None:
                    break
                score += score_units(labels[test], prediction, binary)
            else:
                if score > best_score:
                    best_c, best_score = c, score
        if best_c is None:
            return np.nan, None, None
        prediction = cached(labels, outer_train, outer_test, best_c)
        if prediction is None:
            return np.nan, None, None
        predictions[outer_test] = prediction
        chosen.append(best_c)
    denominator = 36 if binary else 24
    return score_units(labels, predictions, binary) / denominator, predictions, chosen


def save_map(folder, name, values, ijk, ref):
    volume = np.full(ref.shape, np.nan, dtype=np.float32)
    volume[tuple(ijk.T)] = values
    nib.save(image_like(volume, ref), folder / f"{name}.nii.gz")


def mc_or_exact(observed, null, weights):
    tail = np.count_nonzero(null >= observed - 1e-12) if weights is None else (
        weights[null >= observed - 1e-12].sum()
    )
    return float((tail + 1) / (len(null) + 1)) if weights is None else min(1.0, float(tail))


def subject(spec, base, root, config, observed, null_labels, weights):
    folder = root / spec["id"]
    folder.mkdir()
    qc, prepared = load_participant(spec, base, **config)
    dump(folder / "anatomy.json", qc)
    if prepared is None:
        return None
    ref, ijk, tiers, counts, spheres, valid, betas = prepared
    selected = np.flatnonzero(valid)
    size = len(null_labels)
    observed_scores = np.full((5, len(tiers)), np.nan)
    observed_fits = np.zeros((len(TASKS), len(FIT_COLUMNS)), dtype=np.int64)
    null_fits = np.zeros((len(TASKS), len(FIT_COLUMNS)), dtype=np.int64)
    null_sums = np.zeros((size, 3))
    null_counts = np.zeros((size, 3), dtype=int)
    null_max = np.full(size, -np.inf)
    null_spatial_counts = np.zeros((size, 4), dtype=np.int32)
    diagnostic_rows = []
    observed_predictions = np.full((5, len(tiers), 24), -1, dtype=np.int8)
    choices = np.full((5, len(tiers), 6), np.nan)
    # For each OvR task, assignments with identical binary labels define the
    # exact same classifier problem. Fit them once per center and reuse them.
    labels_by_task = [observed] + [(observed == c).astype(np.int8) for c in range(4)]
    assignments = [np.vstack([observed, null_labels])] + [
        np.vstack([labels_by_task[c + 1], null_labels == c]) for c in range(4)
    ]
    unique_labels = [np.unique(task, axis=0, return_inverse=True) for task in assignments]
    with threadpool_limits(limits=1):
        for center in selected:
            x = betas[:, spheres[center]]
            tier = tiers[center]
            binary_predictor, binary_counts = cached_predictor(x, True)
            for task, (unique, indices) in enumerate(unique_labels):
                observed_score, predictions, chosen = decode(
                    x, labels_by_task[task], task > 0, observed_fits[task]
                )
                observed_scores[task, center] = observed_score
                if predictions is not None:
                    observed_predictions[task, center] = predictions
                    choices[task, center] = chosen
                scores = np.empty(len(unique))
                if task:
                    cache, cache_counts = binary_predictor, binary_counts
                else:
                    cache, cache_counts = cached_predictor(x, False)
                before = cache_counts.copy()
                for i, labels in enumerate(unique):
                    scores[i] = (observed_score if i == indices[0] else
                                 decode(x, labels, task > 0, null_fits[task], cached=cache)[0])
                null_fits[task] += cache_counts - before
                null = scores[indices[1:]]
                finite = np.isfinite(null)
                if task == 0:
                    null_sums[finite, tier] += null[finite]
                    null_counts[finite, tier] += 1
                else:
                    null_max[finite] = np.maximum(null_max[finite], null[finite])
                    null_spatial_counts[finite, task - 1] += 1
    null_means = np.full_like(null_sums, np.nan)
    np.divide(null_sums, null_counts, out=null_means, where=null_counts > 0)
    incomplete_spatial = np.any(null_spatial_counts < len(selected), axis=1)
    if len(selected):
        # The ceiling is a bound on the joint null maximum, not a voxel score.
        null_max[incomplete_spatial] = 1.0
    spatial_status = "no_valid_tiers"
    if len(selected) and not size:
        spatial_status = "randomization_not_run"
    if len(selected) and size:
        spatial_status = ("available" if np.isfinite(null_max).all() and
                          np.isfinite(observed_scores[1:, selected]).any()
                          else "unresolved_spatial_maximum")
    p_maps = np.full((4, len(tiers)), np.nan)
    if spatial_status == "available":
        for category in range(4):
            # Binary balanced accuracy can take only 37 distinct values.
            for score in np.unique(observed_scores[category + 1, selected]):
                if not np.isfinite(score):
                    continue
                p_maps[category, observed_scores[category + 1] == score] = mc_or_exact(
                    score, null_max, weights
                )
    regions = []
    for tier in range(3):
        members = valid & (tiers == tier)
        four = observed_scores[0, members]
        four = four[np.isfinite(four)]
        one = observed_scores[1:, members]
        common = np.isfinite(one).all(axis=0)
        means = one[:, common].mean(axis=1) if common.any() else None
        contrast = float(means[3] - means[:3].mean()) if means is not None else None
        regions.append({
            "tier": TIERS[tier], "eligible": qc["regions"][tier]["eligible"],
            "eligible_centers": int(members.sum()),
            "four_class_mean": float(four.mean()) if four.size else None,
            "four_class_centers": int(four.size),
            "null_draws_without_four_class_mean": int((null_counts[:, tier] == 0).sum()) if members.any() else None,
            "ovr_valid_centers": dict(zip(CLASSES, np.isfinite(one).sum(axis=1).tolist())),
            "common_centers": int(common.sum()),
            "common_center_coverage": float(common.sum() / members.sum()) if members.any() else None,
            "ovr_common_center_means": dict(zip(CLASSES, means.tolist())) if means is not None else None,
            "pink_minus_natural": contrast,
            "spatial_significant_centers": dict(zip(CLASSES, (p_maps[:, members] <= ALPHA).sum(axis=1).tolist()))
            if spatial_status == "available" and members.any() else None,
            "spatial_significant_center_percent": dict(zip(
                CLASSES, (100 * (p_maps[:, members] <= ALPHA).sum(axis=1) / members.sum()).tolist()
            )) if spatial_status == "available" and members.any() else None,
        })
        for task, task_name in enumerate(TASKS):
            labels = labels_by_task[task]
            k = 4 if task == 0 else 2
            selected_predictions = observed_predictions[task, members]
            selected_predictions = selected_predictions[(selected_predictions >= 0).all(axis=1)]
            for fold, (_, index, _) in enumerate(FOLDS, 1):
                matrix = np.zeros((k, k), dtype=np.int64)
                pred = selected_predictions[:, index].ravel()
                np.add.at(matrix, (np.tile(labels[index], len(selected_predictions)), pred), 1)
                totals = matrix.sum(axis=1)
                recalls = np.diag(matrix) / totals if pred.size else None
                diagnostic_rows.append({
                    "tier": TIERS[tier], "task": task_name, "fold": fold,
                    "n_centers": len(selected_predictions),
                    "confusion": matrix.tolist(), "prediction_counts": matrix.sum(axis=0).tolist(),
                    "balanced_accuracy": float(recalls.mean()) if recalls is not None else None,
                    "sensitivity": float(recalls[1]) if task and recalls is not None else None,
                    "specificity": float(recalls[0]) if task and recalls is not None else None,
                })
    save_map(folder, "neighborhood_voxels", counts, ijk, ref)
    save_map(folder, "eligible_center", valid, ijk, ref)
    for task, name in enumerate(TASKS):
        save_map(folder, f"accuracy_{name}", observed_scores[task], ijk, ref)
        if task and spatial_status == "available":
            save_map(folder, f"fwer_p_{name}", p_maps[task - 1], ijk, ref)
    np.savez_compressed(folder / "heldout.npz", ijk=ijk, labels=observed,
                        predictions=observed_predictions, selected_c=choices)
    np.savez_compressed(folder / "null_summaries.npz", four_class_means=null_means,
                        four_class_center_counts=null_counts, spatial_max=null_max,
                        spatial_center_counts=null_spatial_counts, spatial_ceiling_applied=incomplete_spatial)
    fold_summary = []
    for tier in TIERS:
        for task in TASKS:
            rows = [r for r in diagnostic_rows if r["tier"] == tier and r["task"] == task]
            fold_summary.append({
                "tier": tier, "task": task,
                **{metric: describe([r[metric] for r in rows if r[metric] is not None])
                   for metric in ("balanced_accuracy", "sensitivity", "specificity")},
            })
    dump(folder / "fold_diagnostics.json", diagnostic_rows)
    dump(folder / "fold_summary.json", fold_summary)
    result = {"id": spec["id"], "regions": regions, "spatial_status": spatial_status,
              "spatial_draws_with_ceiling": int(incomplete_spatial.sum()),
              "fits": {"columns": FIT_COLUMNS,
                       "observed": dict(zip(TASKS, observed_fits.tolist())),
                       "distinct_null_fits": dict(zip(TASKS, null_fits.tolist()))}}
    dump(folder / "results.json", result)
    return result, null_means


def assignments_for(spec, ids, labels, base):
    empty = np.empty((0, len(ids), 24), dtype=np.int8)
    if spec.get("mode") == "unavailable" and spec.get("documentation", "").strip():
        return empty, None
    if spec["assignment_verified"] is not True or not spec["documentation"].strip():
        raise ValueError("Inference requires verified assignment rules and their documentation")
    mode = spec["mode"]
    if mode == "independent_uniform_within_block":
        rng = np.random.Generator(np.random.PCG64(SEED))
        ids_drawn = rng.integers(0, 24, size=(DRAWS, len(ids), 6))
        draws = PERMUTATIONS[ids_drawn].reshape(DRAWS, len(ids), 24)
        return draws, None
    if mode == "external_monte_carlo":
        if spec.get("seed") != SEED or not spec.get("generator", "").strip():
            raise ValueError("External draws must document their generator/version and seed 2026")
        with np.load(file_at(base, spec["draws"]), allow_pickle=False) as archive:
            draws = archive["assignments"]
            external_ids = archive["participant_ids"].tolist()
        if (len(set(external_ids)) != len(external_ids) or not set(ids) <= set(external_ids) or
                draws.shape != (DRAWS, len(external_ids), 24) or
                not np.issubdtype(draws.dtype, np.integer) or
                not np.all(np.sort(draws.reshape(DRAWS, len(external_ids), 6, 4), axis=-1) == np.arange(4))):
            raise ValueError("Invalid external assignment array or participant IDs")
        return draws[:, [external_ids.index(sid) for sid in ids]].astype(np.int8), None
    if mode != "exact_joint":
        raise ValueError("Unknown assignment mode")
    projected = {}
    for row in spec["schedules"]:
        joint = tuple(tuple(CLASSES.index(c) for c in row["labels"][sid]) for sid in ids)
        if any(len(y) != 24 or any(set(y[i:i+4]) != set(range(4)) for i in range(0, 24, 4))
               for y in joint):
            raise ValueError("Every schedule must contain each class once per block")
        mass = float(row["probability"])
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError("Schedule probabilities must be positive and finite")
        projected[joint] = projected.get(joint, 0.0) + mass
    masses = np.array(list(projected.values()))
    if not np.isclose(masses.sum(), 1.0, atol=1e-10, rtol=0):
        raise ValueError("Exact joint schedule probabilities must sum to one")
    if tuple(map(tuple, labels)) not in projected:
        raise ValueError("The observed joint schedule is absent from the assignment support")
    return np.array(list(projected), dtype=np.int8), masses / masses.sum()


def holm(raw):
    p = np.array([1.0 if value is None else value for value in raw])
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return [float(padj) if value is not None else None for value, padj in zip(raw, adjusted)]


def describe(values):
    x = np.asarray(values, dtype=float)
    return {
        "n": int(x.size),
        "mean": float(x.mean()) if x.size else None,
        "sd": float(x.std(ddof=1)) if x.size > 1 else None,
        "median": float(np.median(x)) if x.size else None,
        "min": float(x.min()) if x.size else None,
        "max": float(x.max()) if x.size else None,
    }


def group_summary(results, weights, inference, randomized, h1_mode="unselected", null_counts=None):
    records = [result for result, _ in results]
    tests = []
    for tier in range(3):
        eligible = [i for i, r in enumerate(records) if r["regions"][tier]["eligible"]]
        observed = [records[i]["regions"][tier]["four_class_mean"] for i in eligible]
        resolved = all(value is not None for value in observed)
        mean = float(np.mean(observed)) if eligible and resolved else None
        item = {"test": TESTS[tier], "n": len(eligible), "ids": [records[i]["id"] for i in eligible],
                "mean": mean, "p": None, "status": "observed_only",
                "observed_descriptive": describe([x for x in observed if x is not None])}
        if len(eligible) < MIN_N:
            item["status"] = "insufficient_eligible_participants"
        elif not resolved:
            item["status"] = "unresolved_observed_regional_mean"
        elif inference and not randomized:
            item["status"] = "assignment_inference_unavailable"
        elif randomized and h1_mode == "unselected":
            item["status"] = "h1_mode_unselected"
        elif randomized:
            null = np.stack([results[i][1][:, tier] for i in eligible])
            complete = np.isfinite(null).all(axis=0)
            item.update(total_draws=int(complete.size), valid_draws=int(complete.sum()),
                        discarded_draws=0)
            if h1_mode == "fixed_centers":
                expected = np.array([records[i]["regions"][tier]["eligible_centers"] for i in eligible])
                observed_counts = np.array([records[i]["regions"][tier]["four_class_centers"] for i in eligible])
                fixed_counts = np.stack([null_counts[i][:, tier] for i in eligible])
                if np.array_equal(observed_counts, expected) and complete.all() and (
                    fixed_counts == expected[:, None]
                ).all():
                    item.update(p=mc_or_exact(mean, null.mean(axis=0), weights), status="available")
                else:
                    item["status"] = "unresolved_fixed_center_set"
            elif complete.any():
                retained_weights = None
                if weights is not None:
                    retained_weights = weights[complete]
                    item["retained_assignment_mass"] = float(retained_weights.sum())
                    retained_weights = retained_weights / retained_weights.sum()
                item["discarded_draws"] = int((~complete).sum())
                tail = mc_or_exact(mean, null[:, complete].mean(axis=0), retained_weights)
                if complete.all():
                    item.update(p=tail, status="available")
                else:
                    item.update(conditional_p=tail, status="conditional_valid_draws")
            else:
                item.update(status="unresolved_null_regional_mean", discarded_draws=int(complete.size))
        tests.append(item)
    for j, (tier, direction) in enumerate(((0, 1), (2, -1)), 3):
        anatomical = [r for r in records if r["regions"][tier]["eligible"]]
        usable = [r for r in anatomical if r["regions"][tier]["pink_minus_natural"] is not None]
        x = direction * np.array([r["regions"][tier]["pink_minus_natural"] for r in usable])
        n = len(x)
        item = {"test": TESTS[j], "n": n, "anatomically_eligible_n": len(anatomical),
                "ids": [r["id"] for r in usable],
                "undefined_contrast_ids": [r["id"] for r in anatomical if r not in usable],
                "mean": float(x.mean()) if n else None, "sd": None, "ci95": None,
                "p": None, "status": "insufficient_eligible_participants",
                "descriptive": describe(x)}
        if n > 1:
            mean = item["mean"]
            sd = float(x.std(ddof=1))
            se = sd / np.sqrt(n)
            ci = stats.t.interval(0.95, n - 1, loc=mean, scale=se) if se > 0 else (mean, mean)
            loo = (x.sum() - x) / (n - 1)
            item.update(sd=sd, ci95=list(map(float, ci)),
                        leave_one_out_mean_range=[float(loo.min()), float(loo.max())],
                        skewness=float(stats.skew(x, bias=False)) if n > 2 and np.ptp(x) > 1e-12 else None)
            if n >= MIN_N:
                if np.ptp(x) <= 1e-12:
                    item["status"] = "zero_variance_t_test_undefined"
                elif not inference:
                    item["status"] = "observed_only"
                else:
                    test = stats.ttest_1samp(x, popmean=0, alternative="greater")
                    item.update(t=float(test.statistic), df=int(test.df), cohen_dz=mean / sd,
                                p=float(test.pvalue), status="available")
        tests.append(item)
    # A tail conditional on fit success is a diagnostic pending validation.
    adjusted = holm([
        item["p"] if item["status"] == "available" and (i >= 3 or h1_mode == "fixed_centers") else None
        for i, item in enumerate(tests)
    ])
    for item, value in zip(tests, adjusted):
        item["holm_p"] = value
    h2 = {}
    eligible = [r for r in records if sum(t["eligible"] for t in r["regions"]) >= 2]
    for category in CLASSES:
        met, unresolved = 0, []
        for record in eligible:
            regions = [r for r in record["regions"] if r["eligible"]]
            if record["spatial_status"] != "available":
                unresolved.append(record["id"])
                continue
            hit_tiers = [r for r in regions if r["spatial_significant_centers"][category] > 0]
            possible_tiers = sum(
                r["spatial_significant_centers"][category] > 0 or
                r["ovr_valid_centers"][category] < r["eligible_centers"]
                for r in regions
            )
            if len(hit_tiers) >= 2:
                met += 1
            elif possible_tiers >= 2:
                unresolved.append(record["id"])
        n = len(eligible)
        non_successes = n - met - len(unresolved)
        bounds = [met / n, (met + len(unresolved)) / n] if n else None
        h2[category] = {"eligible_n": n, "resolved_n": n - len(unresolved),
                        "known_meeting_criterion_n": met, "known_non_success_n": non_successes,
                        "unresolved_n": len(unresolved), "proportion_bounds": bounds,
                        "unresolved_ids": unresolved, "minimum_n_met": n >= MIN_N}
    h1 = True if any(p is not None and p <= ALPHA for p in adjusted[:3]) else (
        False if all(p is not None for p in adjusted[:3]) else None
    )
    h2a = all(p <= ALPHA for p in adjusted[3:]) if all(p is not None for p in adjusted[3:]) else None
    return {"tests": tests, "h1_mode": h1_mode, "H2_spatial_presence": h2,
            "H1_supported": h1, "H2A_fully_supported": h2a,
            "retained_by_tier": {name: sum(r["regions"][tier]["eligible"] for r in records)
                                 for tier, name in enumerate(TIERS)}}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run_one(spec, base, root, config, observed, null_labels, weights):
    target = root / spec["id"]
    if target.is_dir():
        return
    with TemporaryDirectory(dir=root, prefix=f'.{spec["id"]}-') as pending:
        subject(spec, base, Path(pending), config, observed, null_labels, weights)
        (Path(pending) / spec["id"]).rename(target)


def collect_subject(root, sid):
    folder = root / sid
    record = json.loads((folder / "results.json").read_text())
    with np.load(folder / "null_summaries.npz", allow_pickle=False) as archive:
        null_means = archive["four_class_means"]
        null_counts = archive["four_class_center_counts"]
    return record, null_means, null_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", choices=("anatomy", "observed", "inference"), default="observed")
    parser.add_argument("--variant", choices=("primary", "cross-tier", "strict"), default="primary")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel participants; -1 uses all available cores")
    work = parser.add_mutually_exclusive_group()
    work.add_argument("--prepare", action="store_true", help="Initialize a run for separately scheduled workers")
    work.add_argument("--participant", action="append", help="Run only these participant IDs in a prepared run")
    work.add_argument("--summarize", action="store_true", help="Finalize a prepared run once all workers finish")
    work.add_argument("--resume", action="store_true", help="Run missing participants and finalize a prepared run")
    args = parser.parse_args()
    base = args.manifest.resolve().parent
    manifest = json.loads(args.manifest.read_text())
    specs = manifest["participants"]
    all_ids = [s["id"] for s in specs]
    if len(set(all_ids)) != len(all_ids) or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", s) for s in all_ids):
        raise ValueError("Participant IDs must be unique safe path names")
    statuses = ("participant_qc_pass",) if args.phase == "anatomy" else (
        "participant_qc_pass", "all_24_betas_usable"
    )
    for spec in specs:
        if any(type(spec[key]) is not bool for key in statuses):
            raise ValueError("QC statuses must be explicit booleans")
    passed = [s for s in specs if all(s[key] for key in statuses)]
    exclusions = [{"id": s["id"], "failed_flags": [key for key in statuses if not s[key]],
                   "reason": s.get("exclusion_reason")} for s in specs if s not in passed]
    for spec in passed:
        flags = spec["tier_qc"]
        if len(flags) != 3 or any(type(flag) is not bool for flag in flags):
            raise ValueError("tier_qc must contain three booleans in core/belt/parabelt order")
    if not passed:
        raise ValueError("No participants passed input QC")
    inference = args.phase == "inference"
    anatomy_only = args.phase == "anatomy"
    labels = [None if anatomy_only else read_trials(file_at(base, s["trials"])) for s in passed]
    ids = [s["id"] for s in passed]
    draws, weights = assignments_for(manifest["randomization"], ids, labels, base) if inference else (
        np.empty((0, len(passed), 24), dtype=np.int8), None
    )
    h1_mode = manifest.get("h1_mode", "unselected")
    if h1_mode not in H1_MODES:
        raise ValueError(f"h1_mode must be one of {H1_MODES}")
    settings = manifest.get("anatomy", {})
    minimum, coverage = ((25, 0.8) if args.variant == "strict" else
                         (settings.get("minimum_voxels", 17), settings.get("minimum_coverage", 0.70)))
    if type(minimum) is not int or minimum < 1 or not 0 < coverage <= 1:
        raise ValueError("Invalid anatomy thresholds")
    if inference and (settings.get("thresholds_finalized") is not True or
                      not manifest.get("qc_documentation", "").strip()):
        raise ValueError("Inference requires finalized anatomy thresholds and documented QC")
    bilateral = settings.get("require_bilateral_centers", False)
    if type(bilateral) is not bool:
        raise ValueError("require_bilateral_centers must be a JSON boolean")
    setup = dict(minimum=minimum, coverage=coverage, cross_tier=args.variant == "cross-tier",
                 anatomy_only=anatomy_only)
    if "require_bilateral_centers" in settings:
        setup["require_bilateral_centers"] = bilateral
    partial_run = args.participant or args.summarize or args.resume
    if args.participant and (not set(args.participant) <= set(ids) or len(set(args.participant)) != len(args.participant)):
        raise ValueError("Worker IDs must be distinct participants who passed input QC")
    source_keys = ("tiers", "hemispheres") if anatomy_only else ("tiers", "hemispheres", "betas", "trials")
    assignment_spec = manifest["randomization"] if inference else {}
    assignment_digest = digest(file_at(base, assignment_spec["draws"])) if (
        assignment_spec.get("mode") == "external_monte_carlo") else None
    metadata = {
        "phase": args.phase, "variant": args.variant, "anatomy": setup, "radius_mm": RADIUS_MM,
        "h1_mode": h1_mode,
        "minimum_n": MIN_N, "family_alpha": ALPHA, "c_grid": list(GRID), "participant_ids": ids,
        "exclusions": exclusions, "input_manifest": manifest,
        "input_sha256": {spec["id"]: {key: digest(file_at(base, spec[key])) for key in source_keys}
                         for spec in passed},
        "external_assignment_sha256": assignment_digest, "script_sha256": digest(Path(__file__)),
        "randomization_draw_count": len(draws), "seed": SEED if len(draws) and weights is None else None,
        "rng": (assignment_spec.get("generator", "NumPy Generator(PCG64)")
                if len(draws) and weights is None else None),
        "sampling": ("iid with replacement; duplicates retained" if weights is None else
                     "exact joint probabilities; projected duplicates combined") if len(draws) else None,
        "versions": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "nilearn", "nibabel")},
    }
    if not partial_run:
        args.output.mkdir(parents=True, exist_ok=False)
        if len(draws):
            np.savez_compressed(args.output / "assignments.npz", assignments=draws, observed=labels,
                                weights=weights if weights is not None else np.empty(0))
        dump(args.output / "run.json", metadata)
    elif json.loads((args.output / "run.json").read_text()) != metadata:
        raise ValueError("Run settings, source files, software or code differ from the prepared run")
    if args.prepare:
        return
    if not args.summarize:
        run_subject = partial(run_one, base=base, root=args.output, config=setup, weights=weights)
        with parallel_config(backend="loky", inner_max_num_threads=1):
            Parallel(n_jobs=args.jobs, verbose=10)(
                delayed(run_subject)(s, observed=label, null_labels=draws[:, i])
                for i, (s, label) in enumerate(zip(passed, labels))
                if not args.participant or ids[i] in args.participant
            )
    if args.participant:
        return
    missing = [sid for sid in ids if not (args.output / sid).is_dir()]
    if missing:
        raise ValueError(f"Participants without finished outputs: {', '.join(missing)}")
    if not anatomy_only:
        results = [collect_subject(args.output, sid) for sid in ids]
        pending = args.output / ".group.tmp"
        dump(pending, group_summary(
            [(record, means) for record, means, _ in results], weights, inference, bool(len(draws)),
            h1_mode=h1_mode, null_counts=[counts for _, _, counts in results]
        ))
        pending.replace(args.output / "group.json")
    (args.output / "COMPLETE").touch()


if __name__ == "__main__":
    main()
