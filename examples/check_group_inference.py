"""Verify group results and missing-center handling against explicit calculations."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import stdtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvpa import group_summary


def read_json(path):
    return json.loads(path.read_text())


def check_holm(items, diagnostic=False):
    # Unavailable and diagnostic tests keep their slots in the five-test family.
    active = sorted((item["p"], i) for i, item in enumerate(items)
                    if item["p"] is not None and (not diagnostic or i >= 3))
    adjusted = [None] * 5
    running_max = 0.0
    for rank, (p, index) in enumerate(active):
        running_max = max(running_max, min(1.0, (5 - rank) * p))
        adjusted[index] = running_max
    for item, expected in zip(items, adjusted):
        if expected is None:
            assert item["holm_p"] is None
        else:
            np.testing.assert_allclose(item["holm_p"], expected, atol=1e-12, rtol=0)


def verify(fixture, output):
    manifest = read_json(fixture / "manifest.json")
    schedules = manifest["randomization"]["schedules"]
    weights = np.array([schedule["probability"] for schedule in schedules])
    ids = [item["id"] for item in manifest["participants"]]
    run = read_json(output / "run.json")
    assert (output / "COMPLETE").exists()
    assert run["phase"] == "inference" and run["randomization_draw_count"] == len(weights)
    assert run["h1_mode"] == "fixed_centers"
    assert len(ids) >= 15 and set(run["participant_ids"]) == set(ids)

    results, counts = [], []
    for subject in ids:
        folder = output / subject
        record = read_json(folder / "results.json")
        with np.load(folder / "null_summaries.npz") as null:
            results.append((record, null["four_class_means"]))
            counts.append(null["four_class_center_counts"])
    fixed = read_json(output / "group.json")
    items = fixed["tests"]
    valid = group_summary(results, weights, True, True, "valid_draws", counts)
    assert len(items) == 5
    assert all(item["n"] == len(ids) and item["status"] == "available" for item in items)
    assert all(item["valid_draws"] == len(weights) for item in items[:3])

    for tier in range(3):
        observed = np.mean([record["regions"][tier]["four_class_mean"] for record, _ in results])
        null_means = np.mean([null[:, tier] for _, null in results], axis=0)
        expected = weights[null_means >= observed - 1e-12].sum()
        np.testing.assert_allclose([items[tier]["p"], valid["tests"][tier]["p"]], expected)

    for item, tier, sign in zip(items[3:], [0, 2], [1, -1]):
        assert all(record["regions"][tier]["common_center_coverage"] == 1 for record, _ in results)
        contrasts = []
        for record, _ in results:
            region = record["regions"][tier]
            means = region["ovr_common_center_means"]
            contrast = means["pink_noise"] - np.mean([means[x] for x in ("forest", "underwater", "office")])
            np.testing.assert_allclose(region["pink_minus_natural"], contrast)
            contrasts.append(sign * contrast)
        mean, sd = np.mean(contrasts), np.std(contrasts, ddof=1)
        assert mean > 0 and sd > 0
        statistic = mean * np.sqrt(len(ids)) / sd
        np.testing.assert_allclose([item["mean"], item["sd"], item["t"], item["p"]],
                                   [mean, sd, statistic, stdtr(len(ids) - 1, -statistic)])
    check_holm(items)
    check_holm(valid["tests"], diagnostic=True)

    partial_counts = [x.copy() for x in counts]
    assert partial_counts[0][1, 0] >= 2
    partial_counts[0][1, 0] -= 1
    fixed_partial = group_summary(results, weights, True, True, "fixed_centers", partial_counts)
    valid_partial = group_summary(results, weights, True, True, "valid_draws", partial_counts)
    assert fixed_partial["tests"][0]["status"] == "unresolved_fixed_center_set"
    assert fixed_partial["tests"][0]["p"] is None
    assert valid_partial["tests"][0]["status"] == "available"
    check_holm(fixed_partial["tests"])

    missing = deepcopy(results)
    missing[0][1][1, 0] = np.nan
    partial_counts[0][1, 0] = 0
    fixed_missing = group_summary(missing, weights, True, True, "fixed_centers", partial_counts)
    valid_missing = group_summary(missing, weights, True, True, "valid_draws", partial_counts)
    fixed_h1, valid_h1 = fixed_missing["tests"][0], valid_missing["tests"][0]
    assert fixed_h1["status"] == "unresolved_fixed_center_set"
    assert valid_h1["status"] == "conditional_valid_draws"
    assert valid_h1["discarded_draws"] == 1 and valid_h1["p"] is None
    assert valid_h1["holm_p"] is None
    retained = np.arange(len(weights)) != 1
    np.testing.assert_allclose(valid_h1["retained_assignment_mass"], weights[retained].sum())
    surviving = np.mean([null[retained, 0] for _, null in results], axis=0)
    weighted_tail = weights[retained][surviving >= items[0]["mean"] - 1e-12].sum()
    np.testing.assert_allclose(valid_h1["conditional_p"], weighted_tail / weights[retained].sum())
    check_holm(fixed_missing["tests"])
    check_holm(valid_missing["tests"], diagnostic=True)

    unresolved = deepcopy(results)
    unresolved[0][0]["regions"][2]["pink_minus_natural"] = None
    unresolved[0][0]["spatial_status"] = "unresolved_spatial_maximum"
    excluded = group_summary(unresolved, weights, True, True, "fixed_centers", counts)
    one_contrast = excluded["tests"][4]
    assert one_contrast["anatomically_eligible_n"] == len(ids) and one_contrast["n"] == len(ids) - 1
    assert one_contrast["undefined_contrast_ids"] == [ids[0]]
    below_minimum = group_summary(results[:14], weights, True, True, "fixed_centers", counts[:14])
    assert all(item["status"] == "insufficient_eligible_participants" for item in below_minimum["tests"])
    for row in excluded["H2_spatial_presence"].values():
        assert row["unresolved_n"] == 1
        n, successes = row["eligible_n"], row["known_meeting_criterion_n"]
        assert row["known_non_success_n"] == n - successes - 1
        np.testing.assert_allclose(row["proportion_bounds"], [successes / n, (successes + 1) / n])
    return {
        "participants": len(ids), "exact_schedule_weights": weights.tolist(),
        "complete_case_tests": [{key: item[key] for key in ("test", "n", "mean", "p", "holm_p")}
                                for item in items],
        "partial_center": {"fixed": fixed_partial["tests"][0]["status"],
                           "valid": valid_partial["tests"][0]["status"]},
        "whole_mean_missing": {"fixed": fixed_h1["status"], "valid": valid_h1["status"],
                               "discarded_draws": valid_h1["discarded_draws"],
                               "retained_mass": valid_h1["retained_assignment_mass"],
                               "conditional_p": valid_h1["conditional_p"]},
        "h2a_missing_contrast_n": one_contrast["n"],
        "below_minimum_n": below_minimum["tests"][0]["n"],
        "h2_unresolved_count": next(iter(excluded["H2_spatial_presence"].values()))["unresolved_n"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.fixture, args.output), indent=2))
