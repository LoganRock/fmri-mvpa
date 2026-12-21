"""Render readable reports from completed MVPA results without rerunning analysis."""

import argparse
from collections import defaultdict
import csv
from html import escape
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np

from atlas_native import (PARCEL_GROUPS, SIDES, assign_labels, check_grid,
                          load_volume, probabilities)
from mvpa import CLASSES, TIERS, describe, digest

DISPLAY = ("Forest", "Underwater", "Office", "Pink noise")
TEST_NAMES = {
    "H1_core": "H1 · Core",
    "H1_belt": "H1 · Lateral belt",
    "H1_parabelt": "H1 · Parabelt",
    "H2A_core": "H2A · Core, pink noise minus natural sounds",
    "H2A_parabelt": "H2A · Parabelt, natural sounds minus pink noise",
}


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def table(headers, rows):
    def cell(value, tag):
        label = escape(str(value))
        if tag == "th" and value in ("M", "SD", "N", "Raw p", "Holm p", "t (df)"):
            labels = {"Raw p": "Raw <em>p</em>", "Holm p": "Holm <em>p</em>",
                      "t (df)": "<em>t</em> (<em>df</em>)"}
            label = labels.get(value, f"<em>{label}</em>")
        return f"<{tag}>{label}</{tag}>"

    def row(values, tag):
        return "<tr>" + "".join(cell(value, tag) for value in values) + "</tr>"
    return ("<table><thead>" + row(headers, "th") + "</thead><tbody>"
            + "".join(row(values, "td") for values in rows) + "</tbody></table>")


def caption(kind, number, title):
    return f"<p class='number'><strong>{kind} {number}</strong></p><p><em>{escape(title)}</em></p>"


def figure(number, title, name, note):
    return (f"<figure>{caption('Figure', number, title)}"
            f"<img src='{name}' alt='{escape(title)}'>"
            f"<figcaption><em>Note.</em> {escape(note)}</figcaption></figure>")


def p_fmt(value):
    if value is None:
        return "—"
    return "< .001" if value < .001 else f"{value:.3f}".removeprefix("0")


def fmt(value):
    if value is None:
        return "—"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def inference_tables(group, alpha, out):
    tests = []
    for result in group["tests"]:
        descriptive = (result.get("observed_descriptive") or result.get("descriptive") or {})
        low, high = result.get("ci95") or (None, None)
        diagnostic = result["test"].startswith("H1_") and group["h1_mode"] == "valid_draws"
        p = result["holm_p"] if result["status"] == "available" and not diagnostic else None
        raw_p = result["p"] if p is not None else None
        if diagnostic:
            raw_p = result.get("conditional_p", result["p"])
        tests.append({
            "test": TEST_NAMES[result["test"]],
            "eligible_n": result.get("anatomically_eligible_n", result["n"]),
            "descriptive_n": descriptive.get("n", 0),
            "mean": descriptive.get("mean"), "sd": descriptive.get("sd"),
            "median": descriptive.get("median"), "min": descriptive.get("min"),
            "max": descriptive.get("max"), "ci95_low": low, "ci95_high": high,
            "t": result.get("t"), "df": result.get("df"), "cohen_dz": result.get("cohen_dz"),
            "raw_p": raw_p,
            "holm_p": p, "holm_decision": ("Diagnostic only" if diagnostic else
                                           "Unavailable" if p is None else
                                           "Significant" if p <= alpha else "Above threshold"),
            "status": result["status"].replace("_", " "),
        })
    presence = []
    for category, label in zip(CLASSES, DISPLAY):
        result = group["H2_spatial_presence"][category]
        low, high = result["proportion_bounds"] or (None, None)
        presence.append({"category": label, "eligible_n": result["eligible_n"],
                         "known_successes": result["known_meeting_criterion_n"],
                         "known_non_successes": result["known_non_success_n"],
                         "unresolved": result["unresolved_n"], "lower_bound": low,
                         "upper_bound": high, "minimum_n_met": result["minimum_n_met"]})
    write_csv(out / "group_tests.csv", list(tests[0]), tests)
    write_csv(out / "h2_presence.csv", list(presence[0]), presence)
    def display_row(row):
        statistic = "—" if row["t"] is None else f"{row['t']:.2f} ({row['df']})"
        interval = ("—" if row["ci95_low"] is None else
                    f"[{row['ci95_low']:.3f}, {row['ci95_high']:.3f}]")
        decision = (row["status"].capitalize() if row["holm_decision"] == "Unavailable"
                    else row["holm_decision"])
        return (row["test"], row["eligible_n"], row["descriptive_n"], fmt(row["mean"]),
                fmt(row["sd"]), interval, statistic, fmt(row["cohen_dz"]),
                p_fmt(row["raw_p"]), p_fmt(row["holm_p"]), decision)

    return (
        "<h2>Regional tests</h2><p>H1 means are balanced accuracy. H2A means are differences in "
        "balanced accuracy. Descriptive N counts available scores. The interval columns apply "
        "to H2A.</p><p><a href='group_tests.csv'>Group tests and descriptive statistics (CSV)</a></p>"
        + caption("Table", 1, "Regional Inference and Descriptive Statistics")
        + table(("Test", "Eligible N", "Descriptive N", "M", "SD", "95% CI",
                 "t (df)", "Cohen’s dz", "Raw p", "Holm p", "Decision"),
                (display_row(row) for row in tests))
        + f"<p><em>Note.</em> Holm significance uses familywise α = {p_fmt(alpha)}. "
           "Each tier has its own eligibility set.</p>"
        + "<h2>H2 spatial presence</h2><p>Presence requires a corrected hit in at least two "
          "eligible tiers. Bounds use the full eligible participant denominator.</p>"
          "<p><a href='h2_presence.csv'>Spatial presence (CSV)</a></p>"
        + caption("Table", 2, "Participant-Level Spatial Presence by Sound Category")
        + table(("Category", "Eligible N", "Successes", "Non-successes", "Unresolved",
                 "Lower bound", "Upper bound", "Minimum N met"),
                ([fmt(value) for value in row.values()] for row in presence))
    )


def participant_matrices(results, ids):
    grouped = defaultdict(list)
    for participant in ids:
        by_task = {}
        for row in read_json(results / participant / "fold_diagnostics.json"):
            key = row["tier"], row["task"]
            if key not in by_task:
                by_task[key] = np.zeros((4, 4) if key[1] == "four_class" else (2, 2),
                                        dtype=np.int64)
            by_task[key] += np.asarray(row["confusion"], dtype=np.int64)
        for key, counts in by_task.items():
            totals = counts.sum(axis=1, keepdims=True)
            if np.all(totals > 0):
                grouped[key].append((participant, counts, counts / totals))
    return grouped


def confusion_panels(results, ids, out):
    matrices = participant_matrices(results, ids)
    counts_csv, summary = [], []
    links = []
    for number, task in enumerate(("four_class", *CLASSES), 1):
        title = ("Four-Class Confusion Matrices by Auditory Tier" if task == "four_class"
                 else f"{DISPLAY[CLASSES.index(task)]} Versus Other Sounds by Auditory Tier")
        labels = DISPLAY if task == "four_class" else ("Other sounds", "Target sound")
        fig, axes = plt.subplots(1, len(TIERS), figsize=(12, 4.6), layout="constrained",
                                 sharex=True, sharey=True)
        first_populated = next((tier for tier in TIERS if matrices[tier, task]), None)
        for tier, ax in zip(TIERS, axes):
            records = matrices[tier, task]
            label = "Lateral belt" if tier == "belt" else tier.capitalize()
            ax.set_title(f"{label} (N = {len(records)})")
            if not records:
                ax.text(.5, .5, "Unavailable", transform=ax.transAxes, ha="center", va="center")
                ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
                continue
            normalized = np.stack([r[2] for r in records])
            mean = normalized.mean(axis=0)
            ax.imshow(mean, vmin=0, vmax=1, cmap="Blues")
            ax.set_xticks(range(len(labels)), labels, rotation=32, ha="right")
            ax.set_yticks(range(len(labels)), labels)
            ax.tick_params(labelleft=tier == first_populated)
            for (i, j), value in np.ndenumerate(mean):
                ax.text(j, i, f"{value:.0%}", ha="center", va="center",
                        color="white" if value > .55 else "#16243a")
            diag = np.diagonal(normalized, axis1=1, axis2=2)
            metrics = {"balanced_accuracy": diag.mean(axis=1)}
            if task != "four_class":
                metrics.update(sensitivity=diag[:, 1], specificity=diag[:, 0])
            for name, values in metrics.items():
                summary.append({"tier": tier, "task": task, "metric": name, **describe(values)})
            for participant, counts, rates in records:
                for (i, j), count in np.ndenumerate(counts):
                    counts_csv.append({"participant": participant, "tier": tier, "task": task,
                                       "actual": labels[i], "predicted": labels[j],
                                       "count": count, "within_participant_row_fraction": rates[i, j]})
        fig.supxlabel("Predicted label")
        fig.supylabel("Actual label")
        name = f"confusion_{task}.png"
        fig.savefig(out / name, dpi=150)
        plt.close(fig)
        links.append(figure(number, title, name, "Cells show the mean of participant-level row percentages. N is the number of participants contributing to the displayed task and tier."))
    write_csv(out / "confusion_counts.csv", ("participant", "tier", "task", "actual", "predicted",
                                             "count", "within_participant_row_fraction"), counts_csv)
    fields = ("tier", "task", "metric", "n", "mean", "sd", "median", "min", "max")
    write_csv(out / "decoding_descriptives.csv", fields, summary)
    return ("<h2>Held-out confusion matrices</h2><p>Each row contains percentages for the actual "
            "label. The report pools held-out counts across centers and folds within a participant "
            "and tier, normalizes each participant’s rows, then averages participants equally. "
            "These are descriptive summaries of searchlight predictions.</p>"
            "<p><a href='confusion_counts.csv'>Participant confusion counts (CSV)</a> · "
            "<a href='decoding_descriptives.csv'>Balanced accuracy, sensitivity and specificity (CSV)</a></p>"
            + caption("Table", 3, "Held-Out Decoding Performance by Auditory Tier and Task")
            + table(("Tier", "Task", "Metric", "N", "M", "SD", "Median", "Min", "Max"),
                    ([fmt(r[key]) for key in fields] for r in summary))
            + "".join(links))


def rq2_plots(results, ids, out):
    by_tier = {tier: [] for tier in TIERS}
    for participant in ids:
        for region in read_json(results / participant / "results.json")["regions"]:
            means = region["ovr_common_center_means"]
            if region["eligible"] and means is not None:
                by_tier[region["tier"]].append((participant, [means[sound] for sound in CLASSES]))
    scores, contrasts, summary = [], [], []
    for tier, records in by_tier.items():
        if records:
            data = np.asarray([values for _, values in records])
            for sound, values in zip(DISPLAY, data.T):
                summary.append({"tier": tier, "sound": sound, **describe(values)})
        for participant, values in records:
            scores.extend({"participant": participant, "tier": tier, "sound": label,
                           "balanced_accuracy": value}
                          for label, value in zip(DISPLAY, values))
            if tier in ("core", "parabelt"):
                natural, pink = float(np.mean(values[:3])), values[3]
                contrasts.append({"participant": participant, "tier": tier, "pink_noise": pink,
                                  "natural_mean": natural, "directional_difference":
                                  pink - natural if tier == "core" else natural - pink})
    write_csv(out / "rq2_participant_scores.csv",
              ("participant", "tier", "sound", "balanced_accuracy"), scores)
    write_csv(out / "h2a_participant_contrasts.csv",
              ("participant", "tier", "pink_noise", "natural_mean", "directional_difference"),
              contrasts)

    fields = ("tier", "sound", "n", "mean", "sd", "median", "min", "max")
    write_csv(out / "rq2_descriptives.csv", fields, summary)
    plots = []
    for number, tiers, paired, name, title in (
        (6, TIERS, False, "rq2_sounds.png", "One-Versus-Rest Balanced Accuracy by Sound and Auditory Tier"),
        (7, ("core", "parabelt"), True, "h2a_comparisons.png", "Planned Pink-Noise and Natural-Sound Comparisons"),
    ):
        fig, axes = plt.subplots(1, len(tiers), figsize=(4.25 * len(tiers), 4.5),
                                 layout="constrained", sharey=True)
        labels = ("Pink noise", "Natural-sound mean") if paired else DISPLAY
        positions = np.arange(1, len(labels) + 1)
        for tier, ax in zip(tiers, axes):
            records = by_tier[tier]
            label = "Lateral belt" if tier == "belt" else tier.capitalize()
            ax.set_title(f"{label} (N = {len(records)})")
            ax.set_xticks(positions, labels, rotation=22, ha="right")
            ax.set_xlim(.45, len(labels) + .55)
            ax.set_ylim(-.02, 1.02)
            ax.axhline(.5, color="0.5", linestyle="--", linewidth=1)
            ax.spines[["top", "right"]].set_visible(False)
            if not records:
                ax.text(.5, .65, "Unavailable", transform=ax.transAxes, ha="center")
                continue
            values = np.asarray([row for _, row in records])
            jitter = np.linspace(-.08, .08, len(records)) if len(records) > 1 else np.zeros(1)
            if paired:
                values = np.column_stack([values[:, 3], values[:, :3].mean(axis=1)])
                ax.plot(positions[:, None] + jitter, values.T, color="0.67", linewidth=.6, alpha=.45)
            ax.boxplot(values, positions=positions, widths=.55, showfliers=False,
                       manage_ticks=False, medianprops={"color": "#16436d", "linewidth": 1.6})
            for x, column in zip(positions, values.T):
                ax.scatter(x + jitter, column, color="#16436d", s=13, alpha=.65, zorder=3)
        fig.supylabel("Balanced accuracy")
        fig.savefig(out / name, dpi=170)
        plt.close(fig)
        note = ("Each dot represents one participant’s regional mean over shared eligible centers. "
                "Boxes span the interquartile range, the center line is the median, and whiskers "
                "extend to the most extreme values within 1.5 times the interquartile range. "
                "The dashed line marks nominal chance (.50).")
        if paired:
            note += " Gray lines connect paired scores. The natural-sound mean weights forest, underwater, and office equally."
        plots.append(figure(number, title, name, note))
    return ("<h2>RQ2 score distributions</h2>"
            "<p><a href='rq2_participant_scores.csv'>Participant scores (CSV)</a> · "
            "<a href='h2a_participant_contrasts.csv'>Paired contrasts (CSV)</a> · "
            "<a href='rq2_descriptives.csv'>Sound-by-tier descriptive statistics (CSV)</a></p>"
            + caption("Table", 4, "Common-Center Balanced Accuracy by Auditory Tier and Sound")
            + table(("Tier", "Sound", "N", "M", "SD", "Median", "Min", "Max"),
                    ([fmt(row[field]) for field in fields] for row in summary))
            + "".join(plots))


def atlas_display(config):
    """Label template-space parcel maps for a regional display."""
    spec = read_json(config)
    base = config.resolve().parent
    template = load_volume(base / spec["atlas_template"])
    scale = float(spec["probability_scale"])
    threshold = float(spec["probability_threshold"])
    tie = float(spec["tie_tolerance"])
    if (scale not in (1, 100) or not 0 < threshold <= 1 or not 0 <= tie < 1
            or not spec["atlas_release"].strip() or not spec["template_space"].strip()
            or spec["template_space"].startswith("REPLACE_")):
        raise ValueError("Specify the atlas release, matching template, scale, threshold and tie rule")
    expected = {f"{side}:{parcel}" for side in SIDES for group in PARCEL_GROUPS for parcel in group}
    if set(spec["parcels"]) != expected:
        raise ValueError("Atlas parcels must include the expected hemisphere-specific keys")
    maxima = np.zeros((6, *template.shape), dtype=np.float32)
    incomplete = []
    used = [base / spec["atlas_template"], config]
    for tier, group in enumerate(PARCEL_GROUPS):
        for hemisphere, side in enumerate(SIDES):
            maximum = maxima[2 * tier + hemisphere]
            for parcel in group:
                key = f"{side}:{parcel}"
                filename = spec["parcels"][key]
                if filename is None:
                    incomplete.append(tier + 1)
                    continue
                path = base / filename
                parcel_map = load_volume(path)
                check_grid(parcel_map, template, key)
                np.maximum(maximum, probabilities(parcel_map, scale), out=maximum)
                used.append(path)
    keys, _, _ = assign_labels(maxima, np.ones(template.shape, dtype=bool), threshold, tie)
    keys[np.isin(keys, incomplete)] = 0
    display = nib.Nifti1Image(keys, template.affine, template.header.copy())
    space = f'{spec["template_space"]} · {spec["atlas_release"]}'
    return template, display, space, used


def group_maps(group, alpha, out, *, atlas=None, template=None, tiers=None, space=None):
    if atlas is not None:
        reference, label_image, space, inputs = atlas_display(atlas)
    else:
        inputs = [template, tiers]
        reference, label_image = map(load_volume, inputs)
        check_grid(label_image, reference, "Group-space tier labels")
    keys = np.asarray(label_image.dataobj)
    if not np.isin(keys, (0, 1, 2, 3)).all() or not np.any(keys):
        raise ValueError("Group tiers must use 0 outside the atlas and 1–3 for core, belt and parabelt")
    tests = {result["test"]: result for result in group["tests"]}
    rows, figures = [], []
    canonical = nib.as_closest_canonical(reference)
    background = canonical.get_fdata(dtype=np.float32)
    zooms = canonical.header.get_zooms()[:3]
    for number, family, mapped_tiers in (
        (8, "H1", TIERS), (9, "H2A", ("core", "parabelt")),
    ):
        values = np.full(keys.shape, np.nan, dtype=np.float32)
        status = np.zeros(keys.shape, dtype=np.uint8)
        for tier in mapped_tiers:
            result = tests[f"{family}_{tier}"]
            p = result["holm_p"] if result["status"] == "available" else None
            mask = keys == TIERS.index(tier) + 1
            if p is not None and not np.any(mask):
                raise ValueError(f"Group-space labels lack the tested {tier} tier")
            status[mask] = 1 if p is None else 2 if p > alpha else 3
            if p is not None:
                values[mask] = p
            rows.append({"family": family, "tier": tier, "holm_p": p,
                         "status": result["status"], "mapped_voxels": int(mask.sum())})
        basename = f"{family.lower()}_holm_p"
        header = reference.header.copy()
        header.set_data_dtype(np.float32)
        header.set_intent("none", name="Holm regional")
        nib.save(nib.Nifti1Image(values, reference.affine, header), out / f"{basename}.nii.gz")

        image = nib.as_closest_canonical(nib.Nifti1Image(status, reference.affine))
        data = np.asarray(image.dataobj)
        fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
        colors = ListedColormap(["#a7a7a7", "#88acd0", "#ab3c28"])
        norm = BoundaryNorm([.5, 1.5, 2.5, 3.5], colors.N)
        for axis, ax, plane in zip(range(3), axes, ("Sagittal", "Coronal", "Axial")):
            across = tuple(i for i in range(3) if i != axis)
            counts = np.count_nonzero(data, axis=across)
            idx = int(np.argmax(counts)) if counts.any() else data.shape[axis] // 2
            base = np.take(background, idx, axis=axis).T
            overlay = np.take(data, idx, axis=axis).T
            aspect = zooms[across[1]] / zooms[across[0]]
            ax.imshow(base, cmap="gray", origin="lower", aspect=aspect, interpolation="nearest")
            ax.imshow(np.ma.masked_equal(overlay, 0), cmap=colors, norm=norm, origin="lower",
                      aspect=aspect, interpolation="nearest", alpha=.82)
            ax.set_title(plane)
            ax.set_axis_off()
            if axis != 0:
                ax.text(.03, .94, "L", transform=ax.transAxes, color="white")
                ax.text(.97, .94, "R", ha="right", transform=ax.transAxes, color="white")
        handles = [Patch(color=color, label=label) for color, label in zip(
            colors.colors, ("Unavailable", "Above threshold", "Holm significant"))]
        fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
        name = f"{basename}.png"
        fig.savefig(out / name, dpi=170)
        plt.close(fig)
        title = f"{family} Holm-Adjusted Regional Results in Group Space"
        figures.append(figure(number, title, name,
                              "Each color covers an atlas tier and represents one regional test. "
                              "Red indicates significance, blue indicates a p value above the threshold, "
                              "and gray indicates an unavailable test. Slices maximize displayed tier coverage."))
    write_csv(out / "group_map_tests.csv", list(rows[0]), rows)
    provenance = {"template_space": space, "tier_labels": dict(enumerate(TIERS, 1)),
                  "input_sha256": {str(path): digest(path) for path in inputs},
                  "alpha": alpha, "statistical_unit": "atlas tier"}
    (out / "group_map_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return ("<h2>Holm-adjusted regional brain maps</h2><p>" + escape(space) +
            "</p><p>Each NIfTI paints the unrounded adjusted p value across its atlas tier. "
            "The spatial scale of inference is the tier. Missing and outside-tier voxels are NaN. "
            "H2 uses participant-level spatial correction and is summarized separately.</p>"
            "<p><a href='h1_holm_p.nii.gz'>H1 NIfTI</a> · <a href='h2a_holm_p.nii.gz'>H2A NIfTI</a>"
            " · <a href='group_map_tests.csv'>Map values (CSV)</a> · "
            "<a href='group_map_provenance.json'>Map provenance (JSON)</a></p>" + "".join(figures))


def write_report(results, out, **map_inputs):
    if not (results / "COMPLETE").is_file():
        raise ValueError("Use a completed observed or inference results directory")
    run = read_json(results / "run.json")
    if run["phase"] not in ("observed", "inference"):
        raise ValueError("Reports require an observed or inference run")
    group = read_json(results / "group.json")
    ids = run["participant_ids"]
    if any(not isinstance(i, str) or Path(i).name != i or i in (".", "..") for i in ids):
        raise ValueError("Invalid participant identifier in run metadata")
    alpha = run.get("family_alpha", .05)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mvpa-report-", dir=out.parent) as directory:
        staging = Path(directory) / "report"
        staging.mkdir()
        content = inference_tables(group, alpha, staging)
        content += confusion_panels(results, ids, staging)
        content += rq2_plots(results, ids, staging)
        if map_inputs.get("atlas") or map_inputs.get("template"):
            if run["phase"] != "inference" or group["h1_mode"] != "fixed_centers":
                raise ValueError("Holm maps require an inference run using the primary fixed-center H1 mode")
            content += group_maps(group, alpha, staging, **map_inputs)
        (staging / "index.html").write_text(
            "<!doctype html><html lang='en'><meta charset='utf-8'>"
            "<title>Auditory MVPA Results</title><style>"
            "body{font:16px Georgia,serif;margin:2rem auto;padding:0 1rem;max-width:1130px;color:#202125}"
            "table{border-collapse:collapse;border-block:1px solid;margin:1rem 0 2rem;width:100%}"
            "thead{border-bottom:1px solid}td,th{padding:.45rem .55rem;text-align:center}"
            "td:first-child,th:first-child{text-align:left}h2{margin-top:2rem}"
            "figure{margin:2rem 0}img{width:100%;height:auto}figcaption{margin-top:.5rem}"
            ".number{margin:1.5rem 0 0}.number+p{margin:.3rem 0 1rem}a{color:#174779}"
            "@media print{figure,table{break-inside:avoid}a{color:inherit}}"
            "</style><main><h1>Auditory MVPA Results</h1>"
            f"<p>Phase: {escape(run['phase'])} · Analysis variant: {escape(run['variant'])} · "
            f"Participants processed: {len(ids)}</p>{content}</main></html>", encoding="utf-8")
        staging.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    map_sources = parser.add_mutually_exclusive_group()
    map_sources.add_argument("--group-atlas", type=Path, help="Verified atlas configuration")
    map_sources.add_argument("--group-template", type=Path, help="3D common-space brain template")
    parser.add_argument("--group-tiers", type=Path, help="Tier label NIfTI on the group template grid")
    parser.add_argument("--group-space", help="Exact common-space template version")
    args = parser.parse_args()
    if ((args.group_template and not (args.group_tiers and args.group_space and args.group_space.strip()))
            or (not args.group_template and (args.group_tiers or args.group_space))):
        parser.error("Use --group-template, --group-tiers and --group-space together")
    try:
        write_report(args.results, args.output, atlas=args.group_atlas, template=args.group_template,
                     tiers=args.group_tiers, space=args.group_space)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Report failed: {error}\n")


if __name__ == "__main__":
    main()
