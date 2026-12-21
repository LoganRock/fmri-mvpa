# Synthetic results-report validation

The planned release is Jülich-Brain v3.0, confirmed December 21, 2026. This matches the release recorded in [the atlas configuration](../atlas.example.json) and the preregistration. The tests below used simulated data and artificial maps for the same 16 parcel keys. Intake still requires checking the actual release, exact matching template variant, probability scale and parcel files.

The primary check used the 16-participant [synthetic group fixture](group_inference_validation.md). The cross-tier and strict checks ran full exact inference on the one-participant smoke fixture with the fixed-center mode selected. Each variant generated an independent HTML and group-map report.

| Check | Verified result |
| --- | --- |
| Confusion matrices | Reconstructed all 240 participant-by-tier-by-task count matrices directly from the held-out labels and predictions. Recomputed participant-weighted balanced accuracy, sensitivity and specificity summaries from those counts. Axis labels stayed visible when the first tier was unavailable. |
| RQ2 plots | Recomputed all 192 regional sound scores from held-out predictions on centers common to all four classes. Checked all 32 paired H2A comparisons and every sound-by-tier descriptive summary. |
| Regional inference | Independently recomputed the three weighted exact H1 tails, both H2A t-tests and confidence intervals, and all five Holm-adjusted p values. Compared the results with the CSV and analysis JSON. |
| H2 presence | Reconstructed category-wise counts and bounds from native corrected spatial maps. The regression fixture also checked reporting with unresolved cases. |
| Group maps | Compared all output voxels with the independently specified synthetic labels, including NaN background and unavailable tests. Verified the reference affine and spatial units. The report regression test rejected a shifted label grid. Manually inspected the synthetic brain and box-plot figures. |
| Report delivery | All three variants generated nine numbered figures, four numbered tables and 20 working local asset links, with the correct variant in the heading. The tiny sensitivity fixture labeled regional tests unavailable, as expected from its sample size. |

All 29 repository tests passed. The synthetic tests exercise the reporting logic and the existing pipeline. E2 and E3 retain the real study atlas, study-server rendering, and production result checks.
