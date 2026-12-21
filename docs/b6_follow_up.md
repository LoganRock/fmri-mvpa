# B6 implementation follow-up

**Status** Review accepted. The updates are recorded in [preregistration draft 4.3.2](https://chatgpt.com/library?file_id=libfile_c3071037fd4c8191a7a3973d970d968b&account_id=personal). The choice of primary H1 mode is tracked as B6a.  
**Baseline** Preregistration draft 4.3.1 and the [original B6 audit](b6_audit.md).  
**Date** 2026-11-30

| Audit item | Implementation and reporting |
| --- | --- |
| F1 · H1 valid draws | `h1_mode: "valid_draws"` holds the eligible participant set fixed. Each participant-tier mean uses finite searchlight scores. A joint draw is retained for a tier only when every eligible participant has a finite mean. Report total, valid and discarded draws. Renormalize retained assignment probabilities in exact mode and report retained probability mass. If any draw is discarded, label the result `conditional_valid_draws`. Valid-draw H1 p-values remain diagnostic and stay outside confirmatory Holm and support calculations. Conditioning on fit success needs justification before confirmatory use. |
| F1 · H1 fixed centers | `h1_mode: "fixed_centers"` uses the anatomy/QC-defined eligible centers in both observed and reassigned data. An unavailable required center makes the tier test unavailable. Complete draws use the original probability law. `main` defaults to `unselected` until B6a is resolved. |
| F2 · H2 null fits | For training folds missing any required class, record the failure before calling the solver. For failed fits, record convergence warnings, perfect training prediction as a separation clue, constant columns (including all-constant designs), nonfinite coefficients and numerical errors where applicable. These flags may overlap. The existing 1,000/5,000-iteration attempts use identical settings apart from the iteration limit. Constant columns alone do not invalidate a successful fit. For each draw with an unresolved eligible center–class score, use 1.0 as an upper bound on the joint null maximum. Keep the draw and its weight. Keep missing observed scores missing. The NPZ records which draws used the bound and JSON reports their count and fit diagnostics. |
| F3 · H2 descriptive presence | A participant is a known success once two eligible tiers have corrected hits. With fewer than two confirmed hits, treat the case as unresolved when missing scores could supply the remaining hit or hits. A participant whose spatial inference is unavailable is also unresolved. Report known successes, known non-successes and unresolved cases against the full eligible denominator. Bounds are `successes/N` to `(successes + unresolved)/N`. These are descriptive identification bounds. Report whether the draft's minimum of 15 is met. |
| F4 · Undefined H2A tests | Retain the existing unavailable-test rule when the contrast range is at most `1e-12`. |
| F5 · Descriptives | `fold_summary.json` reports usable fold count, mean, sample SD, median, minimum and maximum for balanced accuracy and binary sensitivity and specificity. Existing fold confusion matrices and prediction frequencies remain available. Group H1 and H2A provide count, mean, sample SD, median and range endpoints. H2A provides the two-sided 95% CI, t, df, Cohen's dz, raw and adjusted p-values when available, plus the existing skewness and leave-one-out diagnostics. Group H1 continues to report a randomization p-value where applicable. Structured upstream atlas-QC fields remain a B4 decision. |
| F6 · Cross-tier features | Retain only feature voxels from tiers that passed registration QC in the cross-tier sensitivity analysis. Nilearn applies the image mask and SciPy builds the native-affine neighborhoods. |

## Verification

Run from the repository root with `python -m unittest discover -s tests -p test_b6.py -v`. The original 13 synthetic checks were updated where policies changed. Two checks were added. All 15 passed. The end-to-end synthetic run used the actual GLM and logistic regression. It produced five accuracy maps, four corrected maps, fold summaries and five unavailable group tests at N = 1. The first end-to-end attempt exposed a missing eligible-center count in the participant output. The count was added, and T10 now checks it directly.

| Check | Expected behavior |
| --- | --- |
| T02, T07, T14 | H1 reports discarded draws and conditional probability mass, keeps conditional p-values out of Holm, withholds a fixed-center result if observed or reassigned centers fail, and reports H1 as unselected on the default path. |
| T03, T04, T07, T13 | H2 preserves the full denominator. A partly scored tier, an entirely missing tier, or unavailable inference yields bounds when it leaves presence unresolved. The output distinguishes known non-successes and records the 15-participant threshold. |
| T05, T06, T10 | H2A matches the independent directional t-test, retains the constant-contrast rule, and reports t, df and dz. Fold sample SD matches the independent calculation. |
| T10, T15 | A partially failed or wholly failed draw uses the 1.0 upper bound. Missing training classes, convergence warning, perfect training prediction and constant-column flags are observable. An otherwise successful all-constant fit stays usable. |
| T11 | Allowing only registration-passed tiers in the cross-tier variant excludes a failed neighboring tier's features. |

## Draft 4.3.2 changes

- **§18** Specify H2 known success, known non-success and unresolved counts and bounds against the full eligible denominator. Keep the tier percentage denominator and common-center definition.
- **§19** State how required classes, convergence and constant features are checked. Describe the H2 draw ceiling and reported diagnostics. Specify fold dispersion, H2A test reporting and constant-contrast handling.
- **§§19 and 21** Record the final H1 center and draw rule after B6a. Preserve the fixed eligible participant sets and the fixed confirmatory Holm family.
- **§23** Refer back to the H2 bounds and null-draw rule where missing fits are discussed.
- **§24** Specify that cross-tier feature voxels must come from registration-QC-passing tiers. In §19 attribute image masking to Nilearn and native-affine neighborhoods to SciPy.

Draft 4.3.2 records these decisions in its dated B6 version entry. The comparative H1 test, final protocol decisions and full production workload remain separate milestones.
