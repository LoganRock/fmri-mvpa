# B6 audit of inference and reporting

This is the baseline audit. See the [implementation follow-up](b6_follow_up.md) for subsequent decisions and updated tests.

**Review status:** Awaiting the project owner's final check. B6 is open.  
**Audit date:** 2026-11-30  
**Preregistration baseline:** `Peregistration rough draft 4.3.1.docx`, read directly from the supplied Word file. The checklist below uses §§18–24, with §§4 and 9 consulted for the H2 minimum and assignment requirements. The draft SHA-256 is `092c832e092b57874c6a664be84dd836cfc98c53ca564af4711bfe83a476b816`.  
**Code audited:** [Commit de5dd79](https://github.com/LoganRock/fmri-mvpa/commit/de5dd79125d687b939a757a2f965a5ee3f7c5828). The local `mvpa.py` tested here matches its GitHub blob `4992d4e11a6a39654110ee54af7dcae2c67b3a79`.

This audit uses synthetic inputs and direct inspection of the code. The simulated assignment schedules exercise the software. Study-level assignment and timing, qualification of the actual BOLD inputs, and the preregistered choices described in Phase 2 have separate completion criteria. The audit adds documentation and reproducible checks. The analysis implementation and draft remain at their audited versions pending review.

## Rule-to-output audit

| Draft requirement | Code and output | Conclusion |
| --- | --- | --- |
| §18 and §19. Pool one out-of-fold prediction for each of the 24 trial estimates. Use four-class or binary balanced accuracy. | [`decode()`](../mvpa.py#L203), `heldout.npz`, five `accuracy_*.nii.gz` maps. | T12 checks pooled scoring against scikit-learn and verifies one prediction per trial and the tie rule. E01 runs the actual estimator and writes the maps. The scientific choice of splits remains in B5. |
| §§18–19, 21–23. For H1, average unthresholded centers per participant and tier, then average participants equally. Keep tier-specific eligible sets fixed in all draws. | [`subject()`](../mvpa.py#L248), [`group_summary()`](../mvpa.py#L440), `results.json`, `null_summaries.npz`, `group.json`. | T01, T02, T09 and T10 match the group weighting, fixed sets, upper-tail inference and reporting. A whole missing required participant-tier mean makes the tier test unavailable. T10 shows that the valid center subset within a tier can vary by draw. See F1 for how this interacts with the draft's missing-region language. |
| §§9, 19, 21. Use experiment-constrained label assignments, fixed category-blind betas, and exact or Monte Carlo upper-tail inference. | [`assignments_for()`](../mvpa.py#L387), [`mc_or_exact()`](../mvpa.py#L240), `assignments.npz`, `run.json`. | T07 and T08 verify the unavailable configuration, exact weighted ties, independently sampled synthetic within-block schedules, deterministic draws and the plus-one correction. E01 exercises weighted exact assignments with the actual classifier. The original study's assignment law and sharp null remain B1. |
| §§18–19, 21, 23. For H2, use the same reassignment across classes and centers, with one within-participant joint maximum per draw. Retain valid class-specific scores. | [`subject()`](../mvpa.py#L248), `spatial_max` and `spatial_center_counts` in `null_summaries.npz`, four `fwer_p_*.nii.gz` maps when available. | T10 and E01 verify the joint calculation. T10 also demonstrates how partial failures change the maximum while inference remains available. See F2. |
| §§4, 18, 21–23. Describe participants with a corrected hit in at least two valid tiers. Use anatomically eligible centers for tier percentages and participants with at least two eligible tiers for group proportions. | [Tier summaries](../mvpa.py#L325) and [group presence summaries](../mvpa.py#L492) in `results.json` and `group.json`. | T03, T04 and T10 verify the denominators, minimum of 15 and an unresolved fully missing class-tier pair. T13 documents the current partial-missing case. See F3. |
| §§18–19, 21–23. Compute H2A from common valid centers within each participant and tier, average the three natural classes, and take the two prespecified directional contrasts. Report usable N, mean, SD, two-sided 95% CI, one-sided raw and Holm-adjusted p-values, skewness and influence diagnostics. | [Common-center summaries](../mvpa.py#L325), [directional group tests](../mvpa.py#L462), `results.json` and `group.json`. | T05, T06 and T10 verify the common-center rule, opposite directions, uncertainty, undefined contrasts and both-tests support criterion. The code reports leave-one-out mean ranges and treats constant contrasts as unavailable. See F4 for documenting that edge case. |
| §§19, 21–23. Require at least 15 eligible participants for the confirmatory regional tests, retain the five-test Holm family, and report unavailable p-values separately. | [`holm()`](../mvpa.py#L432), [`group_summary()`](../mvpa.py#L440), `group.json`. | T02, T03, T06, T07 and T09 verify the 14/15 boundary, unavailable statuses and support decisions. Four unavailable tests plus one raw `p = 0.01` yield one adjusted `p = 0.05` and four JSON nulls. |
| §§18–19, 22–24. Report eligibility, coverage, neighborhood size and truncation, held-out diagnostics and sensitivity analyses. | [`load_participant()`](../mvpa.py#L84), [variant settings](../mvpa.py#L585), `anatomy.json`, `run.json`, `group.json`, `results.json` and `fold_diagnostics.json`. | T01 and T03 check participant and tier counts. T10 checks confusion counts, prediction frequencies, accuracy, sensitivity and specificity, with one record per tier, task and fold. T11 checks hemisphere coverage, volume, geometry and cross-tier/strict anatomy paths. Full decoding under the sensitivity variants remains C2. See F5 and F6 for reporting and methods follow-up. |
| §§22–23. Use 24 complete trial estimates and document missing data and exclusions. | [`read_trials()`](../mvpa.py#L67), [beta validation](../mvpa.py#L147), [manifest flags and exclusions](../mvpa.py#L563), `run.json`. | Static check: the CLI excludes manifest-declared QC failures, requires six four-trial blocks with one of each class and expects 24 finite in-mask beta volumes for included participants. T12 covers missing classifier scores, and E01 supplies complete synthetic GLM inputs. Operational rules for motion, censoring, scan completeness and invalid or missing derivatives remain B2–B4 and should be tested in C2. |

## Reproducible checks and results

Run from the repository root with the dependencies in `requirements.txt`.

```bash
python -m unittest discover -s tests -p test_b6.py -v
```

| ID | Fixture and expected result | Result |
| --- | --- | --- |
| T01 | 15 participants eligible for all tiers and one eligible only for belt. Belt has 16 equally weighted participants, core and parabelt each have 15, and the belt-only participant's missing null values elsewhere are ignored. | Pass |
| T02 | One observed core mean and one belt null mean are missing. Both affected tests keep N = 15 and return unavailable p-values. Parabelt remains available. | Pass |
| T03 | Compare N = 14 and N = 15. At 15 the five tests run, forest presence is 14/15, and a participant with one tier does not change the presence denominator. | Pass |
| T04 | A missing forest class-tier pair could change one participant's two-tier status. Forest retains eligible N = 15, records one unresolved participant and leaves the proportion unavailable. Office remains available. | Pass |
| T05 | Give core and parabelt opposite pink-minus-natural values and omit one core contrast. Compare the two directed t-tests and 95% CIs with SciPy's one-sample test. Check usable N, mean, SD and diagnostic fields. | Pass |
| T06 | A constant parabelt contrast makes its test and full support unavailable. A variable contrast in the wrong direction leaves full support false. | Pass |
| T07 | Check Holm's step-down monotonicity and the five-test correction with four missing tests. Check that documented assignment unavailability suppresses H1 and H2 while H2A remains testable. | Pass |
| T08 | Include ties and duplicate draws. Expect exact weighted p = 0.70, a Monte Carlo p = 0.75 in the three-draw example, and a minimum of 1/10,001 for 10,000 draws. Verify repeatable schedule generation with one instance of each class per block and rejection of unverified assignment. | Pass |
| T09 | Change the exact upper-tail mass from 0.005 to 0.20. H1 support is true only in the first case after Holm. | Pass |
| T10 | Inject hand-calculated scores and predictions into the participant aggregation. Check pooled center means, common-center coverage, class-specific validity, the spatial percentage denominator, joint maxima `[0.99, 0.91]`, corrected map values, and detection of an entirely missing null maximum. Force one partial failure and verify that the second maximum drops from 0.91 to 0.81 while spatial inference stays available. | Pass for audited implementation. Partial-failure policy is F2. |
| T11 | Use adjacent tier masks on a 2.4 mm grid. Verify the unmasked 33-voxel sphere, mask volume, hemisphere counts, truncation, more coverage in the cross-tier variant and less under the stricter threshold. | Pass |
| T12 | Inject predictions from disjoint train and test indices. Compare the retained 24 predictions with independent balanced-accuracy calculations. Force all candidate fits to fail and check missing score and predictions. | Pass |
| T13 | With one forest hit and an incompletely scored second tier, confirm the current output counts the participant as resolved and reports 14/15. | Pass for audited implementation. Partial-failure policy is F3. |
| E01 | Run the existing synthetic example with a real GLM and nested logistic regression. Require completion, five accuracy maps, four corrected maps, three exact assignments and five unavailable regional group tests at N = 1. | Pass. Draw weights were 0.40, 0.25 and 0.35. Joint maxima were 1.00, 0.83333 and 0.83333. |

The first suite run exposed two fixture issues. The exact-test weights needed NumPy arrays, as the production caller supplies, and an absent size-33 histogram bin represents zero centers. After correcting the fixtures, all 13 test methods passed.

T01–T09 and T13 use fabricated participant-level summaries. T10 and T12 inject controlled classifier outputs to isolate aggregation and failure behavior. T11 uses real synthetic NIfTI masks. E01 uses the actual modeling code:

```bash
work=$(mktemp -d)
python examples/make_synthetic_data.py "$work/inputs"
python lss.py "$work/inputs/lss.json" "$work/inputs/betas"
python mvpa.py "$work/inputs/manifest.json" "$work/outputs" --phase inference
```

Inspect `outputs/COMPLETE`, `assignments.npz`, `group.json` and `toy/null_summaries.npz` and count the maps under `toy/`. The audit ran with Python 3.12, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, Nilearn 0.12.1 and NiBabel 5.5.0. The 10,000-draw check generated schedules and evaluated the tail formula. Production-size refitting, the full sensitivity runs, the actual randomization mechanism and released data are outside these results.

## Follow-up decisions and implementation tasks

| ID | Finding | Task to resolve |
| --- | --- | --- |
| F1 | H1 fixes eligible participants and requires a regional mean for all of them in every draw. When some centers fail, their mean can use a different subset of centers by draw. The draft fixes the missing-region pattern and refers to valid centers. | **B6 and C1:** Clarify that distinction in §§19 and 23. If a fixed center family is intended as well, specify the rule and test it on T10's 2-versus-1-center example. |
| F2 | H2 currently maximizes over finite scores in each draw. One failed null fit can lower a draw's maximum and potentially lower corrected p-values. A single finite score is sufficient for a draw to count as resolved. | **B6 and C1:** Specify a failure rule consistent with §21's joint family. A conservative option for review is to set the draw maximum to the upper bound of 1 for an unresolved eligible pair, or withhold the affected participant's spatial inference. Preserve class-specific missing observed scores and add a regression check for the selected rule. |
| F3 | The H2 presence summary withholds a proportion when a wholly missing class-tier pair could change two-tier status. A partially missing tier with no hit is treated as resolved. The draft gives the anatomical denominator but does not address partial failure explicitly. | **B6 and C1:** Specify in §23 when presence is unresolved if a tier has missing scores, and how the eligible denominator and known success count are presented. Extend T04 and T13 for the agreed rule. |
| F4 | H2A marks constant or practically constant contrasts unavailable, with a range tolerance of `1e-12`. The draft does not explicitly describe the action when the t statistic is undefined. | **B6:** Record the zero-variance rule with the existing unavailable-test policy and confirm the intended treatment of the numerical tolerance. |
| F5 | The code reports observed fit counts, distinct null fit counts, missing center counts and atlas QC notes. It has no structured field for counts of ambiguous or excluded parcels or voxels. The output also provides fold-level values but no separate dispersion statistic. | **B4, B6 and C1:** Decide which upstream mask-QC fields are needed and how they will be carried into reporting. Specify whether the fold table alone is sufficient or whether a range or SD will be reported. |
| F6 | The draft attributes image masking and neighborhood assignment to Nilearn. The alpha uses Nilearn to mask images and SciPy to build native-affine neighborhoods. Cross-tier features are limited to registration-QC-passing tier voxels even though §24 describes the combined auditory mask. | **B4 and C1:** Harmonize the software description and cross-tier feature mask once the intended QC rule is confirmed. Verify the final variants under C2. |

## Final review before closing B6

Review the rule-to-output table and confirm whether the follow-ups capture the intended draft decisions. In particular, decide how H2 handles a partially unresolved null draw and a partially scored observed tier. After your review, save the next numbered draft with a dated B6 version-history entry and link the evidence before checking B6 off in [next_steps.md](../next_steps.md).
