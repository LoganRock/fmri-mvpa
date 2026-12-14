# H1 decision and pipeline validation

## Primary H1 analysis

Use `h1_mode: "fixed_centers"`. Fix participant eligibility and anatomical centers for each tier before decoding. Compute the same regional means from the observed assignment and every exact or sampled assignment. Preserve the verified joint law and its original weights. If a required score remains missing after the fit retry, mark that H1 tier unavailable. Keep its slot in the five-test Holm family.

The fixed-center choice keeps H1's anatomical target constant and avoids replacing the assignment law with an unverified distribution conditional on successful fits. Randomization validity still depends on the original assignment law and a defensible sharp null. Properly specified conditional randomization tests can be valid, but the conditioning rule and its assignment distribution need separate justification. The valid-draw mode is a diagnostic for this study. Its regional means can use different centers even when every draw remains finite. If a regional mean is undefined, that mode reports its conditional tail and retained exact mass separately. The stricter primary rule can leave H1 unavailable when a required score fails, particularly in a large Monte Carlo run.

This decision applies design-based principles described by [Hemerik and Goeman (2018)](https://doi.org/10.1007/s11749-017-0571-1), [Branson and Bind (2019)](https://doi.org/10.1177/0962280218756689), and the neuroimaging exchangeability guidance in [Winkler et al. (2014)](https://doi.org/10.1016/j.neuroimage.2014.01.060). [Preregistration draft 4.3.5](https://chatgpt.com/library?file_id=libfile_d2f1442c94888191aa0e646c0dc0c114&account_id=personal) records the decision in Sections 18–19 and 23 and includes a dated version entry.

## Validation through December 14, 2026

| Check | Result |
| --- | --- |
| NORTAAM registration pilot | The participant's 2 mm FSL Jülich atlas-to-T1 warp and direct T1-to-functional registration ran on the lab server. The operator reviewed the four core probability overlays and generated a binary pilot mask at 25%. The initial 1 mm warp failed the Jacobian check. NORTAAM is an unrelated test run and these settings do not set the production cutoff or establish belt/parabelt coverage. |
| Registration batch | The sequential atlas-to-T1 runner is on main. [PR #1](https://github.com/LoganRock/fmri-mvpa/pull/1) contains the combined atlas-to-functional mode. Mock tests passed. The batch needs a lab-server run and per-participant visual QC. |
| Mac synthetic GLM and observed decoding | The supplied run contained 24 full-rank trial designs, 24 finite in-mask beta volumes in event order, and all five accuracy maps. Four-class balanced accuracy was 91.7% at the three toy centers. Observed fits reported zero failures. NumPy deprecation and explicit-design TR warnings were logged. Python 3.13 resolved the Python 3.15 source-build issue. |
| One-participant exact inference | The same script and inputs reproduced all five observed maps. Three weighted exact schedules produced four spatial FWER maps. Each p-value matched an independent weighted-tail calculation. The group tests correctly reported insufficient eligible participants. |
| Multi-participant exact inference | Sixteen independently simulated beta series and four weighted joint assignments exercised the full CLI inference stage. The group verifier independently recomputed the H1 tails, H2A one-sided t-tests, and Holm adjustment. All five tests matched. The 14-participant control withheld all group tests. An injected missing H2A contrast left 15 usable of 16 eligible, and an unresolved spatial result preserved the full H2 denominator and widened its bounds. |

Under complete scores, both H1 modes agreed. All three H1 raw p-values were .01 and Holm-adjusted p-values were .03 in this fixture. Both H2A contrasts had the planted positive direction. Injecting a single missing center with an otherwise finite mean made fixed-center H1 unavailable while valid-draw H1 still returned a result. Injecting an undefined participant-tier null mean made fixed-center H1 unavailable and left a conditional valid-draw p-value of approximately .01124, with one omitted schedule and .89 retained exact mass. The conditional result stayed outside Holm. These controlled missingness cases were injected into summaries, since branch selection occurs at group aggregation. They do not measure solver failure rates on study data.

The detailed outputs are in [the group verification record](group_inference_results.json). The analysis script SHA-256 was `534739bd64f523a46be69ba7c725328d17b06e305dc9264be0e9ac42ff5f892a`. The run used NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.8.0, Nilearn 0.12.1 and nibabel 5.5.0.

## Reproduce the group check

From the repository root with the requirements installed:

```bash
python examples/make_group_fixture.py group-demo
python mvpa.py group-demo/manifest.json group-demo/results --phase inference --jobs 4
python examples/check_group_inference.py group-demo group-demo/results
```

The group fixture begins with generated trial betas. The earlier single-participant fixture tests the GLM. Use a new output directory for a fresh run.

## Category-blind LSS check

On December 14, 2026, the study team confirmed the current-sound sharp null under a no-category-specific-carryover assumption. The current LSS implementation ran on the synthetic BOLD twice, with the category labels rotated by one position in each of the six blocks for the second run. The 24 design TSVs matched byte for byte, the beta arrays matched exactly, and all per-trial QC records matched. This checks invariance to the labels supplied to the GLM. The no-category-specific-carryover assumption concerns the experiment and is part of the interpretation of H1 and corrected H2.

## Remaining checks

1. Keep the frozen GLM and nuisance regressors category-blind under B3 and complete the temporal safeguards under B5. [Draft 4.3.7](https://chatgpt.com/library?file_id=libfile_8955718435388191b6f57e2a7c0ea537&account_id=personal) records the B1 decision, verified assignment schedule and current-sound sharp null.
2. Confirm the supplied atlas and exact template, finalize the production probability, tissue, registration and coverage rules using anatomy alone, and validate the actual handoff under B2–B5.
3. Run the combined registration batch on authorized data and finish C2 beta checks for realistic geometry, sensitivity variants, capped Monte Carlo throughput and resume behavior.
