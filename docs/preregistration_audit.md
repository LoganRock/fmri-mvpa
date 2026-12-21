# D1 preregistration audit

Review of draft 4.3.16 against the approved decisions, MEMRI2 study documentation, and the synthetic-tested v0.1.0-beta.1 implementation. The revised draft is 4.3.17. The study-level evidence items below remain open. This review used no participant-level study records.

| Section | What it establishes and what was checked |
| --- | --- |
| 1. Title | Matched the display and registration titles. |
| 2. Authors | Checked the existing author line and retained the listed author order. |
| 3. Description | Matched the single-run design, fixed atlas approach, and separate RQ1 and RQ2 objectives. |
| 4. Hypotheses | Defined H1 against the block-randomization reference, H2 as descriptive spatial presence, and H2A as two directional within-tier contrasts. Moved decision thresholds to §21. |
| 5. Study type | Named the within-participant experiment and identified the randomized presentation order and measured tier variable. |
| 6. Blinding | Retained the recorded study blinding response. |
| 7. Additional blinding | Distinguished the recorded study response from category-blind model estimation and decoding-blind eligibility. |
| 8. Study design | Separated 288 seconds of trial cycles from the full acquisition. Planned trigger, start and end timing, and volume handling require A1 evidence. |
| 9. Randomization | Retained the independently and uniformly randomized four-trial block orders confirmed by the study team. |
| 10. Existing data | Identified the design as an existing-data analysis and referred to §11 for access. |
| 11. Existing data explanation | Specified the analysis team's reported access status and distinguished the unrelated pilot and synthetic validation from the preregistered study. Reconfirm this disclosure at freeze. |
| 12. Data collection | Retained documented acquisitions and marked scanner and presentation details, recruitment, eligibility, ethics and consent for A3 confirmation. |
| 13. Sample size | Distinguished the available 25-participant pool from the retained analysis sample and defined the independent unit. |
| 14. Sample size rationale | Tied this analysis's size to the fixed study pool and tier-specific QC. |
| 15. Stopping rule | Recorded completed acquisition and no recruitment or replacement. |
| 16. Manipulated variables | Identified auditory class and flagged stimulus identities, excerpt reuse, levels and acoustic details for A3. |
| 17. Measured variables | Separated supplied inputs, model estimates and decoding outcomes. |
| 18. Indices | Specified pooled balanced accuracy, equal participant weights for H1, common centers for H2A, and full denominators for H2 counts and bounds. The H2 minimum N is a reporting flag. |
| 19. Statistical models | Checked the handoff, atlas transforms, fixed radius and eligibility, LSS and folds, all-inner-fold tuning rule, shared reassignments, missing-fit policies, and test-specific minimum N. Added the Monte Carlo tail calculation and the exact weighted-tail contingency. |
| 20. Transformations | Summarized the image-to-mask and BOLD-to-beta-to-score steps and linked their definitions. |
| 21. Inference criteria | Clarified the five-test Holm family, the separate H2 spatial family, and the interpretation of held-out-block discrimination. |
| 22. Data exclusion | Consolidated timing and trial eligibility, checked the motion and denoising rules, and retained separate tier-level registration decisions. |
| 23. Missing data | Distinguished failed input, missing trial betas and missing searchlight estimates. Centralized cross-references for unavailable inference. |
| 24. Exploratory analysis | Listed both prespecified sensitivity variants separately and limited hierarchy claims to the analyses performed. |
| 25. Other | Linked the beta verification and reproduction record. |

The audit used the tested implementations in [lss.py](../lss.py), [qc_motion.py](../qc_motion.py), [atlas_native.py](../atlas_native.py), [mvpa.py](../mvpa.py) and the [Phase C verification record](phase_c_validation.md).

## Before freeze

- **A1.** Obtain the planned scanner trigger, first and last sound timing, and leading and trailing volume handling from the approved study-level sources.
- **A3.** Confirm acquisition and presentation parameters, recruitment, eligibility, ethics and consent, and the stimulus selection, repetition, levels, and acoustic controls.
- **D1/D2.** Resolve the three marked evidence fields and reconfirm the prior-access statement at freeze. E1 and E2 verify delivered participant-level timing, completeness, preprocessing and registration.
