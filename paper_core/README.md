# Paper Artifacts

This directory contains the JSON files, prompt examples, and figures used by the reproduction scripts.

## Main Files

| File | Role |
|---|---|
| `r1_target_type_decomposition.json` | H=3 mean-blend target-type decomposition and mixture diagnostics for GSM8K/Wikitext. |
| `r2_dd_bootstrap.json` | Token-type by operationalization bootstrap audit. |
| `r2_predictive_validation.json` | Calibration-screen risk summary and predictor correlations. |
| `r2_predictive_extensions.json` | CPU tokenizer summaries used by the predictive-validation rebuild. |
| `r2_domain_pair_candidate_scan.json` | CPU-only tokenizer scan over candidate domain pairs. |
| `r2_domain_pair_preregistered_selection.json` | Frozen held-out domain-pair selection. |
| `r2_heldout_domain_pair_audit.json` | Held-out domain-pair audit outcomes. |
| `r3_residual_mild_resample.json` | H=1 mild-resample content-token support rows. |
| `r3_effect_size.json` | Effect-size and raw-cell diagnostics for the H=1 content-token rows. |
| `r3_cross_domain_patching.json` | Cross-domain activation-patching corroboration summary. |
| `controls_core.json`, `controls_robustness.json` | Controls and robustness summaries. |
| `p1_scope_checks.json` | Operator, horizon, and target-type scope checks. |
| `p4_whitespace_classifier_robustness.json` | Tokenizer-only whitespace subtype and classifier robustness summaries. |
| `beyond_cai_*.json` | Supplemental portability checks for logprob, logit-lens, patching, and held-out validation. |
| `case_studies/prompt_vignettes.*` | Prompt-level target-token vignettes. |
| `figures/predictive_scatter.*` | Calibration-screen scatter figure. |

## Estimand

The main depth-attribution estimand is

`CAI_k = [D_E(R,k) - D_E(N,k)] - [D_L(R,k) - D_L(N,k)]`, where `D_B(D,k) = acc_ctrl(D,k) - acc_ablate(B,D,k)`.

For effect-size diagnostics, raw cells use the schema `ctrl_R`, `ctrl_N`, `early_abl_R`, `early_abl_N`, `late_abl_R`, and `late_abl_N`.

Scripts in `../scripts/` rebuild derived tables and figures from these files, or rerun selected model evaluations when the required datasets, checkpoints, and GPU resources are available.
