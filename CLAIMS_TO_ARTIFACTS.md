# Results And Files

| Paper result | Files | Rebuild / rerun code |
|---|---|---|
| H=3 mean-blend target-type decomposition and mixture audit | `paper_core/r1_target_type_decomposition.json` | `scripts/run_h3_target_type_decomposition.py` |
| Token-type by operationalization bootstrap audit | `paper_core/r2_dd_bootstrap.json` | `scripts/run_operationalization_audit.py` |
| Calibration-screen predictive validation and scatter figure | `paper_core/r2_predictive_validation.json`, `paper_core/r2_predictive_extensions.json`, `paper_core/figures/predictive_scatter.*` | `scripts/rebuild_predictive_validation.py`, `scripts/make_predictive_scatter.py`, `scripts/compute_target_rate_extensions.py` |
| Held-out domain-pair selection and audit | `paper_core/r2_domain_pair_candidate_scan.json`, `paper_core/r2_domain_pair_preregistered_selection.json`, `paper_core/r2_heldout_domain_pair_audit.json` | `scripts/scan_domain_pair_risk.py`, `scripts/freeze_heldout_domain_pairs.py`, `scripts/run_heldout_domain_pair_audit.py` |
| H=1 mild-resample content-token effect and effect sizes | `paper_core/r3_residual_mild_resample.json`, `paper_core/r3_effect_size.json` | `scripts/run_h1_content_effect.py`, `scripts/run_h1_support_rows.py` |
| Activation patching and supplemental portability checks | `paper_core/r3_cross_domain_patching.json`, `paper_core/beyond_cai_*.json`, `paper_core/p1_scope_checks.json` | `scripts/run_operationalization_audit.py`, `scripts/run_portability_checks.py` |
| Controls and robustness | `paper_core/controls_core.json`, `paper_core/controls_robustness.json`, `paper_core/p4_whitespace_classifier_robustness.json` | `scripts/run_controls.py`, `scripts/build_whitespace_classifier_robustness.py` |
| Prompt-level vignettes | `paper_core/case_studies/prompt_vignettes.json`, `paper_core/case_studies/prompt_vignettes.md` | `scripts/build_prompt_vignettes.py` |
