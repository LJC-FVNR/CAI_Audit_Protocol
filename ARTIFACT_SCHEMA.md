# Artifact Schema

The JSON files use a small set of repeated fields rather than one global schema. Common fields are:

- `description`: short description.
- `analysis_source` or `analysis`: source or provenance label.
- `by_model` or `rows`: model-indexed or row-indexed result records.
- `cai`, `ci`, `p`, `p_display`: CAI estimate, interval, and significance display fields where applicable.
- `ctrl_R`, `ctrl_N`, `early_abl_R`, `early_abl_N`, `late_abl_R`, `late_abl_N`: raw cells for effect-size diagnostics.
- `delta_ws_target_rate`, `delta_chars_per_token`: tokenizer-side risk predictors.

The estimand used by the main CAI artifacts is:

`CAI_k = [D_E(R,k) - D_E(N,k)] - [D_L(R,k) - D_L(N,k)]`.

See `paper_core/README.md` and `CLAIMS_TO_ARTIFACTS.md` for file-level roles.
