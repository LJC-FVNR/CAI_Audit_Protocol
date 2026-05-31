# Reproduction Guide

All commands below are relative to the repository root.

## Environment

```bash
conda env create -f environment.yml
conda activate whitespace-confound-repro
```

If a checkpoint requires gated access, configure Hugging Face credentials before full reruns.

## CPU Checks

These commands do not load model weights:

```bash
python -m json.tool paper_core/r1_target_type_decomposition.json >/dev/null
python scripts/rebuild_predictive_validation.py
python scripts/make_predictive_scatter.py
python scripts/build_prompt_vignettes.py
```

Optional CPU/tokenizer-data rebuilds:

```bash
python scripts/build_whitespace_classifier_robustness.py
python scripts/scan_domain_pair_risk.py
python scripts/freeze_heldout_domain_pairs.py
python scripts/compute_target_rate_extensions.py
```

## Representative Full Reruns

Full reruns download datasets and model checkpoints. They require a CUDA-capable GPU.

```bash
python scripts/run_h3_target_type_decomposition.py --tasks target_type_decomposition --n-seqs 200 --model Qwen
python scripts/run_h3_target_type_decomposition.py --tasks target_type_decomposition --n-seqs 200 --model Llama
python scripts/run_h3_target_type_decomposition.py --tasks target_type_decomposition --n-seqs 200 --model gemma

python scripts/run_operationalization_audit.py --tasks dd_bootstrap,activation_patching --n-seqs 200 --models Qwen,Llama,gemma
python scripts/run_h1_content_effect.py --tasks effect_size --n-seqs 200
python scripts/run_heldout_domain_pair_audit.py --n-seqs 200 --n-boot 2000
python scripts/run_portability_checks.py --experiments B1,B2,B4 --n-seqs 200 --n-boot 2000
```

Exact values can vary slightly across hardware, dependency versions, dataset revisions, and bootstrap seeds. The paper values are recorded in `paper_core/`.
