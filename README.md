# The Whitespace Confound

Code and result tables for the analyses in *The Whitespace Confound: target-token mismatch*.

Most checks rebuild tables and figures from the JSON files in `paper_core/` and run on CPU. Full intervention reruns download Hugging Face datasets and checkpoints and require a CUDA-capable GPU.

## Repository Layout

```text
paper_core/      Result JSON files, prompt vignettes, and figures
scripts/         Analysis and reproduction scripts
src/             Model-loading and hook helpers
results/raw/     Output location for reruns; not required for lightweight checks
```

## Quick Start

```bash
conda env create -f environment.yml
conda activate whitespace-confound-repro

python -m json.tool paper_core/r1_target_type_decomposition.json >/dev/null
python scripts/rebuild_predictive_validation.py
python scripts/make_predictive_scatter.py
```

For more commands, see `REPRODUCTION.md`. For the mapping from paper results to files, see `CLAIMS_TO_ARTIFACTS.md`.
