# Data And Models

Datasets and model checkpoints are downloaded through Hugging Face `datasets` and `transformers`; they are not stored in this repository.

## Datasets

- `openai/gsm8k`, config `main`, split `train`
- `wikitext`, config `wikitext-103-raw-v1`, split `train`
- `hotpotqa/hotpot_qa`, config `distractor`, split `train`
- `fancyzhx/ag_news` or `ag_news`, split `train`
- `rajpurkar/squad` or `squad`, split `train`
- `roneneldan/TinyStories`, split `train`
- `code_search_net`, config `python`, split `train`

## Model Checkpoints

The scripts use these instruction-tuned checkpoints:

- `Qwen/Qwen2.5-7B-Instruct`
- `meta-llama/Llama-3.2-3B-Instruct`
- `google/gemma-2-2b-it`
- `google/gemma-2-9b-it`
- `NousResearch/Hermes-3-Llama-3.1-8B`
- `allenai/OLMo-2-1124-7B-Instruct`
- `Qwen/Qwen3-1.7B`

Base-checkpoint controls use:

- `Qwen/Qwen2.5-7B`
- `google/gemma-2-2b`
- `allenai/OLMo-2-1124-7B`

Users are responsible for complying with the licenses and terms for each dataset and checkpoint. Some checkpoints may require accepting provider terms and configuring Hugging Face credentials.
