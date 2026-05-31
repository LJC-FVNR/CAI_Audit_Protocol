"""Compute CPU-only target whitespace-rate and chars-per-token summaries.

These summaries support the calibration-screen predictive validation table.
"""
from __future__ import annotations

import json
import os
import sys
import argparse
from pathlib import Path
from typing import List, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from transformers import AutoTokenizer  # noqa: E402

# Reuse canonical functions
from base_cai_runner import (  # noqa: E402
    _build_token_type_map,
    load_wikitext,
)
from base_cai_runner import length_match  # noqa: E402


# ──────────────────────────────────────────────────────────────────────────
# Local loader shims. The cached loaders in base_cai_runner pass
# ``trust_remote_code=True`` to load_dataset, which is a hard error on the
# installed ``datasets`` 4.x. The cached datasets themselves are available
# as arrow/parquet and do not need loading scripts, so we call load_dataset
# without that argument. Semantics match base_cai_runner's versions.
# ──────────────────────────────────────────────────────────────────────────

def load_code_searchnet(tokenizer, n=500, min_tok=30, max_tok=250, seed=42):
    from datasets import load_dataset
    ds = load_dataset("code_search_net", "python", split="train")
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(ds))
    seqs = []
    for i in idx:
        item = ds[int(i)]
        code = item.get("func_code_string", item.get("whole_func_string", ""))
        if not code or len(code.strip()) < 30:
            continue
        ids = tokenizer.encode(code, add_special_tokens=False)
        if min_tok <= len(ids) <= max_tok:
            seqs.append({"text": code.strip(), "n_tokens": len(ids),
                         "task_family": "code_structured"})
        if len(seqs) >= n:
            break
    return seqs


def load_hotpotqa(tokenizer, n=500, min_tok=30, max_tok=80, seed=42):
    """Match run_h1_content_effect.load_hotpotqa: question+answer only,
    length window 30-80. This matches the released HotpotQA/AGNews DD sequence convention
    and the one tied to the cached r2_predictive_validation.json rows."""
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(ds))
    seqs = []
    for i in idx:
        item = ds[int(i)]
        q = item["question"]
        a = item["answer"]
        text = f"Question: {q}\nAnswer: {a}"
        ids = tokenizer.encode(text, add_special_tokens=False)
        if min_tok <= len(ids) <= max_tok:
            seqs.append({"text": text, "n_tokens": len(ids)})
        if len(seqs) >= n:
            break
    return seqs


def load_agnews(tokenizer, n=500, min_tok=30, max_tok=80, seed=42):
    """Match run_h1_content_effect.load_agnews: length window 30-80."""
    from datasets import load_dataset
    ds = load_dataset("fancyzhx/ag_news", split="train")
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(ds))
    seqs = []
    for i in idx:
        item = ds[int(i)]
        text = item["text"]
        ids = tokenizer.encode(text, add_special_tokens=False)
        if min_tok <= len(ids) <= max_tok:
            seqs.append({"text": text, "n_tokens": len(ids)})
        if len(seqs) >= n:
            break
    return seqs

MODELS_NON_GSM = [
    ("Qwen/Qwen2.5-7B-Instruct", "Qwen"),
    ("meta-llama/Llama-3.2-3B-Instruct", "Llama"),
    ("google/gemma-2-2b-it", "Gemma"),
]

# For GSM8K/Wikitext we only compute the two rows whose delta_ws_target_rate
# is currently null in r2_predictive_validation.json. The three models already
# covered by r1_target_type_decomposition.json keep their cached values.
MODELS_GSM_FILL = [
    ("google/gemma-2-9b-it", "Gemma"),
    ("NousResearch/Hermes-3-Llama-3.1-8B", "Llama"),
]

TARGET_HORIZON = 3
N_SEQS_TARGET = 200


def compute_pair_stats(tokenizer, r_texts: List[str], n_texts: List[str],
                       horizon: int = TARGET_HORIZON) -> Dict:
    """Return target-rate and chars-per-token stats for a domain pair."""
    token_type_map = _build_token_type_map(tokenizer)

    def ws_rate_and_chars(texts):
        ws_hits = 0
        total = 0
        chars_per_tok = []
        for txt in texts:
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if len(ids) <= horizon:
                continue
            for idx in range(horizon, len(ids)):
                tid = int(ids[idx])
                if token_type_map.get(tid, "content_word") == "whitespace":
                    ws_hits += 1
                total += 1
            for tid in ids:
                try:
                    chars_per_tok.append(len(tokenizer.decode([int(tid)])))
                except Exception:
                    continue
        ws_rate = float(ws_hits) / max(total, 1)
        return {
            "ws_target_rate": ws_rate,
            "n_target_positions": total,
            "mean_chars_per_token": float(np.mean(chars_per_tok)) if chars_per_tok else None,
            "n_tokens_sampled": len(chars_per_tok),
        }

    r_stats = ws_rate_and_chars(r_texts)
    n_stats = ws_rate_and_chars(n_texts)

    return {
        "horizon": horizon,
        "n_seqs_R": len(r_texts),
        "n_seqs_N": len(n_texts),
        "R": r_stats,
        "N": n_stats,
        "delta_ws_target_rate": round(
            r_stats["ws_target_rate"] - n_stats["ws_target_rate"], 6),
        "delta_chars_per_token": round(
            n_stats["mean_chars_per_token"] - r_stats["mean_chars_per_token"], 6)
        if r_stats["mean_chars_per_token"] and n_stats["mean_chars_per_token"]
        else None,
    }


def load_pair(tokenizer, pair: str) -> Dict[str, list]:
    if pair == "code_vs_Wikitext":
        r_raw = load_code_searchnet(tokenizer, n=N_SEQS_TARGET + 100)
        n_raw = load_wikitext(tokenizer, n=N_SEQS_TARGET + 100)
    elif pair == "HotpotQA_vs_AGNews":
        r_raw = load_hotpotqa(tokenizer, n=N_SEQS_TARGET + 100)
        n_raw = load_agnews(tokenizer, n=N_SEQS_TARGET + 100)
    elif pair == "GSM8K_vs_Wikitext":
        # Use the canonical GSM8K/Wikitext loader settings
        from base_cai_runner import load_gsm8k
        r_raw = load_gsm8k(tokenizer, n=N_SEQS_TARGET + 200)
        n_raw = load_wikitext(tokenizer, n=N_SEQS_TARGET + 200)
    else:
        raise ValueError(pair)
    r, n = length_match(r_raw, n_raw, target=N_SEQS_TARGET)
    return {
        "r_texts": [s["text"] for s in r],
        "n_texts": [s["text"] for s in n],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compute CPU-only tokenizer predictors for predictive validation."
    )
    parser.parse_args()

    out_path = ROOT / "paper_core" / "r2_predictive_extensions.json"
    results = {
        "source": "CPU tokenization-only extension for HotpotQA/AGNews and "
                  "code/Wikitext; reuses the released target-type token classifier.",
        "horizon": TARGET_HORIZON,
        "definition": "delta_ws_target_rate = P_R(target is whitespace) - "
                      "P_N(target is whitespace) with targets at position t+H=t+3, "
                      "same convention as paper_core/r1_target_type_decomposition.json.",
        "by_pair": {},
    }

    work_items = [
        ("code_vs_Wikitext", MODELS_NON_GSM),
        ("HotpotQA_vs_AGNews", MODELS_NON_GSM),
        ("GSM8K_vs_Wikitext", MODELS_GSM_FILL),
    ]

    for pair, model_list in work_items:
        results["by_pair"].setdefault(pair, {})
        for model_id, family in model_list:
            short = model_id.split("/")[-1]
            print(f"\n== {pair} × {short} ({family}) ==", flush=True)
            tokenizer = AutoTokenizer.from_pretrained(
                model_id, trust_remote_code=True)
            pair_data = load_pair(tokenizer, pair)
            stats = compute_pair_stats(
                tokenizer, pair_data["r_texts"], pair_data["n_texts"])
            stats["model"] = model_id
            stats["tokenizer_family"] = family
            results["by_pair"][pair][short] = stats
            print(json.dumps({
                "model": short,
                "delta_ws_target_rate": stats["delta_ws_target_rate"],
                "delta_chars_per_token": stats["delta_chars_per_token"],
                "R_ws_rate": stats["R"]["ws_target_rate"],
                "N_ws_rate": stats["N"]["ws_target_rate"],
                "R_chars_per_token": stats["R"]["mean_chars_per_token"],
                "N_chars_per_token": stats["N"]["mean_chars_per_token"],
                "n_seqs_R": stats["n_seqs_R"],
                "n_seqs_N": stats["n_seqs_N"],
            }, indent=2), flush=True)

    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
