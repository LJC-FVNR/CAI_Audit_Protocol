"""Build tokenizer-only whitespace subtype and classifier robustness summaries.

This CPU-only script audits whitespace subtypes and leading-space content tokens without running model interventions.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "paper_core"
sys.path.insert(0, str(ROOT / "scripts"))

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from datasets import load_dataset  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


MODELS = [
    ("Qwen/Qwen2.5-7B-Instruct", "Qwen"),
    ("meta-llama/Llama-3.2-3B-Instruct", "Llama"),
    ("google/gemma-2-2b-it", "Gemma"),
]
PAIRS = ["GSM8K_vs_Wikitext", "code_vs_Wikitext"]
HORIZON = 3
N_SEQS_TARGET = 200

FUNCTION_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "must", "to", "of", "in",
    "for", "on", "with", "at", "by", "from", "as", "into", "through",
    "during", "before", "after", "above", "below", "between", "out",
    "and", "but", "or", "nor", "not", "so", "yet", "both", "either",
    "neither", "each", "every", "all", "any", "few", "more", "most",
    "other", "some", "such", "no", "only", "same", "than", "too", "very",
    "just", "that", "this", "these", "those", "it", "its", "he", "she",
    "they", "them", "their", "we", "us", "our", "you", "your", "i", "me",
    "my", "if", "then", "else", "when", "while", "where", "who", "which",
    "what", "how", "there", "here", "also", "about", "up", "over",
})


def build_token_type_map(tokenizer) -> Dict[int, str]:
    """Canonical coarse token classifier without importing torch-backed scripts."""
    tmap = {}
    vocab_size = getattr(tokenizer, "vocab_size", len(tokenizer))
    for tid in range(vocab_size):
        try:
            text = tokenizer.decode([tid])
        except Exception:
            tmap[tid] = "content_word"
            continue
        stripped = text.strip()
        if stripped == "" or all(c in " \t\n\r\x0b\x0c" for c in text):
            tmap[tid] = "whitespace"
        elif all(c.isdigit() or c in ".,+" for c in stripped) and any(c.isdigit() for c in stripped):
            tmap[tid] = "number"
        elif all(unicodedata.category(c).startswith("P") or c in " \t"
                 for c in stripped) and len(stripped) > 0:
            tmap[tid] = "punctuation"
        elif stripped.lower() in FUNCTION_WORDS:
            tmap[tid] = "function_word"
        else:
            tmap[tid] = "content_word"
    return tmap


def percentile(values: List[int], q: float) -> float:
    vals = sorted(values)
    if not vals:
        return 0.0
    idx = (len(vals) - 1) * q / 100.0
    lo = int(idx)
    hi = min(lo + 1, len(vals) - 1)
    frac = idx - lo
    return vals[lo] * (1 - frac) + vals[hi] * frac


def length_match(seqs_a: List[dict], seqs_b: List[dict],
                 target: int = N_SEQS_TARGET) -> tuple[List[dict], List[dict]]:
    lo = max(percentile([s["n_tokens"] for s in seqs_a], 5),
             percentile([s["n_tokens"] for s in seqs_b], 5))
    hi = min(percentile([s["n_tokens"] for s in seqs_a], 95),
             percentile([s["n_tokens"] for s in seqs_b], 95))
    a_filt = [s for s in seqs_a if lo <= s["n_tokens"] <= hi]
    b_filt = [s for s in seqs_b if lo <= s["n_tokens"] <= hi]
    n_use = min(len(a_filt), len(b_filt), target)
    return a_filt[:n_use], b_filt[:n_use]


def load_gsm8k(tokenizer, n=500, min_tok=30, max_tok=250, seed=42):
    ds = load_dataset("openai/gsm8k", "main", split="train")
    seqs = []
    for item in ds:
        raw_answer = item["answer"]
        text = item["question"] + "\n" + re.sub(r"<<.*?>>", "", raw_answer)
        text = re.sub(r"####\s*", "The answer is ", text)
        text = re.sub(r"\s+", " ", text).strip()
        ids = tokenizer.encode(text, add_special_tokens=False)
        if min_tok <= len(ids) <= max_tok:
            seqs.append({"text": text, "n_tokens": len(ids)})
    rng = random.Random(seed)
    rng.shuffle(seqs)
    return seqs[:n]


def load_wikitext(tokenizer, n=500, min_tok=30, max_tok=250, seed=42):
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
    idx = list(range(len(ds)))
    rng = random.Random(seed)
    rng.shuffle(idx)
    seqs = []
    for i in idx:
        text = ds[int(i)]["text"].strip()
        if len(text) < 50:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if min_tok <= len(ids) <= max_tok:
            seqs.append({"text": text, "n_tokens": len(ids)})
        if len(seqs) >= n:
            break
    return seqs


def load_code_searchnet(tokenizer, n=500, min_tok=30, max_tok=250, seed=42):
    ds = load_dataset("code_search_net", "python", split="train")
    idx = list(range(len(ds)))
    rng = random.Random(seed)
    rng.shuffle(idx)
    seqs = []
    for i in idx:
        item = ds[int(i)]
        code = item.get("func_code_string", item.get("whole_func_string", ""))
        if not code or len(code.strip()) < 30:
            continue
        ids = tokenizer.encode(code, add_special_tokens=False)
        if min_tok <= len(ids) <= max_tok:
            seqs.append({"text": code.strip(), "n_tokens": len(ids)})
        if len(seqs) >= n:
            break
    return seqs


def load_pair(tokenizer, pair: str) -> Dict[str, list]:
    if pair == "GSM8K_vs_Wikitext":
        r_raw = load_gsm8k(tokenizer, n=N_SEQS_TARGET + 200)
        n_raw = load_wikitext(tokenizer, n=N_SEQS_TARGET + 200)
    elif pair == "code_vs_Wikitext":
        r_raw = load_code_searchnet(tokenizer, n=N_SEQS_TARGET + 100)
        n_raw = load_wikitext(tokenizer, n=N_SEQS_TARGET + 100)
    else:
        raise ValueError(pair)
    r, n = length_match(r_raw, n_raw, target=N_SEQS_TARGET)
    return {
        "r_texts": [s["text"] for s in r],
        "n_texts": [s["text"] for s in n],
    }


def whitespace_subtype(text: str) -> str:
    """Split canonical all-whitespace tokens into audit-facing subtypes."""
    if "\t" in text or "\r" in text or "\v" in text or "\f" in text:
        return "tab_cr_other"
    if re.search(r" {2,}", text) or re.search(r"\n +", text):
        return "multiple_space_or_indentation"
    if "\n" in text:
        return "newline"
    if text == " ":
        return "plain_space"
    return "tab_cr_other"


def rates(counts: Counter, denom: int) -> Dict[str, float]:
    keys = [
        "plain_space",
        "newline",
        "multiple_space_or_indentation",
        "tab_cr_other",
    ]
    if denom <= 0:
        return {k: 0.0 for k in keys}
    return {k: round(float(counts.get(k, 0)) / denom, 4) for k in keys}


def summarize_targets(tokenizer, token_type_map: Dict[int, str],
                      texts: Iterable[str]) -> Dict:
    type_counts = Counter()
    ws_subtypes = Counter()
    leading_space_nonws = Counter()
    total_targets = 0

    for txt in texts:
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) <= HORIZON:
            continue
        for idx in range(HORIZON, len(ids)):
            tid = int(ids[idx])
            tok = tokenizer.decode([tid])
            ttype = token_type_map.get(tid, "content_word")
            type_counts[ttype] += 1
            total_targets += 1
            if ttype == "whitespace":
                ws_subtypes[whitespace_subtype(tok)] += 1
            elif tok[:1] in {" ", "\n", "\t"}:
                leading_space_nonws[ttype] += 1

    ws_total = type_counts["whitespace"]
    content_total = type_counts["content_word"]
    leading_content = leading_space_nonws["content_word"]
    return {
        "total_targets": total_targets,
        "type_counts": dict(type_counts),
        "whitespace_targets": ws_total,
        "whitespace_rate": round(ws_total / max(total_targets, 1), 5),
        "whitespace_subtype_counts": dict(ws_subtypes),
        "whitespace_subtype_rates_within_ws": rates(ws_subtypes, ws_total),
        "whitespace_subtype_rates_all_targets": rates(ws_subtypes, total_targets),
        "leading_space_nonwhitespace_counts": dict(leading_space_nonws),
        "leading_space_content_rate_among_content": round(
            leading_content / max(content_total, 1), 5),
        "leading_space_nonwhitespace_rate_all_targets": round(
            sum(leading_space_nonws.values()) / max(total_targets, 1), 5),
    }


def summarize_vocab(tokenizer, token_type_map: Dict[int, str]) -> Dict:
    type_counts = Counter()
    ws_subtypes = Counter()
    leading_space_nonws = Counter()
    vocab_size = getattr(tokenizer, "vocab_size", len(tokenizer))
    for tid in range(vocab_size):
        ttype = token_type_map.get(tid, "content_word")
        type_counts[ttype] += 1
        try:
            tok = tokenizer.decode([tid])
        except Exception:
            continue
        if ttype == "whitespace":
            ws_subtypes[whitespace_subtype(tok)] += 1
        elif tok[:1] in {" ", "\n", "\t"}:
            leading_space_nonws[ttype] += 1
    return {
        "vocab_size": vocab_size,
        "type_counts": dict(type_counts),
        "whitespace_subtype_counts": dict(ws_subtypes),
        "leading_space_nonwhitespace_counts": dict(leading_space_nonws),
    }


def mean(values: List[float]) -> float:
    return round(sum(values) / len(values), 5) if values else 0.0


def aggregate_by_pair(rows: Dict) -> Dict:
    out = {}
    for pair, models in rows.items():
        out[pair] = {}
        for domain in ("R", "N"):
            stats = [m[domain] for m in models.values()]
            subtypes = [
                "plain_space",
                "newline",
                "multiple_space_or_indentation",
                "tab_cr_other",
            ]
            out[pair][domain] = {
                "mean_whitespace_rate": mean([s["whitespace_rate"] for s in stats]),
                "mean_leading_space_content_rate_among_content": mean([
                    s["leading_space_content_rate_among_content"] for s in stats
                ]),
                "mean_whitespace_subtype_rates_within_ws": {
                    k: mean([s["whitespace_subtype_rates_within_ws"].get(k, 0.0)
                             for s in stats])
                    for k in subtypes
                },
                "mean_whitespace_subtype_rates_all_targets": {
                    k: mean([s["whitespace_subtype_rates_all_targets"].get(k, 0.0)
                             for s in stats])
                    for k in subtypes
                },
            }
    return out


def main():
    rows = {}
    vocab = {}
    for model_id, family in MODELS:
        short = model_id.split("/")[-1]
        print(f"== {short} ==", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        token_type_map = build_token_type_map(tokenizer)
        vocab[short] = summarize_vocab(tokenizer, token_type_map)
        vocab[short]["model"] = model_id
        vocab[short]["tokenizer_family"] = family

        for pair in PAIRS:
            print(f"  {pair}", flush=True)
            pair_data = load_pair(tokenizer, pair)
            rows.setdefault(pair, {})[short] = {
                "model": model_id,
                "tokenizer_family": family,
                "horizon": HORIZON,
                "n_seqs_R": len(pair_data["r_texts"]),
                "n_seqs_N": len(pair_data["n_texts"]),
                "R": summarize_targets(tokenizer, token_type_map,
                                       pair_data["r_texts"]),
                "N": summarize_targets(tokenizer, token_type_map,
                                       pair_data["n_texts"]),
            }

    out = {
        "source": "P4 CPU tokenizer-only robustness pass; no model interventions.",
        "description": "Fine-grained whitespace subtype and classifier policy checks for GSM8K/Wikitext and Code/Wikitext using the canonical target-position convention at H3.",
        "classifier_policy": {
            "canonical_categories": [
                "whitespace",
                "number",
                "punctuation",
                "function_word",
                "content_word",
            ],
            "leading_space_behavior": "The canonical classifier strips decoded token text before assigning number, punctuation, function-word, or content-word labels. Tokens such as leading-space content words are therefore counted as content/function/etc., not as whitespace. Only tokens whose decoded text is entirely whitespace are counted as whitespace.",
            "whitespace_subtypes": {
                "plain_space": "decoded token is exactly one space",
                "newline": "decoded token contains newline but no indentation run",
                "multiple_space_or_indentation": "decoded token contains multiple spaces or newline followed by spaces",
                "tab_cr_other": "tab, carriage return, other whitespace, or rare residual whitespace form",
            },
        },
        "rows": rows,
        "pair_domain_summary_mean_over_models": aggregate_by_pair(rows),
        "vocab_inventory": vocab,
        "interpretation": {
            "central_claim": "The coarse classifier is sufficient for the main whitespace-accounting claim because the H3 artifact is separated by all-whitespace targets versus non-whitespace targets.",
            "scope_boundary": "Whitespace subtype distributions clarify function: prose pairs are mostly plain-space targets, while code includes more structural newline/indentation whitespace. The artifact claim should therefore be worded as target-token composition interacting with tokenization and domain formatting, not as an undifferentiated tokenizer-only effect.",
        },
    }

    out_path = CORE / "p4_whitespace_classifier_robustness.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}")
    print(json.dumps(out["pair_domain_summary_mean_over_models"], indent=2))


if __name__ == "__main__":
    main()
