"""Run the CPU-only tokenizer risk scan for candidate domain pairs.

The scan estimates target-token mixture differences before intervention outcomes are inspected.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "paper_core"

TARGET_HORIZON = 3
DEFAULT_TARGET = 200
DEFAULT_SEED = 42

TOKENIZER_MODELS = [
    ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct"),
    ("meta-llama/Llama-3.2-3B-Instruct", "Llama-3.2-3B-Instruct"),
    ("google/gemma-2-2b-it", "gemma-2-2b-it"),
]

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

TYPE_KEYS = ["whitespace", "content_word", "number", "punctuation", "function_word"]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def build_token_type_map(tokenizer) -> Dict[int, str]:
    """Classify tokens with the same coarse policy used in the audit."""
    tmap: Dict[int, str] = {}
    vocab_size = int(getattr(tokenizer, "vocab_size", 32000) or 32000)
    for tid in range(vocab_size):
        try:
            text = tokenizer.decode([tid])
        except Exception:
            tmap[tid] = "content_word"
            continue
        stripped = text.strip()
        if stripped == "" or all(c in " \t\n\r\x0b\x0c" for c in text):
            tmap[tid] = "whitespace"
        elif all(c.isdigit() or c in ".,+" for c in stripped) and any(
                c.isdigit() for c in stripped):
            tmap[tid] = "number"
        elif all(unicodedata.category(c).startswith("P") or c in " \t"
                 for c in stripped) and len(stripped) > 0:
            tmap[tid] = "punctuation"
        elif stripped.lower() in FUNCTION_WORDS:
            tmap[tid] = "function_word"
        else:
            tmap[tid] = "content_word"
    return tmap


def whitespace_subtype(decoded: str) -> str:
    if "\t" in decoded or "\r" in decoded:
        return "tab_cr_other"
    if "\n" in decoded:
        return "newline"
    if len(decoded) > 1:
        return "multi_space_indentation"
    if decoded == " ":
        return "plain_space"
    return "other_whitespace"


def length_match(seqs_a: List[Dict], seqs_b: List[Dict], target: int) -> Tuple[List[Dict], List[Dict]]:
    a_lens = np.array([s["n_tokens"] for s in seqs_a], dtype=float)
    b_lens = np.array([s["n_tokens"] for s in seqs_b], dtype=float)
    if len(a_lens) == 0 or len(b_lens) == 0:
        return [], []
    min_needed = min(target, 50)
    lo = max(np.percentile(a_lens, 5), np.percentile(b_lens, 5))
    hi = min(np.percentile(a_lens, 95), np.percentile(b_lens, 95))
    a_filt = [s for s in seqs_a if lo <= s["n_tokens"] <= hi]
    b_filt = [s for s in seqs_b if lo <= s["n_tokens"] <= hi]
    n_use = min(len(a_filt), len(b_filt), target)
    if n_use >= min_needed:
        return a_filt[:n_use], b_filt[:n_use]

    # Some useful domain contrasts, e.g. GSM8K vs news, have different length
    # profiles. For the candidate scan we still need tokenizer-side risk
    # features, so fall back to a broad-overlap or nearest-length selection
    # rather than dropping the pair before the audit stage.
    lo = max(min(a_lens), min(b_lens))
    hi = min(max(a_lens), max(b_lens))
    if lo <= hi:
        a_filt = [s for s in seqs_a if lo <= s["n_tokens"] <= hi]
        b_filt = [s for s in seqs_b if lo <= s["n_tokens"] <= hi]
        n_use = min(len(a_filt), len(b_filt), target)
        if n_use >= min_needed:
            return a_filt[:n_use], b_filt[:n_use]

    center = float(np.median(np.concatenate([a_lens, b_lens])))
    a_sorted = sorted(seqs_a, key=lambda s: abs(float(s["n_tokens"]) - center))
    b_sorted = sorted(seqs_b, key=lambda s: abs(float(s["n_tokens"]) - center))
    n_use = min(len(a_sorted), len(b_sorted), target)
    return a_sorted[:n_use], b_sorted[:n_use]


def _rng_indices(n: int, seed: int) -> Iterable[int]:
    rng = np.random.RandomState(seed)
    return rng.permutation(n)


def _seq(text: str, tokenizer, family: str, min_tok: int, max_tok: int) -> Optional[Dict]:
    text = text.strip()
    if len(text) < 30:
        return None
    ids = tokenizer.encode(text, add_special_tokens=False)
    if min_tok <= len(ids) <= max_tok:
        return {"text": text, "n_tokens": len(ids), "task_family": family}
    return None


def load_gsm8k(tokenizer, n=500, min_tok=30, max_tok=250, seed=42) -> List[Dict]:
    ds = load_dataset("openai/gsm8k", "main", split="train")
    seqs: List[Dict] = []
    for i in _rng_indices(len(ds), seed):
        item = ds[int(i)]
        answer = re.sub(r"<<.*?>>", "", item["answer"])
        text = item["question"] + "\n" + answer
        text = re.sub(r"####\s*", "The answer is ", text)
        rec = _seq(normalize_text(text), tokenizer, "gsm8k_reasoning", min_tok, max_tok)
        if rec:
            seqs.append(rec)
        if len(seqs) >= n:
            break
    return seqs


def load_wikitext(tokenizer, n=500, min_tok=30, max_tok=250, seed=42) -> List[Dict]:
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
    seqs: List[Dict] = []
    for i in _rng_indices(len(ds), seed):
        rec = _seq(ds[int(i)]["text"].strip(), tokenizer, "wikitext_prose", min_tok, max_tok)
        if rec:
            seqs.append(rec)
        if len(seqs) >= n:
            break
    return seqs


def load_agnews(tokenizer, n=500, min_tok=30, max_tok=250, seed=42) -> List[Dict]:
    try:
        ds = load_dataset("fancyzhx/ag_news", split="train")
        source = "agnews"
    except Exception:
        ds = load_dataset("ag_news", split="train")
        source = "agnews"
    seqs: List[Dict] = []
    for i in _rng_indices(len(ds), seed):
        rec = _seq(ds[int(i)]["text"], tokenizer, source, min_tok, max_tok)
        if rec:
            seqs.append(rec)
        if len(seqs) >= n:
            break
    return seqs


def load_hotpotqa(tokenizer, n=500, min_tok=30, max_tok=160, seed=42) -> List[Dict]:
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    seqs: List[Dict] = []
    for i in _rng_indices(len(ds), seed):
        item = ds[int(i)]
        text = f"Question: {item['question']}\nAnswer: {item['answer']}"
        rec = _seq(text, tokenizer, "hotpotqa_qa", min_tok, max_tok)
        if rec:
            seqs.append(rec)
        if len(seqs) >= n:
            break
    return seqs


def load_squad(tokenizer, n=500, min_tok=30, max_tok=160, seed=42) -> List[Dict]:
    last_err = None
    for name in ("rajpurkar/squad", "squad"):
        try:
            ds = load_dataset(name, split="train")
            break
        except Exception as exc:
            last_err = exc
    else:
        raise RuntimeError(f"Could not load SQuAD dataset: {last_err}")
    seqs: List[Dict] = []
    for i in _rng_indices(len(ds), seed):
        item = ds[int(i)]
        answers = item.get("answers", {})
        answer_texts = answers.get("text", []) if isinstance(answers, dict) else []
        answer = answer_texts[0] if answer_texts else ""
        text = f"Question: {item.get('question', '')}\nAnswer: {answer}"
        rec = _seq(normalize_text(text), tokenizer, "squad_qa", min_tok, max_tok)
        if rec:
            seqs.append(rec)
        if len(seqs) >= n:
            break
    return seqs


def load_tinystories(tokenizer, n=500, min_tok=30, max_tok=250, seed=42) -> List[Dict]:
    ds = load_dataset("roneneldan/TinyStories", split="train")
    seqs: List[Dict] = []
    for i in _rng_indices(len(ds), seed):
        rec = _seq(ds[int(i)]["text"], tokenizer, "tinystories_narrative", min_tok, max_tok)
        if rec:
            seqs.append(rec)
        if len(seqs) >= n:
            break
    return seqs


def load_code(tokenizer, n=500, min_tok=30, max_tok=250, seed=42) -> List[Dict]:
    ds = load_dataset("code_search_net", "python", split="train")
    seqs: List[Dict] = []
    for i in _rng_indices(len(ds), seed):
        item = ds[int(i)]
        code = item.get("func_code_string", item.get("whole_func_string", ""))
        rec = _seq(code, tokenizer, "codesearchnet_code", min_tok, max_tok)
        if rec:
            seqs.append(rec)
        if len(seqs) >= n:
            break
    return seqs


def load_code_docs(tokenizer, n=500, min_tok=30, max_tok=250, seed=42) -> List[Dict]:
    ds = load_dataset("code_search_net", "python", split="train")
    seqs: List[Dict] = []
    for i in _rng_indices(len(ds), seed):
        item = ds[int(i)]
        doc = item.get("func_documentation_string", "") or item.get("docstring", "")
        rec = _seq(normalize_text(doc), tokenizer, "codesearchnet_docs", min_tok, max_tok)
        if rec:
            seqs.append(rec)
        if len(seqs) >= n:
            break
    return seqs


LOADERS: Dict[str, Callable] = {
    "GSM8K": load_gsm8k,
    "Wikitext": load_wikitext,
    "AGNews": load_agnews,
    "HotpotQA": load_hotpotqa,
    "SQuAD": load_squad,
    "TinyStories": load_tinystories,
    "CodeSearchNetCode": load_code,
    "CodeSearchNetDocs": load_code_docs,
}

CANDIDATE_PAIRS = [
    ("GSM8K_vs_AGNews", "GSM8K", "AGNews", False),
    ("GSM8K_vs_TinyStories", "GSM8K", "TinyStories", False),
    ("HotpotQA_vs_Wikitext", "HotpotQA", "Wikitext", False),
    ("AGNews_vs_Wikitext", "AGNews", "Wikitext", False),
    ("SQuAD_vs_AGNews", "SQuAD", "AGNews", False),
    ("SQuAD_vs_Wikitext", "SQuAD", "Wikitext", False),
    ("TinyStories_vs_AGNews", "TinyStories", "AGNews", False),
    ("TinyStories_vs_Wikitext", "TinyStories", "Wikitext", False),
    ("CodeSearchNetCode_vs_CodeSearchNetDocs", "CodeSearchNetCode", "CodeSearchNetDocs", True),
    ("CodeSearchNetCode_vs_AGNews", "CodeSearchNetCode", "AGNews", True),
    ("CodeSearchNetDocs_vs_Wikitext", "CodeSearchNetDocs", "Wikitext", False),
]


def distribution(values: Counter, keys: List[str]) -> Dict[str, float]:
    total = sum(values.get(k, 0) for k in keys)
    if total == 0:
        return {k: 0.0 for k in keys}
    return {k: float(values.get(k, 0)) / total for k in keys}


def js_divergence(p: Dict[str, float], q: Dict[str, float], keys: List[str]) -> float:
    def kl(a: Dict[str, float], b: Dict[str, float]) -> float:
        out = 0.0
        for k in keys:
            av = max(float(a.get(k, 0.0)), 0.0)
            bv = max(float(b.get(k, 0.0)), 1e-12)
            if av > 0:
                out += av * math.log(av / bv)
        return out
    m = {k: 0.5 * (float(p.get(k, 0.0)) + float(q.get(k, 0.0))) for k in keys}
    return float(0.5 * kl(p, m) + 0.5 * kl(q, m))


def target_stats(texts: List[str], tokenizer, token_type_map: Dict[int, str], horizon: int) -> Dict:
    counts: Counter = Counter()
    subtypes: Counter = Counter()
    chars_per_token: List[int] = []
    n_positions = 0
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        for tid in ids:
            try:
                chars_per_token.append(len(tokenizer.decode([int(tid)])))
            except Exception:
                continue
        if len(ids) <= horizon:
            continue
        for idx in range(horizon, len(ids)):
            tid = int(ids[idx])
            typ = token_type_map.get(tid, "content_word")
            counts[typ] += 1
            n_positions += 1
            if typ == "whitespace":
                try:
                    subtypes[whitespace_subtype(tokenizer.decode([tid]))] += 1
                except Exception:
                    subtypes["other_whitespace"] += 1
    type_dist = distribution(counts, TYPE_KEYS)
    subtype_keys = ["plain_space", "newline", "multi_space_indentation", "tab_cr_other", "other_whitespace"]
    return {
        "n_sequences": len(texts),
        "n_target_positions": int(n_positions),
        "target_type_counts": {k: int(counts.get(k, 0)) for k in TYPE_KEYS},
        "target_type_distribution": type_dist,
        "ws_target_rate": type_dist["whitespace"],
        "whitespace_subtypes": distribution(subtypes, subtype_keys),
        "whitespace_subtype_counts": {k: int(subtypes.get(k, 0)) for k in subtype_keys},
        "mean_chars_per_token": float(np.mean(chars_per_token)) if chars_per_token else None,
        "n_tokens_sampled": len(chars_per_token),
    }


def summarize_pair(pair_rows: Dict[str, Dict], structural_flag: bool) -> Tuple[str, str]:
    usable = [v for v in pair_rows.values() if "delta_ws_target_rate" in v]
    if not usable:
        return "failed", "No tokenizer rows were usable."
    mean_ws = float(np.mean([v["delta_ws_target_rate"] for v in usable]))
    mean_chars = float(np.mean([v["delta_chars_per_token"] for v in usable
                                if v.get("delta_chars_per_token") is not None]))
    mean_js = float(np.mean([v["target_type_js_divergence"] for v in usable]))
    newline_or_indent = float(np.mean([
        v["R"]["whitespace_subtypes"].get("newline", 0.0)
        + v["R"]["whitespace_subtypes"].get("multi_space_indentation", 0.0)
        for v in usable
    ]))
    if structural_flag and (mean_ws > 0.04 or newline_or_indent > 0.25):
        region = "boundary"
        reason = "structural whitespace flag with elevated whitespace or newline/indentation subtype mass"
    elif mean_ws >= 0.045 and mean_chars >= 0.50 and mean_js >= 0.01:
        region = "high"
        reason = "large positive whitespace-rate and chars/token checks in a prose pair"
    elif abs(mean_ws) <= 0.020 and abs(mean_chars) <= 0.35:
        region = "low"
        reason = "small target-mixture and chars/token checks"
    elif mean_ws >= 0.030 or mean_chars >= 0.35:
        region = "medium"
        reason = "intermediate target-mixture or chars/token gap"
    else:
        region = "ambiguous"
        reason = "weak or inconsistent tokenizer-side signal"
    return region, (
        f"{reason}; mean_delta_ws={mean_ws:+.4f}, "
        f"mean_delta_chars={mean_chars:+.4f}, mean_js={mean_js:.4f}"
    )


def scan_pair(pair_id: str, r_name: str, n_name: str, structural_flag: bool,
              tokenizers: List[Tuple[str, str]], target: int, seed: int,
              horizon: int) -> Dict:
    out = {
        "pair_id": pair_id,
        "R_domain": r_name,
        "N_domain": n_name,
        "loader_status": "pending",
        "dataset_sources": [r_name, n_name],
        "filters": {"min_tokens": 30, "max_tokens": 250, "seed": seed},
        "structural_whitespace_flag": bool(structural_flag),
        "n_matched_R": 0,
        "n_matched_N": 0,
        "by_tokenizer": {},
    }
    for model_id, short in tokenizers:
        try:
            print(f"  tokenizer {short}", flush=True)
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            r_raw = LOADERS[r_name](tokenizer, n=target + 250, seed=seed)
            n_raw = LOADERS[n_name](tokenizer, n=target + 250, seed=seed)
            r_matched, n_matched = length_match(r_raw, n_raw, target=target)
            if len(r_matched) < min(50, target // 2) or len(n_matched) < min(50, target // 2):
                raise RuntimeError(
                    f"insufficient matched sequences: R={len(r_matched)}, N={len(n_matched)}")
            token_type_map = build_token_type_map(tokenizer)
            r_stats = target_stats([s["text"] for s in r_matched], tokenizer, token_type_map, horizon)
            n_stats = target_stats([s["text"] for s in n_matched], tokenizer, token_type_map, horizon)
            delta_chars = (
                n_stats["mean_chars_per_token"] - r_stats["mean_chars_per_token"]
                if n_stats["mean_chars_per_token"] is not None
                and r_stats["mean_chars_per_token"] is not None
                else None
            )
            js = js_divergence(
                r_stats["target_type_distribution"],
                n_stats["target_type_distribution"],
                TYPE_KEYS,
            )
            out["by_tokenizer"][short] = {
                "model_id": model_id,
                "delta_ws_target_rate": round(
                    r_stats["ws_target_rate"] - n_stats["ws_target_rate"], 6),
                "delta_chars_per_token": round(delta_chars, 6) if delta_chars is not None else None,
                "target_type_js_divergence": round(js, 6),
                "R": r_stats,
                "N": n_stats,
            }
            out["n_matched_R"] = max(out["n_matched_R"], len(r_matched))
            out["n_matched_N"] = max(out["n_matched_N"], len(n_matched))
        except Exception as exc:
            out["by_tokenizer"][short] = {
                "model_id": model_id,
                "error": repr(exc),
            }
            print(f"    ERROR {short}: {exc}", flush=True)
    usable = [v for v in out["by_tokenizer"].values() if "delta_ws_target_rate" in v]
    out["loader_status"] = "existing_or_new_viable" if usable else "failed"
    region, reason = summarize_pair(out["by_tokenizer"], structural_flag)
    out["risk_region_pre_audit"] = region
    out["selection_notes"] = reason
    out["n_usable_tokenizers"] = len(usable)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--horizon", type=int, default=TARGET_HORIZON)
    parser.add_argument("--out", type=Path, default=CORE / "r2_domain_pair_candidate_scan.json")
    parser.add_argument("--limit-pairs", type=str, default=None,
                        help="Comma-separated pair ids for debugging.")
    args = parser.parse_args()

    selected_pairs = CANDIDATE_PAIRS
    if args.limit_pairs:
        keep = {p.strip() for p in args.limit_pairs.split(",") if p.strip()}
        selected_pairs = [p for p in CANDIDATE_PAIRS if p[0] in keep]

    results = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_locked": False,
        "horizon": args.horizon,
        "target_sequences_per_side": args.target,
        "tokenizers": [short for _, short in TOKENIZER_MODELS],
        "candidate_pairs": [],
        "notes": [
            "CPU-only tokenizer/target-mixture scan; no intervention outcomes inspected.",
            "Risk regions are preregistration aids, not final audit outcomes.",
        ],
    }

    for pair_id, r_name, n_name, structural_flag in selected_pairs:
        print(f"\n== {pair_id}: {r_name} vs {n_name} ==", flush=True)
        results["candidate_pairs"].append(
            scan_pair(pair_id, r_name, n_name, structural_flag,
                      TOKENIZER_MODELS, args.target, args.seed, args.horizon)
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
