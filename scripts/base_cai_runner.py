"""Shared CAI evaluation utilities.

Dataset loaders, token-type classification, hidden-state collection, ablation passes, CAI summaries, and bootstrap helpers.
"""

import sys
import json
import re
import gc
import argparse
import unicodedata
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from load_model import load_model_and_tokenizer
from hook_registry import resolve_adapter

OUTPUT_DIR = ROOT / "results" / "raw" / "base_cai_runner"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

N_BOOT = 2000
N_PERM = 5000
RNG = np.random.default_rng(42)
MAX_HORIZON = 8
ALPHA = 0.2

MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "google/gemma-2-2b-it",
]


# ── Token type classification ────────────────────────────────────────────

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


def _build_token_type_map(tokenizer) -> Dict[int, str]:
    """Classify every token in the vocabulary into one of:
    number, punctuation, whitespace, function_word, content_word."""
    tmap = {}
    vocab_size = getattr(tokenizer, "vocab_size", 32000)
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


# ── Data loading ─────────────────────────────────────────────────────────

def load_gsm8k(tokenizer, n=500, min_tok=30, max_tok=250, seed=42):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="train")
    rng = np.random.RandomState(seed)
    all_seqs = []
    for item in ds:
        raw_answer = item["answer"]
        text = item["question"] + "\n" + re.sub(r'<<.*?>>', '', raw_answer)
        text = re.sub(r'####\s*', 'The answer is ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        ids = tokenizer.encode(text, add_special_tokens=False)
        if min_tok <= len(ids) <= max_tok:
            all_seqs.append({
                "text": text, "n_tokens": len(ids),
                "task_family": "gsm8k_reasoning",
                "raw_answer": raw_answer,
                "question": item["question"],
            })
    rng.shuffle(all_seqs)
    return all_seqs[:n]


def load_gsm8k_shuffled(tokenizer, gsm8k_seqs, seed=123):
    """Shuffle the reasoning steps within each GSM8K solution.

    Preserves question + final answer + token distribution but destroys
    the multi-step logical chain.  This is the key within-dataset control
    that separates reasoning structure from domain / token confounds.
    """
    rng = np.random.RandomState(seed)
    shuffled = []
    for item in gsm8k_seqs:
        question = item["question"]
        raw = item.get("raw_answer", "")
        # Split answer into sentences (steps)
        answer_clean = re.sub(r'<<.*?>>', '', raw)
        final_match = re.search(r'####\s*(.*)', answer_clean)
        final_ans = final_match.group(0) if final_match else ""
        body = answer_clean[:final_match.start()].strip() if final_match else answer_clean
        # Split into sentences by period or newline
        sentences = [s.strip() for s in re.split(r'(?<=[.!?\n])\s+', body) if s.strip()]
        if len(sentences) > 1:
            rng.shuffle(sentences)
        shuffled_body = " ".join(sentences)
        text = question + "\n" + shuffled_body
        if final_ans:
            text += " The answer is " + final_ans.replace("####", "").strip()
        text = re.sub(r'\s+', ' ', text).strip()
        ids = tokenizer.encode(text, add_special_tokens=False)
        shuffled.append({
            "text": text, "n_tokens": len(ids),
            "task_family": "gsm8k_shuffled",
        })
    return shuffled


def load_wikitext(tokenizer, n=500, min_tok=30, max_tok=250, seed=42):
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(ds))
    seqs = []
    for i in idx:
        text = ds[int(i)]["text"].strip()
        if len(text) < 50:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if min_tok <= len(ids) <= max_tok:
            seqs.append({"text": text, "n_tokens": len(ids),
                         "task_family": "wiki_nonreasoning"})
        if len(seqs) >= n:
            break
    return seqs


def length_match(seqs_a, seqs_b, target=350):
    a_lens = np.array([s["n_tokens"] for s in seqs_a])
    b_lens = np.array([s["n_tokens"] for s in seqs_b])
    lo = max(np.percentile(a_lens, 5), np.percentile(b_lens, 5))
    hi = min(np.percentile(a_lens, 95), np.percentile(b_lens, 95))
    a_filt = [s for s in seqs_a if lo <= s["n_tokens"] <= hi]
    b_filt = [s for s in seqs_b if lo <= s["n_tokens"] <= hi]
    n_use = min(len(a_filt), len(b_filt), target)
    return a_filt[:n_use], b_filt[:n_use]


# ── Hidden-state collector ───────────────────────────────────────────────

class HiddenStateCollector:
    def __init__(self, model, adapter):
        self.adapter = adapter
        self.hidden_states = {}
        self.hooks = []
        base = adapter.get_base_model(model)
        self.layers = adapter.get_layers(base)

    def _make_hook(self, idx):
        def fn(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            self.hidden_states[idx] = h.detach()
        return fn

    def register(self):
        for i, layer in enumerate(self.layers):
            self.hooks.append(layer.register_forward_hook(self._make_hook(i)))

    def clear(self):
        self.hidden_states.clear()

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        self.hidden_states.clear()


# ── Extended forward pass ────────────────────────────────────────────────

def _extended_control_pass(
    model, tokenizer, adapter, texts, device, token_type_map,
    max_horizon=MAX_HORIZON, max_length=256,
):
    """Control pass: collect position-aware means, per-layer stds, and
    per-sequence extended metrics (top1, top5, logprob, rank, token types)
    for H1–H8."""
    base = adapter.get_base_model(model)
    layers = adapter.get_layers(base)
    n_layers = len(layers)
    d_model = model.config.hidden_size

    pos_sums = {l: torch.zeros(max_length, d_model, dtype=torch.float32) for l in range(n_layers)}
    pos_counts = {l: torch.zeros(max_length, dtype=torch.int64) for l in range(n_layers)}
    # For noise ablation: accumulate sum-of-squares for std computation
    sq_sums = {l: torch.zeros(d_model, dtype=torch.float64) for l in range(n_layers)}
    global_sums = {l: torch.zeros(d_model, dtype=torch.float64) for l in range(n_layers)}
    global_count = {l: 0 for l in range(n_layers)}

    collector = HiddenStateCollector(model, adapter)
    collector.register()
    results = []

    try:
        for seq_idx, text in enumerate(texts):
            collector.clear()
            inputs = tokenizer(text, return_tensors="pt", truncation=True,
                               max_length=max_length, padding=False)
            input_ids = inputs["input_ids"].to(device)
            T = input_ids.shape[1]

            with torch.no_grad():
                outputs = model(input_ids)
                logits = outputs.logits[0].float()  # [T, V]

            # Accumulate means and stds
            for l, h in collector.hidden_states.items():
                h_cpu = h[0].float().cpu()
                slen = h_cpu.shape[0]
                pos_sums[l][:slen] += h_cpu
                pos_counts[l][:slen] += 1
                global_sums[l] += h_cpu.double().sum(dim=0)
                sq_sums[l] += (h_cpu.double() ** 2).sum(dim=0)
                global_count[l] += slen

            # Extended metrics per horizon
            log_probs = F.log_softmax(logits, dim=-1)
            ids_cpu = input_ids[0].cpu()
            seq_result = {"seq_idx": seq_idx, "n_tokens": int(T)}

            for k in range(1, max_horizon + 1):
                n_valid = T - k
                if n_valid <= 0:
                    for pfx in ("top1", "top5", "logprob_sum", "rank_sum",
                                "num_top1", "num_total", "punct_top1", "punct_total",
                                "ws_top1", "ws_total", "func_top1", "func_total",
                                "content_top1", "content_total"):
                        seq_result[f"H{k}_{pfx}"] = 0
                    seq_result[f"H{k}_total"] = 0
                    continue

                pred_logits = logits[:n_valid]
                pred_lp = log_probs[:n_valid]
                targets = ids_cpu[k:k + n_valid]

                # Top-1
                top1 = (pred_logits.argmax(dim=-1).cpu() == targets)
                # Top-5
                top5_idx = pred_logits.topk(5, dim=-1).indices.cpu()
                top5 = (top5_idx == targets.unsqueeze(1)).any(dim=1)
                # Log-prob of target
                tgt_lp = pred_lp[torch.arange(n_valid), targets].cpu()
                # Rank of target (0 = top)
                tgt_logit = pred_logits[torch.arange(n_valid), targets]
                ranks = (pred_logits > tgt_logit.unsqueeze(1)).sum(dim=1).cpu()

                seq_result[f"H{k}_top1"] = int(top1.sum().item())
                seq_result[f"H{k}_top5"] = int(top5.sum().item())
                seq_result[f"H{k}_total"] = int(n_valid)
                seq_result[f"H{k}_logprob_sum"] = float(tgt_lp.sum().item())
                seq_result[f"H{k}_rank_sum"] = float(ranks.float().sum().item())

                # Token-type stratification
                for ttype in ("number", "punctuation", "whitespace",
                              "function_word", "content_word"):
                    mask = torch.tensor([token_type_map.get(int(t), "content_word") == ttype
                                         for t in targets], dtype=torch.bool)
                    short = ttype[:4] if ttype != "content_word" else "content"
                    if ttype == "function_word":
                        short = "func"
                    elif ttype == "whitespace":
                        short = "ws"
                    elif ttype == "punctuation":
                        short = "punct"
                    elif ttype == "number":
                        short = "num"
                    seq_result[f"H{k}_{short}_top1"] = int(top1[mask].sum().item()) if mask.any() else 0
                    seq_result[f"H{k}_{short}_total"] = int(mask.sum().item())

            results.append(seq_result)
            collector.clear()
            del logits, outputs, log_probs
            if device.type == "cuda" and seq_idx % 50 == 0:
                torch.cuda.empty_cache()
            if (seq_idx + 1) % 100 == 0:
                print(f"    Control: {seq_idx + 1}/{len(texts)}", file=sys.stderr)
    finally:
        collector.remove()

    # Compute means and stds
    pos_means = {}
    layer_stds = {}
    for l in range(n_layers):
        counts = pos_counts[l].unsqueeze(1).clamp(min=1).float()
        pos_means[l] = pos_sums[l] / counts
        n = max(global_count[l], 1)
        mean = global_sums[l] / n
        var = sq_sums[l] / n - mean ** 2
        layer_stds[l] = var.clamp(min=0).sqrt().float()

    return pos_means, layer_stds, results


def _extended_ablation_pass(
    model, tokenizer, adapter, texts, device, token_type_map,
    ablation_config: Dict,
    max_horizon=MAX_HORIZON, max_length=256,
):
    """Run forward pass with ablation hooks; collect same extended metrics.

    ablation_config keys:
      type: "mean_blend" | "noise" | "skip"
      layers: list of layer indices
      pos_means: {layer: tensor} (for mean_blend)
      alpha: float (for mean_blend)
      layer_stds: {layer: tensor} (for noise)
      noise_scale: float (for noise)
    """
    base = adapter.get_base_model(model)
    layers = adapter.get_layers(base)
    hooks = []

    abl_type = ablation_config["type"]
    abl_layers = ablation_config["layers"]

    if abl_type == "mean_blend":
        alpha = ablation_config.get("alpha", ALPHA)
        for l_idx in abl_layers:
            pm = ablation_config["pos_means"][l_idx].to(device)
            def _make_hook(pos_mean, a):
                def fn(module, inp, out):
                    if isinstance(out, tuple):
                        h = out[0]
                        slen = h.shape[1]
                        m = pos_mean[:slen].to(h.dtype).unsqueeze(0).expand_as(h)
                        return (a * m + (1 - a) * h,) + out[1:]
                    else:
                        slen = out.shape[1]
                        m = pos_mean[:slen].to(out.dtype).unsqueeze(0).expand_as(out)
                        return a * m + (1 - a) * out
                return fn
            hooks.append(layers[l_idx].register_forward_hook(_make_hook(pm, alpha)))

    elif abl_type == "noise":
        noise_scale = ablation_config.get("noise_scale", 0.5)
        for l_idx in abl_layers:
            std = ablation_config["layer_stds"][l_idx].to(device) * noise_scale
            def _make_hook(nstd):
                def fn(module, inp, out):
                    if isinstance(out, tuple):
                        h = out[0]
                        noise = torch.randn_like(h) * nstd.to(h.dtype)
                        return (h + noise,) + out[1:]
                    else:
                        noise = torch.randn_like(out) * nstd.to(out.dtype)
                        return out + noise
                return fn
            hooks.append(layers[l_idx].register_forward_hook(_make_hook(std)))

    elif abl_type == "skip":
        for l_idx in abl_layers:
            def _make_hook():
                def fn(module, inp, out):
                    h_in = inp[0]
                    if isinstance(out, tuple):
                        return (h_in,) + out[1:]
                    return h_in
                return fn
            hooks.append(layers[l_idx].register_forward_hook(_make_hook()))

    results = []
    try:
        for seq_idx, text in enumerate(texts):
            inputs = tokenizer(text, return_tensors="pt", truncation=True,
                               max_length=max_length, padding=False)
            input_ids = inputs["input_ids"].to(device)
            T = input_ids.shape[1]

            with torch.no_grad():
                outputs = model(input_ids)
                logits = outputs.logits[0].float()

            log_probs = F.log_softmax(logits, dim=-1)
            ids_cpu = input_ids[0].cpu()
            seq_result = {"seq_idx": seq_idx, "n_tokens": int(T)}

            for k in range(1, max_horizon + 1):
                n_valid = T - k
                if n_valid <= 0:
                    for pfx in ("top1", "top5", "logprob_sum", "rank_sum",
                                "num_top1", "num_total", "punct_top1", "punct_total",
                                "ws_top1", "ws_total", "func_top1", "func_total",
                                "content_top1", "content_total"):
                        seq_result[f"H{k}_{pfx}"] = 0
                    seq_result[f"H{k}_total"] = 0
                    continue

                pred_logits = logits[:n_valid]
                pred_lp = log_probs[:n_valid]
                targets = ids_cpu[k:k + n_valid]

                top1 = (pred_logits.argmax(dim=-1).cpu() == targets)
                top5_idx = pred_logits.topk(5, dim=-1).indices.cpu()
                top5 = (top5_idx == targets.unsqueeze(1)).any(dim=1)
                tgt_lp = pred_lp[torch.arange(n_valid), targets].cpu()
                tgt_logit = pred_logits[torch.arange(n_valid), targets]
                ranks = (pred_logits > tgt_logit.unsqueeze(1)).sum(dim=1).cpu()

                seq_result[f"H{k}_top1"] = int(top1.sum().item())
                seq_result[f"H{k}_top5"] = int(top5.sum().item())
                seq_result[f"H{k}_total"] = int(n_valid)
                seq_result[f"H{k}_logprob_sum"] = float(tgt_lp.sum().item())
                seq_result[f"H{k}_rank_sum"] = float(ranks.float().sum().item())

                for ttype in ("number", "punctuation", "whitespace",
                              "function_word", "content_word"):
                    mask = torch.tensor([token_type_map.get(int(t), "content_word") == ttype
                                         for t in targets], dtype=torch.bool)
                    short = {"number": "num", "punctuation": "punct",
                             "whitespace": "ws", "function_word": "func",
                             "content_word": "content"}[ttype]
                    seq_result[f"H{k}_{short}_top1"] = int(top1[mask].sum().item()) if mask.any() else 0
                    seq_result[f"H{k}_{short}_total"] = int(mask.sum().item())

            results.append(seq_result)
            del logits, outputs, log_probs
            if device.type == "cuda" and seq_idx % 50 == 0:
                torch.cuda.empty_cache()
            if (seq_idx + 1) % 100 == 0:
                print(f"    Ablation ({abl_type}): {seq_idx + 1}/{len(texts)}",
                      file=sys.stderr)
    finally:
        for h in hooks:
            h.remove()

    return results


# ── Statistics ───────────────────────────────────────────────────────────

def _seq_metric(seq, k, metric):
    """Extract per-sequence metric value for horizon k."""
    total = seq.get(f"H{k}_total", 0)
    if total == 0:
        return 0.0
    if metric == "top1":
        return seq[f"H{k}_top1"] / total
    elif metric == "top5":
        return seq[f"H{k}_top5"] / total
    elif metric == "logprob":
        return seq[f"H{k}_logprob_sum"] / total
    elif metric == "rank":
        return seq[f"H{k}_rank_sum"] / total
    elif metric.startswith("content_top1"):
        ct = seq.get(f"H{k}_content_total", 0)
        return seq.get(f"H{k}_content_top1", 0) / ct if ct > 0 else None
    elif metric.startswith("num_top1"):
        ct = seq.get(f"H{k}_num_total", 0)
        return seq.get(f"H{k}_num_top1", 0) / ct if ct > 0 else None
    elif metric.startswith("punct_top1"):
        ct = seq.get(f"H{k}_punct_total", 0)
        return seq.get(f"H{k}_punct_top1", 0) / ct if ct > 0 else None
    return 0.0


def compute_cai_extended(ctrl_r, ctrl_n, early_r, early_n, late_r, late_n,
                         metrics=("top1", "top5", "logprob", "rank"),
                         horizons=range(1, MAX_HORIZON + 1)):
    """Compute CAI for each metric × horizon with bootstrap CI and
    permutation test.  Also return full raw component table."""
    results = {}
    for metric in metrics:
        for k in horizons:
            cr = np.array([_seq_metric(s, k, metric) for s in ctrl_r])
            cn = np.array([_seq_metric(s, k, metric) for s in ctrl_n])
            er = np.array([_seq_metric(s, k, metric) for s in early_r])
            en = np.array([_seq_metric(s, k, metric) for s in early_n])
            lr = np.array([_seq_metric(s, k, metric) for s in late_r])
            ln = np.array([_seq_metric(s, k, metric) for s in late_n])

            # RAW components
            d_e_r = float(np.mean(cr - er))  # early damage on reasoning
            d_e_n = float(np.mean(cn - en))  # early damage on non-reasoning
            d_l_r = float(np.mean(cr - lr))  # late damage on reasoning
            d_l_n = float(np.mean(cn - ln))  # late damage on non-reasoning
            cai = (d_e_r - d_e_n) - (d_l_r - d_l_n)

            # For logprob metric, sign convention: damage = ctrl - ablated,
            # but logprob is negative. More negative = worse.
            # damage = mean_ctrl_logprob - mean_ablated_logprob
            # positive damage = ablation made things worse (lower logprob)
            # CAI sign: same interpretation as top1

            # Bootstrap CI
            boot = []
            for _ in range(N_BOOT):
                ir = RNG.integers(0, len(cr), len(cr))
                inn = RNG.integers(0, len(cn), len(cn))
                b = (np.mean(cr[ir] - er[ir]) - np.mean(cn[inn] - en[inn])) \
                    - (np.mean(cr[ir] - lr[ir]) - np.mean(cn[inn] - ln[inn]))
                boot.append(b)
            boot = np.array(boot)
            lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

            # Permutation test
            combined_c = np.concatenate([cr, cn])
            combined_e = np.concatenate([er, en])
            combined_l = np.concatenate([lr, ln])
            nr = len(cr)
            perm_vals = []
            for _ in range(N_PERM):
                perm = RNG.permutation(len(combined_c))
                pc, pn = combined_c[perm[:nr]], combined_c[perm[nr:]]
                pe, pen = combined_e[perm[:nr]], combined_e[perm[nr:]]
                pl, pln = combined_l[perm[:nr]], combined_l[perm[nr:]]
                pv = (np.mean(pc - pe) - np.mean(pn - pen)) \
                    - (np.mean(pc - pl) - np.mean(pn - pln))
                perm_vals.append(pv)
            perm_p = float(np.mean(np.array(perm_vals) >= cai))

            key = f"H{k}_{metric}"
            results[key] = {
                "cai": float(cai),
                "ci": [lo, hi],
                "excl_zero": bool(lo > 0 or hi < 0),
                "perm_p": perm_p,
                "raw_components": {
                    "ctrl_reasoning": float(np.mean(cr)),
                    "ctrl_nonreasoning": float(np.mean(cn)),
                    "early_abl_reasoning": float(np.mean(er)),
                    "early_abl_nonreasoning": float(np.mean(en)),
                    "late_abl_reasoning": float(np.mean(lr)),
                    "late_abl_nonreasoning": float(np.mean(ln)),
                    "D_early_reasoning": d_e_r,
                    "D_early_nonreasoning": d_e_n,
                    "D_late_reasoning": d_l_r,
                    "D_late_nonreasoning": d_l_n,
                },
                "n_reasoning": int(len(cr)),
                "n_nonreasoning": int(len(cn)),
            }

    return results


def compute_token_stratified_cai(ctrl_r, ctrl_n, early_r, early_n,
                                  late_r, late_n, horizons=(3, 5)):
    """Compute CAI separately for each token type at selected horizons."""
    token_types = {"content": "content_top1", "number": "num_top1",
                   "punctuation": "punct_top1"}
    results = {}
    for ttype, metric_name in token_types.items():
        for k in horizons:
            vals = {"cr": [], "cn": [], "er": [], "en": [], "lr": [], "ln": []}
            labels = {"cr": ctrl_r, "cn": ctrl_n, "er": early_r,
                      "en": early_n, "lr": late_r, "ln": late_n}
            for lbl, seqs in labels.items():
                for s in seqs:
                    v = _seq_metric(s, k, metric_name)
                    if v is not None:
                        vals[lbl].append(v)
            # Only compute if enough data
            min_n = min(len(v) for v in vals.values())
            if min_n < 10:
                results[f"H{k}_{ttype}"] = {"cai": None, "n": min_n,
                                             "note": "insufficient data"}
                continue
            # Truncate to same length
            n = min_n
            cr = np.array(vals["cr"][:n])
            cn = np.array(vals["cn"][:n])
            er = np.array(vals["er"][:n])
            en = np.array(vals["en"][:n])
            lr = np.array(vals["lr"][:n])
            ln = np.array(vals["ln"][:n])
            cai = float((np.mean(cr - er) - np.mean(cn - en))
                        - (np.mean(cr - lr) - np.mean(cn - ln)))
            # Bootstrap
            boot = []
            for _ in range(N_BOOT):
                idx = RNG.integers(0, n, n)
                b = (np.mean(cr[idx] - er[idx]) - np.mean(cn[idx] - en[idx])) \
                    - (np.mean(cr[idx] - lr[idx]) - np.mean(cn[idx] - ln[idx]))
                boot.append(b)
            boot = np.array(boot)
            lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
            results[f"H{k}_{ttype}"] = {
                "cai": cai, "ci": [lo, hi],
                "excl_zero": bool(lo > 0 or hi < 0), "n": n,
            }
    return results


# ── Band helpers ─────────────────────────────────────────────────────────

def get_bands(n_layers):
    t = n_layers // 3
    return {"early": list(range(0, t)), "late": list(range(2 * t, n_layers))}


def get_sliding_windows(n_layers, window_size=3, stride=3):
    """Return list of (start, layers) for sliding-window ablation."""
    windows = []
    for start in range(0, n_layers - window_size + 1, stride):
        layers = list(range(start, start + window_size))
        windows.append((start, layers))
    return windows


# ── Main runner ──────────────────────────────────────────────────────────

def run_for_model(model_id, n_seqs, tasks):
    short = model_id.split("/")[-1]
    print(f"\n{'='*70}")
    print(f"MODEL: {short}")
    print(f"{'='*70}")

    loaded = load_model_and_tokenizer(model_id)
    model, tokenizer, device = loaded.model, loaded.tokenizer, loaded.device
    adapter = resolve_adapter(model)
    base = adapter.get_base_model(model)
    n_layers = len(adapter.get_layers(base))
    bands = get_bands(n_layers)

    print(f"  Layers: {n_layers}, Early: {bands['early']}, Late: {bands['late']}")
    print(f"  Building token type map...")
    token_type_map = _build_token_type_map(tokenizer)

    # Load data
    print(f"  Loading GSM8K...")
    gsm8k_raw = load_gsm8k(tokenizer, n=n_seqs + 100)
    print(f"  Loading Wikitext...")
    wiki_raw = load_wikitext(tokenizer, n=n_seqs + 100)
    gsm8k, wiki = length_match(gsm8k_raw, wiki_raw, target=n_seqs)
    gsm8k_texts = [s["text"] for s in gsm8k]
    wiki_texts = [s["text"] for s in wiki]
    print(f"  Matched: {len(gsm8k_texts)} GSM8K, {len(wiki_texts)} Wiki")

    model_results = {"model": short, "n_layers": n_layers,
                     "n_reasoning": len(gsm8k_texts),
                     "n_nonreasoning": len(wiki_texts)}

    # ── extended_metrics+target_type_stratification: Extended control + mean-blend ablation ────────────────
    if "extended_metrics" in tasks or "target_type_stratification" in tasks:
        print(f"\n  ── extended_metrics: Extended metrics + raw components ──")

        print(f"  Control pass (GSM8K)...")
        r_means, r_stds, ctrl_r = _extended_control_pass(
            model, tokenizer, adapter, gsm8k_texts, device, token_type_map)
        print(f"  Control pass (Wiki)...")
        n_means, n_stds, ctrl_n = _extended_control_pass(
            model, tokenizer, adapter, wiki_texts, device, token_type_map)

        mean_blend_cfg_early = {
            "type": "mean_blend", "layers": bands["early"],
            "pos_means": r_means, "alpha": ALPHA,
        }
        mean_blend_cfg_late = {
            "type": "mean_blend", "layers": bands["late"],
            "pos_means": r_means, "alpha": ALPHA,
        }
        mean_blend_cfg_early_n = {
            "type": "mean_blend", "layers": bands["early"],
            "pos_means": n_means, "alpha": ALPHA,
        }
        mean_blend_cfg_late_n = {
            "type": "mean_blend", "layers": bands["late"],
            "pos_means": n_means, "alpha": ALPHA,
        }

        print(f"  Early mean-blend (GSM8K)...")
        early_r = _extended_ablation_pass(
            model, tokenizer, adapter, gsm8k_texts, device,
            token_type_map, mean_blend_cfg_early)
        print(f"  Early mean-blend (Wiki)...")
        early_n = _extended_ablation_pass(
            model, tokenizer, adapter, wiki_texts, device,
            token_type_map, mean_blend_cfg_early_n)
        print(f"  Late mean-blend (GSM8K)...")
        late_r = _extended_ablation_pass(
            model, tokenizer, adapter, gsm8k_texts, device,
            token_type_map, mean_blend_cfg_late)
        print(f"  Late mean-blend (Wiki)...")
        late_n = _extended_ablation_pass(
            model, tokenizer, adapter, wiki_texts, device,
            token_type_map, mean_blend_cfg_late_n)

        print(f"  Computing extended CAI...")
        r1 = compute_cai_extended(ctrl_r, ctrl_n, early_r, early_n, late_r, late_n)
        model_results["extended_metrics_extended_cai"] = r1

        # extended_metrics summary
        for metric in ("top1", "top5", "logprob", "rank"):
            key = f"H3_{metric}"
            d = r1[key]
            sign = "+" if d["cai"] > 0 else ""
            status = "PASS" if d["excl_zero"] and d["cai"] > 0 else \
                     "NEG" if d["excl_zero"] and d["cai"] < 0 else "NS"
            print(f"    H3 {metric}: CAI={sign}{d['cai']:.5f} "
                  f"[{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] "
                  f"perm_p={d['perm_p']:.4f} → {status}")

        # target_type_stratification: Token-type stratification
        if "target_type_stratification" in tasks:
            print(f"\n  ── target_type_stratification: Token-type stratification ──")
            r2 = compute_token_stratified_cai(
                ctrl_r, ctrl_n, early_r, early_n, late_r, late_n)
            model_results["target_type_stratification_token_stratified"] = r2
            for key, d in r2.items():
                if d.get("cai") is not None:
                    sign = "+" if d["cai"] > 0 else ""
                    status = "PASS" if d["excl_zero"] and d["cai"] > 0 else "NS"
                    print(f"    {key}: CAI={sign}{d['cai']:.5f} "
                          f"[{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] n={d['n']} → {status}")
                else:
                    print(f"    {key}: {d.get('note', 'n/a')} (n={d.get('n', 0)})")

    # ── alternative_interventions: Alternative interventions ────────────────────────────────
    if "alternative_interventions" in tasks:
        print(f"\n  ── alternative_interventions: Alternative interventions ──")
        # Need means/stds from extended_metrics control pass; recompute if extended_metrics wasn't run
        if "extended_metrics" not in tasks:
            print(f"  Control pass (GSM8K) for alternative_interventions...")
            r_means, r_stds, ctrl_r = _extended_control_pass(
                model, tokenizer, adapter, gsm8k_texts, device, token_type_map)
            print(f"  Control pass (Wiki) for alternative_interventions...")
            n_means, n_stds, ctrl_n = _extended_control_pass(
                model, tokenizer, adapter, wiki_texts, device, token_type_map)

        r3 = {}
        for intervention_name, make_cfg in [
            ("noise", lambda band, stds: {
                "type": "noise", "layers": band,
                "layer_stds": stds, "noise_scale": 0.5,
            }),
            ("skip", lambda band, stds: {
                "type": "skip", "layers": band,
            }),
        ]:
            print(f"  {intervention_name}: early(GSM8K)...")
            ie_r = _extended_ablation_pass(
                model, tokenizer, adapter, gsm8k_texts, device,
                token_type_map, make_cfg(bands["early"], r_stds))
            print(f"  {intervention_name}: early(Wiki)...")
            ie_n = _extended_ablation_pass(
                model, tokenizer, adapter, wiki_texts, device,
                token_type_map, make_cfg(bands["early"], n_stds))
            print(f"  {intervention_name}: late(GSM8K)...")
            il_r = _extended_ablation_pass(
                model, tokenizer, adapter, gsm8k_texts, device,
                token_type_map, make_cfg(bands["late"], r_stds))
            print(f"  {intervention_name}: late(Wiki)...")
            il_n = _extended_ablation_pass(
                model, tokenizer, adapter, wiki_texts, device,
                token_type_map, make_cfg(bands["late"], n_stds))

            cai_res = compute_cai_extended(
                ctrl_r, ctrl_n, ie_r, ie_n, il_r, il_n,
                metrics=("top1", "logprob"), horizons=(3, 5))
            r3[intervention_name] = cai_res
            for key, d in cai_res.items():
                sign = "+" if d["cai"] > 0 else ""
                status = "PASS" if d["excl_zero"] and d["cai"] > 0 else "NS"
                print(f"    {intervention_name} {key}: CAI={sign}{d['cai']:.5f} "
                      f"[{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] → {status}")

        model_results["alternative_interventions_alternative_interventions"] = r3

    # ── depth_profile: Sliding-window depth profile ─────────────────────────────
    if "depth_profile" in tasks:
        print(f"\n  ── depth_profile: Sliding-window depth profile ──")
        if "extended_metrics" not in tasks and "alternative_interventions" not in tasks:
            print(f"  Control pass for depth_profile...")
            r_means, r_stds, ctrl_r = _extended_control_pass(
                model, tokenizer, adapter, gsm8k_texts, device, token_type_map)
            n_means, n_stds, ctrl_n = _extended_control_pass(
                model, tokenizer, adapter, wiki_texts, device, token_type_map)

        windows = get_sliding_windows(n_layers, window_size=3, stride=2)
        r4 = {}
        for start, w_layers in windows:
            tag = f"L{w_layers[0]}-{w_layers[-1]}"
            cfg_r = {"type": "mean_blend", "layers": w_layers,
                     "pos_means": r_means, "alpha": ALPHA}
            cfg_n = {"type": "mean_blend", "layers": w_layers,
                     "pos_means": n_means, "alpha": ALPHA}
            print(f"  Window {tag} (GSM8K)...")
            w_r = _extended_ablation_pass(
                model, tokenizer, adapter, gsm8k_texts, device,
                token_type_map, cfg_r, max_horizon=5)
            print(f"  Window {tag} (Wiki)...")
            w_n = _extended_ablation_pass(
                model, tokenizer, adapter, wiki_texts, device,
                token_type_map, cfg_n, max_horizon=5)

            # Compute damage differential (simplified: no late subtraction)
            for k in (1, 3, 5):
                dr = np.array([_seq_metric(s, k, "top1") for s in ctrl_r]) \
                    - np.array([_seq_metric(s, k, "top1") for s in w_r])
                dn = np.array([_seq_metric(s, k, "top1") for s in ctrl_n]) \
                    - np.array([_seq_metric(s, k, "top1") for s in w_n])
                diff = float(np.mean(dr) - np.mean(dn))
                # Bootstrap
                boot = []
                for _ in range(N_BOOT):
                    ir = RNG.integers(0, len(dr), len(dr))
                    inn = RNG.integers(0, len(dn), len(dn))
                    boot.append(np.mean(dr[ir]) - np.mean(dn[inn]))
                boot = np.array(boot)
                lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
                r4[f"{tag}_H{k}"] = {
                    "damage_diff": diff, "ci": [lo, hi],
                    "excl_zero": bool(lo > 0 or hi < 0),
                    "window_layers": w_layers,
                    "center_frac": float(np.mean(w_layers) / n_layers),
                }

        model_results["depth_profile_sliding_window"] = r4
        # Print depth profile
        print(f"  H3 depth profile:")
        for key in sorted(k for k in r4 if "H3" in k):
            d = r4[key]
            sign = "+" if d["damage_diff"] > 0 else ""
            star = "*" if d["excl_zero"] else " "
            print(f"    {key}: {sign}{d['damage_diff']:.5f} "
                  f"[{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] {star}")

    # ── shuffled_rationale: Within-dataset shuffled rationale ────────────────────────
    if "shuffled_rationale" in tasks:
        print(f"\n  ── shuffled_rationale: Within-dataset shuffled rationale control ──")
        if "extended_metrics" not in tasks and "alternative_interventions" not in tasks and "depth_profile" not in tasks:
            r_means, r_stds, ctrl_r = _extended_control_pass(
                model, tokenizer, adapter, gsm8k_texts, device, token_type_map)

        # Create shuffled versions of the same GSM8K sequences
        print(f"  Creating shuffled rationales...")
        gsm8k_shuffled = load_gsm8k_shuffled(tokenizer, gsm8k)
        # Length-match shuffled with original
        gsm8k_sh_matched, gsm8k_orig_matched = length_match(
            gsm8k_shuffled, gsm8k, target=len(gsm8k_texts))
        sh_texts = [s["text"] for s in gsm8k_sh_matched]
        orig_texts = [s["text"] for s in gsm8k_orig_matched]
        print(f"  Matched: {len(orig_texts)} original, {len(sh_texts)} shuffled")

        # Control pass for shuffled
        print(f"  Control pass (shuffled)...")
        sh_means, _, ctrl_sh = _extended_control_pass(
            model, tokenizer, adapter, sh_texts, device, token_type_map)
        # Re-run control for matched original subset
        print(f"  Control pass (original matched)...")
        orig_means, _, ctrl_orig = _extended_control_pass(
            model, tokenizer, adapter, orig_texts, device, token_type_map)

        # Ablation: early/late on both original and shuffled
        print(f"  Early mean-blend (original)...")
        early_orig = _extended_ablation_pass(
            model, tokenizer, adapter, orig_texts, device, token_type_map,
            {"type": "mean_blend", "layers": bands["early"],
             "pos_means": orig_means, "alpha": ALPHA})
        print(f"  Late mean-blend (original)...")
        late_orig = _extended_ablation_pass(
            model, tokenizer, adapter, orig_texts, device, token_type_map,
            {"type": "mean_blend", "layers": bands["late"],
             "pos_means": orig_means, "alpha": ALPHA})
        print(f"  Early mean-blend (shuffled)...")
        early_sh = _extended_ablation_pass(
            model, tokenizer, adapter, sh_texts, device, token_type_map,
            {"type": "mean_blend", "layers": bands["early"],
             "pos_means": sh_means, "alpha": ALPHA})
        print(f"  Late mean-blend (shuffled)...")
        late_sh = _extended_ablation_pass(
            model, tokenizer, adapter, sh_texts, device, token_type_map,
            {"type": "mean_blend", "layers": bands["late"],
             "pos_means": sh_means, "alpha": ALPHA})

        r5 = compute_cai_extended(
            ctrl_orig, ctrl_sh, early_orig, early_sh, late_orig, late_sh,
            metrics=("top1", "logprob"), horizons=(1, 3, 5))
        model_results["shuffled_rationale_shuffled_rationale"] = r5

        for key, d in r5.items():
            sign = "+" if d["cai"] > 0 else ""
            status = "PASS" if d["excl_zero"] and d["cai"] > 0 else "NS"
            print(f"    {key}: CAI={sign}{d['cai']:.5f} "
                  f"[{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] → {status}")

    # Save
    out_path = OUTPUT_DIR / f"{short}_results.json"
    with open(out_path, "w") as f:
        json.dump(model_results, f, indent=2, default=str)
    print(f"\n  Saved: {out_path}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return model_results


def write_cross_model_summary(all_results):
    """Write a cross-model summary JSON."""
    summary = {"models": {}, "verdict": {}}

    for res in all_results:
        short = res["model"]
        summary["models"][short] = {}

        # extended_metrics: headline metrics
        if "extended_metrics_extended_cai" in res:
            r1 = res["extended_metrics_extended_cai"]
            for metric in ("top1", "top5", "logprob", "rank"):
                key = f"H3_{metric}"
                if key in r1:
                    d = r1[key]
                    summary["models"][short][f"extended_metrics_{key}"] = {
                        "cai": d["cai"], "ci": d["ci"],
                        "pass": d["excl_zero"] and d["cai"] > 0,
                    }

        # target_type_stratification: content-word CAI
        if "target_type_stratification_token_stratified" in res:
            r2 = res["target_type_stratification_token_stratified"]
            for key, d in r2.items():
                if d.get("cai") is not None:
                    summary["models"][short][f"target_type_stratification_{key}"] = {
                        "cai": d["cai"], "ci": d["ci"],
                        "pass": d.get("excl_zero", False) and d["cai"] > 0,
                    }

        # alternative_interventions: alternative interventions
        if "alternative_interventions_alternative_interventions" in res:
            for itype, cais in res["alternative_interventions_alternative_interventions"].items():
                for key, d in cais.items():
                    summary["models"][short][f"alternative_interventions_{itype}_{key}"] = {
                        "cai": d["cai"], "ci": d["ci"],
                        "pass": d["excl_zero"] and d["cai"] > 0,
                    }

        # shuffled_rationale: shuffled rationale
        if "shuffled_rationale_shuffled_rationale" in res:
            for key, d in res["shuffled_rationale_shuffled_rationale"].items():
                summary["models"][short][f"shuffled_rationale_{key}"] = {
                    "cai": d["cai"], "ci": d["ci"],
                    "pass": d["excl_zero"] and d["cai"] > 0,
                }

    # Verdict: count passes across models
    all_keys = set()
    for m_data in summary["models"].values():
        all_keys.update(m_data.keys())

    for key in sorted(all_keys):
        passes = sum(1 for m in summary["models"].values()
                     if m.get(key, {}).get("pass", False))
        total = sum(1 for m in summary["models"].values() if key in m)
        summary["verdict"][key] = f"{passes}/{total} PASS"

    out_path = OUTPUT_DIR / "cross_model_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nCross-model summary: {out_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Shared CAI evaluation utilities")
    parser.add_argument("--model", default=None,
                        help="Filter to model containing this string")
    parser.add_argument("--n-seqs", type=int, default=350)
    parser.add_argument("--tasks", default="extended_metrics,target_type_stratification,alternative_interventions,depth_profile,shuffled_rationale",
                        help="Comma-separated tasks to run")
    args = parser.parse_args()

    tasks = {p.strip() for p in args.tasks.split(",") if p.strip()}
    models = MODELS if args.model is None else \
        [m for m in MODELS if args.model.lower() in m.lower()]

    print("=" * 70)
    print("SHARED CAI EVALUATION RUNNER")
    print(f"Models: {[m.split('/')[-1] for m in models]}")
    print(f"Tasks: {sorted(tasks)}")
    print(f"N per side: {args.n_seqs}")
    print("=" * 70)

    all_results = []
    for model_id in models:
        res = run_for_model(model_id, args.n_seqs, tasks)
        all_results.append(res)

    if len(all_results) > 1:
        summary = write_cross_model_summary(all_results)

        # Print final verdict
        print("\n" + "=" * 70)
        print("FINAL CROSS-MODEL VERDICT")
        print("=" * 70)
        for key, verdict in sorted(summary["verdict"].items()):
            print(f"  {key}: {verdict}")

    print("\nDone.")


if __name__ == "__main__":
    main()
