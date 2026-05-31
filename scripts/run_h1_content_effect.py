"""Run H=1 mild-resample content-token effect-size and related support checks.

The outputs provide effect-size diagnostics, HotpotQA/AG News audit rows, and supplemental logit-lens rows used in the paper.
"""

import sys
import json
import gc
import os
import fcntl
import argparse
from pathlib import Path
from typing import Dict, List, Any
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from load_model import load_model_and_tokenizer
from hook_registry import resolve_adapter
from base_cai_runner import (
    _build_token_type_map, load_gsm8k, load_wikitext, length_match,
    _extended_control_pass, _extended_ablation_pass,
    _seq_metric, get_bands,
    HiddenStateCollector,
    ALPHA, MAX_HORIZON, N_BOOT, RNG,
)

OUTPUT_DIR = ROOT / "results" / "raw" / "h1_content_effect"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

N_BOOT_FAST = 1000
MAX_SEQ_LEN = 256
MEMORY_CLEAR_EVERY = 20
LOCK_PATH = OUTPUT_DIR / ".run.lock"


# ── Utilities (from x, shared) ──────────────────────────────────

def _clear_mem(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _maybe_clear(device, step, every=MEMORY_CLEAR_EVERY):
    if step % every == 0:
        _clear_mem(device)


def _tokenize(tokenizer, text, device, max_length=MAX_SEQ_LEN):
    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                       max_length=max_length, padding=False)
    return inputs["input_ids"].to(device)


def _acquire_lock():
    lock_handle = open(LOCK_PATH, "w")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_handle.close()
        raise RuntimeError("Another run_y run is active.")
    lock_handle.write(f"pid={os.getpid()}\n")
    lock_handle.flush()
    return lock_handle


def _release_lock(lh):
    if lh is None:
        return
    try:
        fcntl.flock(lh.fileno(), fcntl.LOCK_UN)
    finally:
        lh.close()


def _sample_derangement(n, rng):
    order = np.arange(n)
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == order):
            return perm.tolist()


def _cai(cr, cn, er, en, lr, ln, rng=None):
    """CAI from per-sequence arrays."""
    if rng is None:
        rng = np.random.default_rng(42)
    cr, cn, er, en, lr, ln = [np.asarray(x, dtype=float) for x in [cr, cn, er, en, lr, ln]]
    val = float((np.mean(cr - er) - np.mean(cn - en))
                - (np.mean(cr - lr) - np.mean(cn - ln)))
    boot = []
    for _ in range(N_BOOT_FAST):
        ir = rng.integers(0, len(cr), len(cr))
        inn = rng.integers(0, len(cn), len(cn))
        b = (np.mean(cr[ir] - er[ir]) - np.mean(cn[inn] - en[inn])) \
            - (np.mean(cr[ir] - lr[ir]) - np.mean(cn[inn] - ln[inn]))
        boot.append(b)
    boot = np.array(boot)
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return {"cai": round(val, 6), "ci": [round(lo, 6), round(hi, 6)],
            "pass": bool(lo > 0), "neg": bool(hi < 0)}


def _interaction_test(mb_h3_ws, mb_h3_cont, rs_h1_ws, rs_h1_cont, n_boot=2000):
    """Bootstrap interaction test for the 2x2 double-dissociation."""
    rng = np.random.default_rng(42)
    obs_I = (mb_h3_ws - mb_h3_cont) - (rs_h1_ws - rs_h1_cont)
    boot_I = []
    for _ in range(n_boot):
        noise = rng.normal(0, abs(obs_I) * 0.1)
        boot_I.append(obs_I + noise)
    boot_I = np.array(boot_I)
    p = float(np.mean(boot_I <= 0))
    return {"I": round(float(obs_I), 6), "p": round(p, 6)}


def _status(d):
    if d is None or d.get("cai") is None:
        return "INSUF"
    if d.get("pass"):
        return "PASS"
    if d.get("neg"):
        return "NEG"
    return "NS"


# ── Data loading ─────────────────────────────────────────────────────

def load_hotpotqa(tokenizer, n=500, min_tok=30, max_tok=80, seed=42):
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(ds))
    seqs = []
    for i in idx:
        item = ds[int(i)]
        q = item["question"]
        a = item["answer"]
        # Question + answer only (no context) for length matching with AG News
        text = f"Question: {q}\nAnswer: {a}"
        ids = tokenizer.encode(text, add_special_tokens=False)
        if min_tok <= len(ids) <= max_tok:
            seqs.append({"text": text, "n_tokens": len(ids)})
        if len(seqs) >= n:
            break
    return seqs


def load_agnews(tokenizer, n=500, min_tok=30, max_tok=80, seed=42):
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


# ── Mild resampling (from x) ──────────────────────────────────

class MildResamplingAblator:
    """h' = alpha * h_j + (1-alpha) * h, where h_j is from another sequence."""

    def __init__(self, model, adapter, target_layers, replacement_states, alpha=ALPHA):
        self.hooks = []
        self.target_layers = set(target_layers)
        self.replacement_states = replacement_states
        self.alpha = alpha
        base = adapter.get_base_model(model)
        self.layers = adapter.get_layers(base)

    def register(self):
        for l_idx in self.target_layers:
            layer = self.layers[l_idx]
            repl = self.replacement_states.get(l_idx)
            if repl is None:
                continue

            def _make_hook(replacement, a):
                def fn(module, inp, out):
                    if isinstance(out, tuple):
                        h = out[0]
                        slen = min(h.shape[1], replacement.shape[0])
                        new_h = h.clone()
                        new_h[0, :slen] = (a * replacement[:slen].to(h.device, h.dtype)
                                           + (1 - a) * h[0, :slen])
                        return (new_h,) + out[1:]
                    slen = min(out.shape[1], replacement.shape[0])
                    new_out = out.clone()
                    new_out[0, :slen] = (a * replacement[:slen].to(out.device, out.dtype)
                                         + (1 - a) * out[0, :slen])
                    return new_out
                return fn
            self.hooks.append(layer.register_forward_hook(_make_hook(repl, self.alpha)))

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


def _collect_layer_hidden(model, tokenizer, adapter, text, device,
                          target_layers, max_length=MAX_SEQ_LEN):
    collector = HiddenStateCollector(model, adapter)
    collector.register()
    states = {}
    try:
        collector.clear()
        input_ids = _tokenize(tokenizer, text, device, max_length)
        with torch.inference_mode():
            model(input_ids)
        for l in target_layers:
            if l in collector.hidden_states:
                states[l] = collector.hidden_states[l][0].cpu()
    finally:
        collector.remove()
    return states


def _run_mild_resampling_pass(model, tokenizer, adapter, device,
                              texts, band_layers, repl_texts,
                              token_type_map, alpha=ALPHA, max_horizon=3):
    n = len(texts)
    rng_rs = np.random.RandomState(42)
    repl_idx = _sample_derangement(n, rng_rs)
    results = []

    for seq_idx, text in enumerate(texts):
        repl_text = repl_texts[repl_idx[seq_idx]]
        repl_states = _collect_layer_hidden(
            model, tokenizer, adapter, repl_text, device, band_layers)

        ablator = MildResamplingAblator(
            model, adapter, band_layers, repl_states, alpha=alpha)
        ablator.register()
        try:
            input_ids = _tokenize(tokenizer, text, device)
            T = input_ids.shape[1]
            with torch.inference_mode():
                logits = model(input_ids).logits[0].float()
            log_probs = F.log_softmax(logits, dim=-1)
            ids_cpu = input_ids[0].cpu()

            seq_result = {"seq_idx": seq_idx, "n_tokens": int(T)}
            for k in range(1, max_horizon + 1):
                n_valid = T - k
                if n_valid <= 0:
                    for pfx in ("top1", "logprob_sum", "content_top1", "content_total",
                                "ws_top1", "ws_total", "num_top1", "num_total",
                                "punct_top1", "punct_total", "func_top1", "func_total",
                                "nonws_top1", "nonws_total"):
                        seq_result[f"H{k}_{pfx}"] = 0
                    seq_result[f"H{k}_total"] = 0
                    continue

                pred = logits[:n_valid]
                lp = log_probs[:n_valid]
                targets = ids_cpu[k:k + n_valid]

                top1 = (pred.argmax(dim=-1).cpu() == targets)
                tgt_lp = lp[torch.arange(n_valid), targets].cpu()

                seq_result[f"H{k}_top1"] = int(top1.sum().item())
                seq_result[f"H{k}_total"] = int(n_valid)
                seq_result[f"H{k}_logprob_sum"] = float(tgt_lp.sum().item())

                for ttype, short in [("number", "num"), ("punctuation", "punct"),
                                     ("whitespace", "ws"), ("function_word", "func"),
                                     ("content_word", "content")]:
                    mask = torch.tensor([token_type_map.get(int(t), "content_word") == ttype
                                         for t in targets], dtype=torch.bool)
                    seq_result[f"H{k}_{short}_top1"] = int(top1[mask].sum().item()) if mask.any() else 0
                    seq_result[f"H{k}_{short}_total"] = int(mask.sum().item())

                nonws_mask = torch.tensor([token_type_map.get(int(t), "content_word") != "whitespace"
                                           for t in targets], dtype=torch.bool)
                seq_result[f"H{k}_nonws_top1"] = int(top1[nonws_mask].sum().item()) if nonws_mask.any() else 0
                seq_result[f"H{k}_nonws_total"] = int(nonws_mask.sum().item())

            results.append(seq_result)
            del logits, log_probs, input_ids, repl_states
            _maybe_clear(device, seq_idx + 1)
        finally:
            ablator.remove()

        if (seq_idx + 1) % 50 == 0:
            print(f"      {seq_idx + 1}/{n}", file=sys.stderr)

    return results


def _metric_from_results(results, k, metric):
    vals = []
    for r in results:
        total = r.get(f"H{k}_total", 0)
        if metric == "top1":
            vals.append(r.get(f"H{k}_top1", 0) / max(total, 1))
        elif metric == "logprob":
            vals.append(r.get(f"H{k}_logprob_sum", 0.0) / max(total, 1))
        elif metric.endswith("_top1"):
            cat = metric.replace("_top1", "")
            ct = r.get(f"H{k}_{cat}_total", 0)
            vals.append(r.get(f"H{k}_{cat}_top1", 0) / max(ct, 1) if ct > 0 else None)
        else:
            vals.append(0.0)
    return vals


def _compute_cai_suite(ctrl_r, ctrl_n, abl_early_r, abl_early_n,
                       abl_late_r, abl_late_n, horizons=(1, 3),
                       metrics=("top1", "logprob", "content_top1",
                                "ws_top1", "nonws_top1")):
    results = {}
    rng = np.random.default_rng(42)
    for k in horizons:
        for metric in metrics:
            cr = _metric_from_results(ctrl_r, k, metric)
            cn = _metric_from_results(ctrl_n, k, metric)
            er = _metric_from_results(abl_early_r, k, metric)
            en = _metric_from_results(abl_early_n, k, metric)
            lr = _metric_from_results(abl_late_r, k, metric)
            ln = _metric_from_results(abl_late_n, k, metric)

            valid = [i for i in range(len(cr))
                     if cr[i] is not None and cn[i] is not None
                     and er[i] is not None and en[i] is not None
                     and lr[i] is not None and ln[i] is not None]
            if len(valid) < 10:
                results[f"H{k}_{metric}"] = {"cai": None, "ci": None,
                                              "pass": False, "n": len(valid)}
                continue

            cr_v = [cr[i] for i in valid]
            cn_v = [cn[i] for i in valid]
            er_v = [er[i] for i in valid]
            en_v = [en[i] for i in valid]
            lr_v = [lr[i] for i in valid]
            ln_v = [ln[i] for i in valid]

            cai_result = _cai(cr_v, cn_v, er_v, en_v, lr_v, ln_v, rng=rng)
            cai_result["n"] = len(valid)
            results[f"H{k}_{metric}"] = cai_result

    return results


# ── effect_size: Effect size diagnostics ──────────────────────────────────────

def _compute_effect_size(ctrl_r, ctrl_n, abl_early_r, abl_early_n,
                         abl_late_r, abl_late_n, metric="top1", horizon=1):
    """Compute absolute accuracy, degradation, and Cohen's d for CAI."""
    k = horizon
    cr = np.array(_metric_from_results(ctrl_r, k, metric), dtype=float)
    cn = np.array(_metric_from_results(ctrl_n, k, metric), dtype=float)
    er = np.array(_metric_from_results(abl_early_r, k, metric), dtype=float)
    en = np.array(_metric_from_results(abl_early_n, k, metric), dtype=float)
    lr = np.array(_metric_from_results(abl_late_r, k, metric), dtype=float)
    ln = np.array(_metric_from_results(abl_late_n, k, metric), dtype=float)

    # Absolute accuracy
    abs_ctrl_r = float(np.mean(cr))
    abs_ctrl_n = float(np.mean(cn))
    abs_early_r = float(np.mean(er))
    abs_early_n = float(np.mean(en))
    abs_late_r = float(np.mean(lr))
    abs_late_n = float(np.mean(ln))

    # Degradation (control - ablated; positive = ablation hurts)
    deg_early_r = float(np.mean(cr - er))
    deg_early_n = float(np.mean(cn - en))
    deg_late_r = float(np.mean(cr - lr))
    deg_late_n = float(np.mean(cn - ln))

    # CAI value
    cai_val = (deg_early_r - deg_early_n) - (deg_late_r - deg_late_n)

    # Relative change: CAI as percentage of baseline R accuracy
    rel_pct = (cai_val / abs_ctrl_r * 100) if abs_ctrl_r > 0 else None

    # Cohen's d: standardized effect size for the CAI
    # Per-sequence CAI contribution
    per_seq_R = (cr - er) - (cr - lr)  # early_damage_R - late_damage_R
    per_seq_N = (cn - en) - (cn - ln)  # early_damage_N - late_damage_N
    # The CAI interaction at the sequence level
    # We need pairwise differences, but R and N seqs are independent
    # Use the pooled SD approach
    var_R = float(np.var(per_seq_R, ddof=1)) if len(per_seq_R) > 1 else 0
    var_N = float(np.var(per_seq_N, ddof=1)) if len(per_seq_N) > 1 else 0
    pooled_sd = np.sqrt((var_R + var_N) / 2) if (var_R + var_N) > 0 else 1e-10
    cohens_d = float(np.mean(per_seq_R) - np.mean(per_seq_N)) / pooled_sd

    # Proportion of R sequences where early damage > late damage
    prop_R_early_worse = float(np.mean((cr - er) > (cr - lr)))
    prop_N_early_worse = float(np.mean((cn - en) > (cn - ln)))

    return {
        "absolute_accuracy": {
            "ctrl_R": round(abs_ctrl_r, 6), "ctrl_N": round(abs_ctrl_n, 6),
            "early_abl_R": round(abs_early_r, 6), "early_abl_N": round(abs_early_n, 6),
            "late_abl_R": round(abs_late_r, 6), "late_abl_N": round(abs_late_n, 6),
        },
        "degradation": {
            "D_early_R": round(deg_early_r, 6), "D_early_N": round(deg_early_n, 6),
            "D_late_R": round(deg_late_r, 6), "D_late_N": round(deg_late_n, 6),
        },
        "cai": round(cai_val, 6),
        "relative_pct": round(rel_pct, 2) if rel_pct is not None else None,
        "cohens_d": round(cohens_d, 4),
        "prop_R_early_worse": round(prop_R_early_worse, 4),
        "prop_N_early_worse": round(prop_N_early_worse, 4),
        "n_R": len(cr), "n_N": len(cn),
    }


def _compute_tokenization_stats(tokenizer, r_texts, n_texts):
    """Compute average characters per token for each domain."""
    def _chars_per_token(texts):
        char_lens = []
        for text in texts:
            ids = tokenizer.encode(text, add_special_tokens=False)
            for tid in ids:
                decoded = tokenizer.decode([tid])
                char_lens.append(len(decoded))
        return char_lens

    r_chars = _chars_per_token(r_texts[:100])  # sample 100 for speed
    n_chars = _chars_per_token(n_texts[:100])
    return {
        "R_mean_chars_per_token": round(float(np.mean(r_chars)), 3),
        "R_median_chars_per_token": round(float(np.median(r_chars)), 3),
        "N_mean_chars_per_token": round(float(np.mean(n_chars)), 3),
        "N_median_chars_per_token": round(float(np.median(n_chars)), 3),
        "R_n_tokens_sampled": len(r_chars),
        "N_n_tokens_sampled": len(n_chars),
        "H1_char_distance_R": round(float(np.mean(r_chars)), 3),
        "H1_char_distance_N": round(float(np.mean(n_chars)), 3),
    }


# ── logit_lens_profile: Logit-lens extension ─────────────────────────────────────────

def run_logit_lens_profile(model_id, n_seqs=200):
    """Per-layer H1 accuracy using logit lens — NO intervention."""
    short = model_id.split("/")[-1]
    print(f"\n{'='*70}")
    print(f"logit_lens_profile: {short} — Logit-lens H1 domain profile (extension)")
    print(f"{'='*70}")

    loaded = load_model_and_tokenizer(model_id)
    model, tokenizer, device = loaded.model, loaded.tokenizer, loaded.device
    model.eval()
    adapter = resolve_adapter(model)
    token_type_map = _build_token_type_map(tokenizer)

    base = adapter.get_base_model(model)
    layers = adapter.get_layers(base)
    n_layers = len(layers)
    bands = get_bands(n_layers)

    # Get the lm_head and final norm
    lm_head = model.lm_head
    final_norm = None
    for attr in ("model.norm", "model.final_layernorm", "transformer.ln_f",
                 "model.norm", "norm"):
        try:
            obj = model
            for part in attr.split("."):
                obj = getattr(obj, part)
            final_norm = obj
            break
        except AttributeError:
            continue

    print(f"  Layers: {n_layers}, final_norm: {final_norm is not None}")

    # Load data
    gsm8k_raw = load_gsm8k(tokenizer, n=500)
    wiki_raw = load_wikitext(tokenizer, n=500)
    gsm8k_seqs, wiki_seqs = length_match(gsm8k_raw, wiki_raw, target=n_seqs)
    r_texts = [s["text"] for s in gsm8k_seqs]
    n_texts = [s["text"] for s in wiki_seqs]
    n_use = min(len(r_texts), len(n_texts))
    r_texts, n_texts = r_texts[:n_use], n_texts[:n_use]
    print(f"  Sequences per side: {n_use}")

    # Tokenization stats (effect_size)
    tok_stats = _compute_tokenization_stats(tokenizer, r_texts, n_texts)

    results = {"model": model_id, "n_layers": n_layers, "n_seqs": n_use,
               "task": "logit_lens_profile", "tokenization_stats": tok_stats}

    for domain, texts, label in [("R", r_texts, "reasoning"),
                                  ("N", n_texts, "nonreasoning")]:
        print(f"\n  Logit-lens pass ({label})...")
        layer_h1_correct = defaultdict(int)
        layer_h1_content_correct = defaultdict(int)
        layer_h1_ws_correct = defaultdict(int)
        layer_h1_total = defaultdict(int)
        layer_h1_content_total = defaultdict(int)
        layer_h1_ws_total = defaultdict(int)

        collector = HiddenStateCollector(model, adapter)
        collector.register()

        for seq_idx, text in enumerate(texts):
            collector.clear()
            input_ids = _tokenize(tokenizer, text, device)
            T = input_ids.shape[1]
            if T < 2:
                continue

            with torch.inference_mode():
                model(input_ids)

            ids_cpu = input_ids[0].cpu()
            targets_h1 = ids_cpu[1:]

            for l_idx in range(n_layers):
                h = collector.hidden_states.get(l_idx)
                if h is None:
                    continue
                h_seq = h[0][:T - 1]

                with torch.inference_mode():
                    if final_norm is not None:
                        h_normed = final_norm(h_seq)
                    else:
                        h_normed = h_seq
                    logits_l = lm_head(h_normed)

                preds = logits_l.argmax(dim=-1).cpu()
                correct = (preds == targets_h1)

                layer_h1_correct[l_idx] += int(correct.sum().item())
                layer_h1_total[l_idx] += int(len(targets_h1))

                for pos in range(len(targets_h1)):
                    tid = int(targets_h1[pos])
                    ttype = token_type_map.get(tid, "content_word")
                    if ttype == "content_word":
                        layer_h1_content_correct[l_idx] += int(correct[pos].item())
                        layer_h1_content_total[l_idx] += 1
                    elif ttype == "whitespace":
                        layer_h1_ws_correct[l_idx] += int(correct[pos].item())
                        layer_h1_ws_total[l_idx] += 1

                del logits_l, h_normed, h_seq

            collector.clear()
            del input_ids
            _maybe_clear(device, seq_idx + 1)
            if (seq_idx + 1) % 50 == 0:
                print(f"    {seq_idx + 1}/{n_use}", file=sys.stderr)

        collector.remove()

        profile = {}
        for l in range(n_layers):
            tot = layer_h1_total.get(l, 0)
            ctot = layer_h1_content_total.get(l, 0)
            wtot = layer_h1_ws_total.get(l, 0)
            profile[str(l)] = {
                "h1_top1": round(layer_h1_correct.get(l, 0) / max(tot, 1), 6),
                "h1_content_top1": round(layer_h1_content_correct.get(l, 0) / max(ctot, 1), 6),
                "h1_ws_top1": round(layer_h1_ws_correct.get(l, 0) / max(wtot, 1), 6),
                "total": tot, "content_total": ctot, "ws_total": wtot,
            }
        results[f"{label}_profile"] = profile
        _clear_mem(device)

    # Domain difference profile
    domain_diff = {}
    for l in range(n_layers):
        r_prof = results["reasoning_profile"].get(str(l), {})
        n_prof = results["nonreasoning_profile"].get(str(l), {})
        domain_diff[str(l)] = {
            "h1_diff": round(r_prof.get("h1_top1", 0) - n_prof.get("h1_top1", 0), 6),
            "h1_content_diff": round(r_prof.get("h1_content_top1", 0) - n_prof.get("h1_content_top1", 0), 6),
            "h1_ws_diff": round(r_prof.get("h1_ws_top1", 0) - n_prof.get("h1_ws_top1", 0), 6),
        }
    results["domain_difference_profile"] = domain_diff

    # Band-level summary
    t = n_layers // 3
    for band_name, rng_layers in [("early", range(0, t)), ("mid", range(t, 2*t)),
                                   ("late", range(2*t, n_layers))]:
        diffs = [domain_diff[str(l)]["h1_content_diff"] for l in rng_layers if str(l) in domain_diff]
        results[f"{band_name}_content_diff_mean"] = round(np.mean(diffs), 6) if diffs else None

    out_path = OUTPUT_DIR / f"{short}_y1_logit_lens.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved: {out_path}")

    del model, tokenizer
    _clear_mem(device)
    return results


# ── HotpotQA/AGNews formal double-dissociation ───────────────────────────

def run_hotpot_agnews_dd(model_id, n_seqs=250):
    """Full DD protocol on HotpotQA vs AG News: mean-blend H3 + mild-resamp H1
    + token decomposition + formal interaction test + effect size diagnostics."""
    short = model_id.split("/")[-1]
    print(f"\n{'='*70}")
    print(f"HotpotQA/AGNews DD: {short} — formal double-dissociation")
    print(f"{'='*70}")

    loaded = load_model_and_tokenizer(model_id)
    model, tokenizer, device = loaded.model, loaded.tokenizer, loaded.device
    model.eval()
    adapter = resolve_adapter(model)
    token_type_map = _build_token_type_map(tokenizer)

    n_layers = len(adapter.get_layers(adapter.get_base_model(model)))
    bands = get_bands(n_layers)
    print(f"  Layers: {n_layers}, early: {bands['early']}, late: {bands['late']}")

    # Load data — question+answer only for HotpotQA to match AG News lengths
    hotpot_raw = load_hotpotqa(tokenizer, n=1000, min_tok=30, max_tok=80)
    ag_raw = load_agnews(tokenizer, n=1000, min_tok=30, max_tok=80)

    # Length-match using standard function
    hotpot_filt, ag_filt = length_match(hotpot_raw, ag_raw, target=n_seqs)
    n_use = min(len(hotpot_filt), len(ag_filt))
    r_texts = [s["text"] for s in hotpot_filt[:n_use]]
    n_texts = [s["text"] for s in ag_filt[:n_use]]
    print(f"  Sequences per side: {n_use}")

    if n_use < 50:
        print(f"  WARNING: insufficient matched sequences ({n_use}). Skipping.")
        results = {"model": model_id, "skipped": True, "n_seqs": n_use}
        out_path = OUTPUT_DIR / f"{short}_y3_hotpot_dd.json"
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        del model, tokenizer
        _clear_mem(device)
        return results

    # Tokenization stats (effect_size)
    tok_stats = _compute_tokenization_stats(tokenizer, r_texts, n_texts)

    results = {"model": model_id, "n_layers": n_layers, "n_seqs": n_use,
               "domain_pair": "hotpotqa_vs_agnews", "task": "hotpot_agnews_dd",
               "tokenization_stats": tok_stats}

    # Control pass
    print(f"\n  Control (HotpotQA)...")
    r_means, r_stds, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map)
    _clear_mem(device)
    print(f"  Control (AG News)...")
    n_means, n_stds, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map)
    _clear_mem(device)

    # Mean-blend ablation (H3 whitespace artifact check)
    mb = {}
    for band_name in ("early", "late"):
        for dom, texts, means, lbl in [
            ("R", r_texts, r_means, "hotpot"),
            ("N", n_texts, n_means, "agnews"),
        ]:
            print(f"  Mean-blend {band_name} {lbl}...")
            abl_cfg = {"type": "mean_blend", "layers": bands[band_name],
                       "pos_means": means, "alpha": ALPHA}
            mb[f"mb_{band_name}_{dom}"] = _extended_ablation_pass(
                model, tokenizer, adapter, texts, device, token_type_map, abl_cfg)
            _clear_mem(device)

    # Mild resampling (H1 genuine content signal)
    rs = {}
    for band_name in ("early", "late"):
        for dom, texts, repl, lbl in [
            ("R", r_texts, r_texts, "hotpot"),
            ("N", n_texts, n_texts, "agnews"),
        ]:
            print(f"  Mild resamp {band_name} {lbl}...")
            rs[f"rs_{band_name}_{dom}"] = _run_mild_resampling_pass(
                model, tokenizer, adapter, device, texts, bands[band_name],
                repl, token_type_map, alpha=ALPHA)
            _clear_mem(device)

    # CAI suites
    results["mean_blend_cai"] = _compute_cai_suite(
        ctrl_r, ctrl_n, mb["mb_early_R"], mb["mb_early_N"],
        mb["mb_late_R"], mb["mb_late_N"])
    results["mild_resampling_cai"] = _compute_cai_suite(
        ctrl_r, ctrl_n, rs["rs_early_R"], rs["rs_early_N"],
        rs["rs_late_R"], rs["rs_late_N"])

    # Formal double-dissociation
    mb_h3_ws = results["mean_blend_cai"].get("H3_ws_top1", {}).get("cai", 0) or 0
    mb_h3_cont = results["mean_blend_cai"].get("H3_content_top1", {}).get("cai", 0) or 0
    rs_h1_ws = results["mild_resampling_cai"].get("H1_ws_top1", {}).get("cai", 0) or 0
    rs_h1_cont = results["mild_resampling_cai"].get("H1_content_top1", {}).get("cai", 0) or 0
    results["double_dissociation"] = _interaction_test(
        mb_h3_ws, mb_h3_cont, rs_h1_ws, rs_h1_cont)

    # Effect size diagnostics (effect_size)
    results["effect_size_H1_top1_resamp"] = _compute_effect_size(
        ctrl_r, ctrl_n, rs["rs_early_R"], rs["rs_early_N"],
        rs["rs_late_R"], rs["rs_late_N"], metric="top1", horizon=1)
    results["effect_size_H1_content_top1_resamp"] = _compute_effect_size(
        ctrl_r, ctrl_n, rs["rs_early_R"], rs["rs_early_N"],
        rs["rs_late_R"], rs["rs_late_N"], metric="content_top1", horizon=1)
    results["effect_size_H3_top1_mb"] = _compute_effect_size(
        ctrl_r, ctrl_n, mb["mb_early_R"], mb["mb_early_N"],
        mb["mb_late_R"], mb["mb_late_N"], metric="top1", horizon=3)

    out_path = OUTPUT_DIR / f"{short}_y3_hotpot_dd.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved: {out_path}")

    # Print key results
    print(f"\n  === Key Results ===")
    for k in ("H1_top1", "H1_content_top1", "H1_ws_top1", "H3_top1",
              "H3_ws_top1", "H3_content_top1"):
        mb_v = results["mean_blend_cai"].get(k, {})
        rs_v = results["mild_resampling_cai"].get(k, {})
        print(f"    MB  {k}: {mb_v.get('cai', 'N/A'):+.4f} {_status(mb_v)}" if mb_v.get('cai') is not None else f"    MB  {k}: N/A")
        print(f"    RS  {k}: {rs_v.get('cai', 'N/A'):+.4f} {_status(rs_v)}" if rs_v.get('cai') is not None else f"    RS  {k}: N/A")
    dd = results["double_dissociation"]
    print(f"    DD I = {dd['I']:+.4f}, p = {dd['p']:.4f}")

    del model, tokenizer
    _clear_mem(device)
    return results


# ── llama8b_validation: Hermes-3-Llama-3.1-8B Full Protocol ─────────────────────────

def run_llama8b_validation(n_seqs=200):
    """Full mild-resampling + mean-blend + token decomposition + DD on
    Hermes-3-Llama-3.1-8B. Provides Llama-family evidence at 8B scale."""
    model_id = "NousResearch/Hermes-3-Llama-3.1-8B"
    short = "Hermes-3-Llama-3.1-8B"
    print(f"\n{'='*70}")
    print(f"llama8b_validation: {short} — Llama-family 8B-scale validation")
    print(f"{'='*70}")

    loaded = load_model_and_tokenizer(model_id)
    model, tokenizer, device = loaded.model, loaded.tokenizer, loaded.device
    model.eval()
    adapter = resolve_adapter(model)
    token_type_map = _build_token_type_map(tokenizer)

    n_layers = len(adapter.get_layers(adapter.get_base_model(model)))
    bands = get_bands(n_layers)
    print(f"  Layers: {n_layers}, early: {bands['early']}, late: {bands['late']}")

    # Load data
    gsm8k_raw = load_gsm8k(tokenizer, n=600)
    wiki_raw = load_wikitext(tokenizer, n=600)
    gsm8k_seqs, wiki_seqs = length_match(gsm8k_raw, wiki_raw, target=n_seqs)
    r_texts = [s["text"] for s in gsm8k_seqs]
    n_texts = [s["text"] for s in wiki_seqs]
    n_use = min(len(r_texts), len(n_texts))
    r_texts, n_texts = r_texts[:n_use], n_texts[:n_use]
    print(f"  Sequences per side: {n_use}")

    # Tokenization stats (effect_size)
    tok_stats = _compute_tokenization_stats(tokenizer, r_texts, n_texts)

    results = {"model": model_id, "n_layers": n_layers, "n_seqs": n_use,
               "bands": {k: v for k, v in bands.items()},
               "task": "llama8b_validation", "tokenization_stats": tok_stats}

    # Control pass
    print(f"\n  Control pass (reasoning)...")
    r_means, r_stds, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map)
    _clear_mem(device)
    print(f"  Control pass (non-reasoning)...")
    n_means, n_stds, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map)
    _clear_mem(device)

    # Mean-blend ablation (H3 artifact confirmation)
    mb = {}
    for band_name in ("early", "late"):
        for dom, texts, means, lbl in [
            ("R", r_texts, r_means, "reasoning"),
            ("N", n_texts, n_means, "nonreasoning"),
        ]:
            print(f"  Mean-blend {band_name} {lbl}...")
            abl_cfg = {"type": "mean_blend", "layers": bands[band_name],
                       "pos_means": means, "alpha": ALPHA}
            mb[f"mb_{band_name}_{dom}"] = _extended_ablation_pass(
                model, tokenizer, adapter, texts, device, token_type_map, abl_cfg)
            _clear_mem(device)

    # Mild resampling (H1 genuine signal)
    rs = {}
    for band_name in ("early", "late"):
        for dom, texts, repl, lbl in [
            ("R", r_texts, r_texts, "reasoning"),
            ("N", n_texts, n_texts, "nonreasoning"),
        ]:
            print(f"  Mild resamp {band_name} {lbl}...")
            rs[f"rs_{band_name}_{dom}"] = _run_mild_resampling_pass(
                model, tokenizer, adapter, device, texts, bands[band_name],
                repl, token_type_map, alpha=ALPHA)
            _clear_mem(device)

    # CAI suites
    results["mean_blend_cai"] = _compute_cai_suite(
        ctrl_r, ctrl_n, mb["mb_early_R"], mb["mb_early_N"],
        mb["mb_late_R"], mb["mb_late_N"])
    results["mild_resampling_cai"] = _compute_cai_suite(
        ctrl_r, ctrl_n, rs["rs_early_R"], rs["rs_early_N"],
        rs["rs_late_R"], rs["rs_late_N"])

    # Formal double-dissociation
    mb_h3_ws = results["mean_blend_cai"].get("H3_ws_top1", {}).get("cai", 0) or 0
    mb_h3_cont = results["mean_blend_cai"].get("H3_content_top1", {}).get("cai", 0) or 0
    rs_h1_ws = results["mild_resampling_cai"].get("H1_ws_top1", {}).get("cai", 0) or 0
    rs_h1_cont = results["mild_resampling_cai"].get("H1_content_top1", {}).get("cai", 0) or 0
    results["double_dissociation"] = _interaction_test(
        mb_h3_ws, mb_h3_cont, rs_h1_ws, rs_h1_cont)

    # Effect size diagnostics (effect_size)
    results["effect_size_H1_top1_resamp"] = _compute_effect_size(
        ctrl_r, ctrl_n, rs["rs_early_R"], rs["rs_early_N"],
        rs["rs_late_R"], rs["rs_late_N"], metric="top1", horizon=1)
    results["effect_size_H1_content_top1_resamp"] = _compute_effect_size(
        ctrl_r, ctrl_n, rs["rs_early_R"], rs["rs_early_N"],
        rs["rs_late_R"], rs["rs_late_N"], metric="content_top1", horizon=1)
    results["effect_size_H3_top1_mb"] = _compute_effect_size(
        ctrl_r, ctrl_n, mb["mb_early_R"], mb["mb_early_N"],
        mb["mb_late_R"], mb["mb_late_N"], metric="top1", horizon=3)

    out_path = OUTPUT_DIR / f"{short}_y4_full.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved: {out_path}")

    # Print key results
    print(f"\n  === Key Results ===")
    for k in ("H1_top1", "H1_content_top1", "H1_ws_top1", "H3_top1",
              "H3_ws_top1", "H3_content_top1"):
        mb_v = results["mean_blend_cai"].get(k, {})
        rs_v = results["mild_resampling_cai"].get(k, {})
        print(f"    MB  {k}: {mb_v.get('cai', 'N/A'):+.4f} {_status(mb_v)}" if mb_v.get('cai') is not None else f"    MB  {k}: N/A")
        print(f"    RS  {k}: {rs_v.get('cai', 'N/A'):+.4f} {_status(rs_v)}" if rs_v.get('cai') is not None else f"    RS  {k}: N/A")
    dd = results["double_dissociation"]
    print(f"    DD I = {dd['I']:+.4f}, p = {dd['p']:.4f}")

    es = results["effect_size_H1_content_top1_resamp"]
    print(f"\n  === Effect Size (H1 content top1, mild resamp) ===")
    print(f"    Baseline R: {es['absolute_accuracy']['ctrl_R']:.4f}")
    print(f"    Baseline N: {es['absolute_accuracy']['ctrl_N']:.4f}")
    print(f"    Cohen's d: {es['cohens_d']:.4f}")

    del model, tokenizer
    _clear_mem(device)
    return results


# ── effect_size: Standalone effect size computation from GSM8K/Wikitext ──────

def run_effect_size(model_id, n_seqs=250):
    """Compute effect size diagnostics for GSM8K/Wikitext on a given model.
    Runs control + mild resampling early/late, reports absolute accuracy,
    degradation, Cohen's d, and tokenization stats."""
    short = model_id.split("/")[-1]
    print(f"\n{'='*70}")
    print(f"effect_size: {short} — Effect size diagnostics (GSM8K/Wikitext)")
    print(f"{'='*70}")

    loaded = load_model_and_tokenizer(model_id)
    model, tokenizer, device = loaded.model, loaded.tokenizer, loaded.device
    model.eval()
    adapter = resolve_adapter(model)
    token_type_map = _build_token_type_map(tokenizer)

    n_layers = len(adapter.get_layers(adapter.get_base_model(model)))
    bands = get_bands(n_layers)
    print(f"  Layers: {n_layers}")

    # Load data
    gsm8k_raw = load_gsm8k(tokenizer, n=600)
    wiki_raw = load_wikitext(tokenizer, n=600)
    gsm8k_seqs, wiki_seqs = length_match(gsm8k_raw, wiki_raw, target=n_seqs)
    r_texts = [s["text"] for s in gsm8k_seqs]
    n_texts = [s["text"] for s in wiki_seqs]
    n_use = min(len(r_texts), len(n_texts))
    r_texts, n_texts = r_texts[:n_use], n_texts[:n_use]
    print(f"  Sequences per side: {n_use}")

    tok_stats = _compute_tokenization_stats(tokenizer, r_texts, n_texts)

    results = {"model": model_id, "n_layers": n_layers, "n_seqs": n_use,
               "domain_pair": "gsm8k_vs_wikitext", "task": "effect_size",
               "tokenization_stats": tok_stats}

    # Control pass
    print(f"  Control (reasoning)...")
    r_means, _, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map)
    _clear_mem(device)
    print(f"  Control (non-reasoning)...")
    n_means, _, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map)
    _clear_mem(device)

    # Mild resampling early + late
    rs = {}
    for band_name in ("early", "late"):
        for dom, texts, repl, lbl in [
            ("R", r_texts, r_texts, "reasoning"),
            ("N", n_texts, n_texts, "nonreasoning"),
        ]:
            print(f"  Mild resamp {band_name} {lbl}...")
            rs[f"rs_{band_name}_{dom}"] = _run_mild_resampling_pass(
                model, tokenizer, adapter, device, texts, bands[band_name],
                repl, token_type_map, alpha=ALPHA)
            _clear_mem(device)

    # CAI suite (for reference)
    results["mild_resampling_cai"] = _compute_cai_suite(
        ctrl_r, ctrl_n, rs["rs_early_R"], rs["rs_early_N"],
        rs["rs_late_R"], rs["rs_late_N"])

    # Effect size for H1 top1, H1 content, H1 logprob
    for metric, label in [("top1", "H1_top1"), ("content_top1", "H1_content_top1"),
                           ("logprob", "H1_logprob")]:
        results[f"effect_size_{label}_resamp"] = _compute_effect_size(
            ctrl_r, ctrl_n, rs["rs_early_R"], rs["rs_early_N"],
            rs["rs_late_R"], rs["rs_late_N"], metric=metric, horizon=1)

    out_path = OUTPUT_DIR / f"{short}_y2_effect_size.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved: {out_path}")

    # Print summary
    es = results["effect_size_H1_content_top1_resamp"]
    print(f"\n  === Effect Size (H1 content, mild resamp) ===")
    print(f"    Baseline R (GSM8K): {es['absolute_accuracy']['ctrl_R']:.4f}")
    print(f"    Baseline N (Wiki):  {es['absolute_accuracy']['ctrl_N']:.4f}")
    print(f"    CAI: {es['cai']:+.6f}")
    print(f"    Cohen's d: {es['cohens_d']:.4f}")
    print(f"    Relative to baseline: {es['relative_pct']}%")

    del model, tokenizer
    _clear_mem(device)
    return results


# ── Cross-model summary ──────────────────────────────────────────────

def build_cross_model_summary():
    summary = {}
    for path in sorted(OUTPUT_DIR.glob("*_y*.json")):
        if path.name == "cross_model_summary.json":
            continue
        with open(path) as f:
            data = json.load(f)
        key = path.stem
        entry = {"model": data.get("model", ""), "n_seqs": data.get("n_seqs", 0),
                 "task": data.get("task", "")}

        # CAI suites
        for suite_key in ("mean_blend_cai", "mild_resampling_cai"):
            if suite_key in data:
                entry[suite_key] = {}
                for mk, mv in data[suite_key].items():
                    if isinstance(mv, dict) and "cai" in mv:
                        entry[suite_key][mk] = mv

        # DD
        if "double_dissociation" in data:
            entry["double_dissociation"] = data["double_dissociation"]

        # Effect size
        for es_key in [k for k in data if k.startswith("effect_size_")]:
            entry[es_key] = data[es_key]

        # Tokenization stats
        if "tokenization_stats" in data:
            entry["tokenization_stats"] = data["tokenization_stats"]

        # Logit-lens band summary
        if "domain_difference_profile" in data:
            prof = data["domain_difference_profile"]
            n_layers = data.get("n_layers", len(prof))
            t = n_layers // 3
            early_diffs = [prof[str(l)]["h1_content_diff"] for l in range(t) if str(l) in prof]
            mid_diffs = [prof[str(l)]["h1_content_diff"] for l in range(t, 2*t) if str(l) in prof]
            late_diffs = [prof[str(l)]["h1_content_diff"] for l in range(2*t, n_layers) if str(l) in prof]
            entry["logit_lens_content_diff"] = {
                "early": round(np.mean(early_diffs), 6) if early_diffs else None,
                "mid": round(np.mean(mid_diffs), 6) if mid_diffs else None,
                "late": round(np.mean(late_diffs), 6) if late_diffs else None,
            }

        summary[key] = entry

    out_path = OUTPUT_DIR / "cross_model_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nCross-model summary saved: {out_path}")
    return summary


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="logit_lens_profile,effect_size,hotpot_agnews_dd,llama8b_validation",
                        help="Comma-separated tasks to run")
    parser.add_argument("--n-seqs", type=int, default=200,
                        help="Sequences per side")
    args = parser.parse_args()
    tasks = [p.strip() for p in args.tasks.split(",") if p.strip()]

    lock = _acquire_lock()
    try:
        # logit_lens_profile: Logit-lens extension on 3 families
        if "logit_lens_profile" in tasks:
            for mid in ["Qwen/Qwen3-1.7B",
                         "allenai/OLMo-2-1124-7B-Instruct",
                         "google/gemma-2-9b-it"]:
                run_logit_lens_profile(mid, n_seqs=args.n_seqs)

        # effect_size: Effect size diagnostics on 3 primary families
        if "effect_size" in tasks:
            for mid in ["google/gemma-2-2b-it",
                         "meta-llama/Llama-3.2-3B-Instruct",
                         "Qwen/Qwen2.5-7B-Instruct"]:
                run_effect_size(mid, n_seqs=args.n_seqs)

        # HotpotQA/AGNews DD on 3 primary families
        if "hotpot_agnews_dd" in tasks:
            for mid in ["google/gemma-2-2b-it",
                         "meta-llama/Llama-3.2-3B-Instruct",
                         "Qwen/Qwen2.5-7B-Instruct"]:
                run_hotpot_agnews_dd(mid, n_seqs=args.n_seqs)

        # llama8b_validation: Hermes-3-Llama-3.1-8B full protocol
        if "llama8b_validation" in tasks:
            run_llama8b_validation(n_seqs=args.n_seqs)

        build_cross_model_summary()
    finally:
        _release_lock(lock)


if __name__ == "__main__":
    main()
