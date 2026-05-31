"""Run supporting H=1 mild-resample target-type checks.

These rows support the scoped content-token effect and are separate from the H=3 mean-blend aggregate audit.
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

OUTPUT_DIR = ROOT / "results" / "raw" / "h1_support_rows"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

PRIMARY_MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "google/gemma-2-2b-it",
]

EXTENSION_MODELS = [
    "allenai/OLMo-2-1124-7B-Instruct",
    "Qwen/Qwen3-1.7B",
]

N_BOOT_FAST = 1000
MAX_SEQ_LEN = 256
MEMORY_CLEAR_EVERY = 25
LOCK_PATH = OUTPUT_DIR / ".run.lock"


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
        raise RuntimeError("Another run_v run is active.")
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


def _boot_ci(values, n_boot=N_BOOT_FAST):
    boot = np.array([np.mean(RNG.choice(values, len(values))) for _ in range(n_boot)])
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def _cai_from_arrays(cr, cn, er, en, lr, ln):
    """Compute CAI and bootstrap CI from per-sequence metric arrays."""
    cai = float((np.mean(cr - er) - np.mean(cn - en))
                - (np.mean(cr - lr) - np.mean(cn - ln)))
    boot = []
    for _ in range(N_BOOT_FAST):
        ir = RNG.integers(0, len(cr), len(cr))
        inn = RNG.integers(0, len(cn), len(cn))
        b = (np.mean(cr[ir] - er[ir]) - np.mean(cn[inn] - en[inn])) \
            - (np.mean(cr[ir] - lr[ir]) - np.mean(cn[inn] - ln[inn]))
        boot.append(b)
    boot = np.array(boot)
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return {"cai": cai, "ci": [lo, hi], "excl_zero": bool(lo > 0 or hi < 0)}


def _status(d):
    if d["ci"][0] > 0:
        return "PASS"
    if d["ci"][1] < 0:
        return "NEG"
    return "NS"


# ── h1_target_type_resample: H1 Token-Type Decomposition under Mild Resampling ──────────────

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


def _run_mild_resampling_with_types(model, tokenizer, adapter, device,
                                     texts, band_layers, repl_texts,
                                     token_type_map, alpha=ALPHA):
    """Mild resampling with per-token-type metric collection.

    Like target_type_decomposition's _run_mild_resampling but collects token-type-stratified
    top1 and logprob for each horizon, enabling h1_target_type_resample decomposition.
    """
    n = len(texts)
    rng_rs = np.random.RandomState(42)
    repl_idx = _sample_derangement(n, rng_rs)
    results = []

    base = adapter.get_base_model(model)
    layers = adapter.get_layers(base)

    for seq_idx, text in enumerate(texts):
        repl_text = repl_texts[repl_idx[seq_idx]]
        repl_states = _collect_layer_hidden(
            model, tokenizer, adapter, repl_text, device, band_layers)

        # Set up hooks for mild resampling
        hooks = []
        for l_idx in band_layers:
            repl = repl_states.get(l_idx)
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

            hooks.append(layers[l_idx].register_forward_hook(_make_hook(repl, alpha)))

        try:
            input_ids = _tokenize(tokenizer, text, device)
            T = input_ids.shape[1]
            with torch.inference_mode():
                logits = model(input_ids).logits[0].float()
            log_probs = F.log_softmax(logits, dim=-1)
            ids_cpu = input_ids[0].cpu()

            seq_result = {"seq_idx": seq_idx, "n_tokens": int(T)}
            for k in range(1, MAX_HORIZON + 1):
                n_valid = T - k
                if n_valid <= 0:
                    for pfx in ("top1", "top5", "logprob_sum", "rank_sum",
                                "num_top1", "num_total", "punct_top1", "punct_total",
                                "ws_top1", "ws_total", "func_top1", "func_total",
                                "content_top1", "content_total",
                                "num_logprob_sum", "punct_logprob_sum",
                                "ws_logprob_sum", "func_logprob_sum",
                                "content_logprob_sum",
                                "nonws_top1", "nonws_total", "nonws_logprob_sum"):
                        seq_result[f"H{k}_{pfx}"] = 0
                    seq_result[f"H{k}_total"] = 0
                    continue

                pred = logits[:n_valid]
                lp = log_probs[:n_valid]
                targets = ids_cpu[k:k + n_valid]
                top1 = (pred.argmax(dim=-1).cpu() == targets)
                top5_idx = pred.topk(5, dim=-1).indices.cpu()
                top5 = (top5_idx == targets.unsqueeze(1)).any(dim=1)
                tgt_lp = lp[torch.arange(n_valid), targets].cpu()
                tgt_logit = pred[torch.arange(n_valid), targets]
                ranks = (pred > tgt_logit.unsqueeze(1)).sum(dim=1).cpu()

                seq_result[f"H{k}_top1"] = int(top1.sum().item())
                seq_result[f"H{k}_top5"] = int(top5.sum().item())
                seq_result[f"H{k}_total"] = int(n_valid)
                seq_result[f"H{k}_logprob_sum"] = float(tgt_lp.sum().item())
                seq_result[f"H{k}_rank_sum"] = float(ranks.float().sum().item())

                # Token-type stratification
                nonws_mask = torch.ones(n_valid, dtype=torch.bool)
                for ttype, short in [("number", "num"), ("punctuation", "punct"),
                                     ("whitespace", "ws"), ("function_word", "func"),
                                     ("content_word", "content")]:
                    mask = torch.tensor([token_type_map.get(int(t), "content_word") == ttype
                                         for t in targets], dtype=torch.bool)
                    seq_result[f"H{k}_{short}_top1"] = int(top1[mask].sum().item()) if mask.any() else 0
                    seq_result[f"H{k}_{short}_total"] = int(mask.sum().item())
                    seq_result[f"H{k}_{short}_logprob_sum"] = float(tgt_lp[mask].sum().item()) if mask.any() else 0.0
                    if ttype == "whitespace":
                        nonws_mask &= ~mask

                # Non-whitespace aggregate
                seq_result[f"H{k}_nonws_top1"] = int(top1[nonws_mask].sum().item())
                seq_result[f"H{k}_nonws_total"] = int(nonws_mask.sum().item())
                seq_result[f"H{k}_nonws_logprob_sum"] = float(tgt_lp[nonws_mask].sum().item())

            results.append(seq_result)
            del logits, log_probs, input_ids, repl_states
            _maybe_clear(device, seq_idx + 1)
            if (seq_idx + 1) % 100 == 0:
                print(f"      mild-resample-typed: {seq_idx+1}/{len(texts)}", file=sys.stderr)
        finally:
            for h in hooks:
                h.remove()

    return results


def _seq_ttype_metric(seq, k, ttype_short, metric="top1"):
    """Per-sequence token-type-stratified metric for horizon k."""
    if ttype_short == "nonws":
        # Compute non-whitespace aggregate from individual types
        total_all = seq.get(f"H{k}_total", 0)
        ws_total = seq.get(f"H{k}_ws_total", 0)
        nonws_total = total_all - ws_total
        if nonws_total <= 0:
            return None
        if metric == "top1":
            all_top1 = seq.get(f"H{k}_top1", 0)
            ws_top1 = seq.get(f"H{k}_ws_top1", 0)
            return (all_top1 - ws_top1) / nonws_total
        elif metric == "logprob":
            all_lp = seq.get(f"H{k}_logprob_sum", 0.0)
            ws_lp = seq.get(f"H{k}_ws_logprob_sum", 0.0)
            # If no ws_logprob_sum, try computing from individual types
            if f"H{k}_ws_logprob_sum" not in seq:
                # Fall back: sum non-ws types
                lp = 0.0
                cnt = 0
                for t in ("content", "num", "punct", "func"):
                    lp += seq.get(f"H{k}_{t}_logprob_sum", 0.0)
                    cnt += seq.get(f"H{k}_{t}_total", 0)
                if cnt <= 0:
                    return None
                return lp / cnt
            return (all_lp - ws_lp) / nonws_total
        return None

    total = seq.get(f"H{k}_{ttype_short}_total", 0)
    if total == 0:
        return None
    if metric == "top1":
        return seq.get(f"H{k}_{ttype_short}_top1", 0) / total
    elif metric == "logprob":
        return seq.get(f"H{k}_{ttype_short}_logprob_sum", 0.0) / total
    return None


def _ttype_cai(ctrl_r, ctrl_n, early_r, early_n, late_r, late_n,
               k, ttype_short, metric="top1"):
    """Compute stratified CAI for a specific token type."""
    cr, cn, er, en, lr, ln = [], [], [], [], [], []
    n = min(len(ctrl_r), len(early_r), len(late_r))
    for i in range(n):
        v_cr = _seq_ttype_metric(ctrl_r[i], k, ttype_short, metric)
        v_er = _seq_ttype_metric(early_r[i], k, ttype_short, metric)
        v_lr = _seq_ttype_metric(late_r[i], k, ttype_short, metric)
        if v_cr is not None and v_er is not None and v_lr is not None:
            cr.append(v_cr)
            er.append(v_er)
            lr.append(v_lr)
    n2 = min(len(ctrl_n), len(early_n), len(late_n))
    for i in range(n2):
        v_cn = _seq_ttype_metric(ctrl_n[i], k, ttype_short, metric)
        v_en = _seq_ttype_metric(early_n[i], k, ttype_short, metric)
        v_ln = _seq_ttype_metric(late_n[i], k, ttype_short, metric)
        if v_cn is not None and v_en is not None and v_ln is not None:
            cn.append(v_cn)
            en.append(v_en)
            ln.append(v_ln)

    if len(cr) < 10 or len(cn) < 10:
        return {"cai": 0.0, "ci": [0.0, 0.0], "excl_zero": False,
                "n_r": len(cr), "n_n": len(cn), "insufficient": True}

    cr, cn = np.array(cr), np.array(cn)
    er, en = np.array(er), np.array(en)
    lr, ln = np.array(lr), np.array(ln)

    d = _cai_from_arrays(cr, cn, er, en, lr, ln)
    d["n_r"] = len(cr)
    d["n_n"] = len(cn)
    d["insufficient"] = False
    return d


def run_h1_target_type_resample(model, tokenizer, adapter, device,
                                    token_type_map, gsm8k_texts, wiki_texts,
                                    n_layers, bands):
    """h1_target_type_resample: Token-type decomposed H1 CAI under mild resampling — the diagnostic test."""
    print(f"\n  == h1_target_type_resample: H1 Token-Type Decomposition under Mild Resampling ==")

    n_sub = min(250, len(gsm8k_texts))
    r_texts = gsm8k_texts[:n_sub]
    n_texts = wiki_texts[:n_sub]

    # Control pass (with token-type tracking — using existing infrastructure)
    print(f"    Control pass (n={n_sub})...")
    _, _, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map)
    _, _, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map)

    # Mild resampling with token-type tracking
    print(f"    Mild resampling (early band, R)...")
    resamp_early_r = _run_mild_resampling_with_types(
        model, tokenizer, adapter, device, r_texts,
        bands["early"], r_texts, token_type_map)
    print(f"    Mild resampling (early band, N)...")
    resamp_early_n = _run_mild_resampling_with_types(
        model, tokenizer, adapter, device, n_texts,
        bands["early"], n_texts, token_type_map)
    _clear_mem(device)
    print(f"    Mild resampling (late band, R)...")
    resamp_late_r = _run_mild_resampling_with_types(
        model, tokenizer, adapter, device, r_texts,
        bands["late"], r_texts, token_type_map)
    print(f"    Mild resampling (late band, N)...")
    resamp_late_n = _run_mild_resampling_with_types(
        model, tokenizer, adapter, device, n_texts,
        bands["late"], n_texts, token_type_map)
    _clear_mem(device)

    # Compute token-type-stratified CAI under mild resampling
    results = {"mild_resampling": {}, "overall_resampling": {}}

    print(f"\n    === Token-Type Decomposition (Mild Resampling) ===")
    for ttype_short in ("content", "num", "punct", "ws", "func", "nonws"):
        results["mild_resampling"][ttype_short] = {}
        for k in (1, 3, 5):
            for metric in ("top1", "logprob"):
                key = f"H{k}_{metric}"
                d = _ttype_cai(ctrl_r, ctrl_n,
                               resamp_early_r, resamp_early_n,
                               resamp_late_r, resamp_late_n,
                               k, ttype_short, metric)
                results["mild_resampling"][ttype_short][key] = d
                s = _status(d) if not d.get("insufficient") else "INSUF"
                print(f"    resamp {ttype_short:>8} {key}: CAI={d['cai']:+.5f} "
                      f"[{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] n_r={d['n_r']} n_n={d['n_n']} {s}")

    # Also compute overall H1 and H3 under mild resampling for reference
    print(f"\n    === Overall CAI (Mild Resampling) ===")
    for metric in ("top1", "logprob"):
        for k in (1, 3, 5):
            key = f"H{k}_{metric}"
            cr = np.array([_seq_metric(s, k, metric) for s in ctrl_r])
            cn = np.array([_seq_metric(s, k, metric) for s in ctrl_n])
            er = np.array([_seq_metric(s, k, metric) for s in resamp_early_r])
            en = np.array([_seq_metric(s, k, metric) for s in resamp_early_n])
            lr = np.array([_seq_metric(s, k, metric) for s in resamp_late_r])
            ln = np.array([_seq_metric(s, k, metric) for s in resamp_late_n])
            d = _cai_from_arrays(cr, cn, er, en, lr, ln)
            results["overall_resampling"][key] = d
            print(f"    resamp overall {key}: CAI={d['cai']:+.5f} "
                  f"[{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] {_status(d)}")

    # Token distribution
    r_type_counts = defaultdict(int)
    n_type_counts = defaultdict(int)
    for seq in ctrl_r:
        for ttype_short in ("content", "num", "punct", "ws", "func"):
            r_type_counts[ttype_short] += seq.get(f"H1_{ttype_short}_total", 0)
    for seq in ctrl_n:
        for ttype_short in ("content", "num", "punct", "ws", "func"):
            n_type_counts[ttype_short] += seq.get(f"H1_{ttype_short}_total", 0)
    results["token_distribution_H1"] = {
        "reasoning": dict(r_type_counts),
        "nonreasoning": dict(n_type_counts),
    }
    print(f"\n    Token distribution (H1 targets):")
    print(f"      R: {dict(r_type_counts)}")
    print(f"      N: {dict(n_type_counts)}")

    return results


# ── whitespace_excluded: Whitespace-Excluded Overall CAI ─────────────────────────────────

def run_whitespace_excluded(model, tokenizer, adapter, device,
                                token_type_map, gsm8k_texts, wiki_texts,
                                n_layers, bands):
    """whitespace_excluded: Recompute CAI excluding whitespace targets, under both operators."""
    print(f"\n  == whitespace_excluded: Whitespace-Excluded Overall CAI ==")

    n_sub = min(250, len(gsm8k_texts))
    r_texts = gsm8k_texts[:n_sub]
    n_texts = wiki_texts[:n_sub]

    # Control pass
    print(f"    Control pass (n={n_sub})...")
    r_means, _, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map)
    n_means, _, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map)

    # Mean-blend ablation
    print(f"    Mean-blend ablation...")
    mb_early_r = _extended_ablation_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map,
        {"type": "mean_blend", "layers": bands["early"], "pos_means": r_means, "alpha": ALPHA})
    mb_early_n = _extended_ablation_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map,
        {"type": "mean_blend", "layers": bands["early"], "pos_means": n_means, "alpha": ALPHA})
    mb_late_r = _extended_ablation_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map,
        {"type": "mean_blend", "layers": bands["late"], "pos_means": r_means, "alpha": ALPHA})
    mb_late_n = _extended_ablation_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map,
        {"type": "mean_blend", "layers": bands["late"], "pos_means": n_means, "alpha": ALPHA})
    _clear_mem(device)

    # Mild resampling with token-type tracking
    print(f"    Mild resampling with types...")
    rs_early_r = _run_mild_resampling_with_types(
        model, tokenizer, adapter, device, r_texts,
        bands["early"], r_texts, token_type_map)
    rs_early_n = _run_mild_resampling_with_types(
        model, tokenizer, adapter, device, n_texts,
        bands["early"], n_texts, token_type_map)
    _clear_mem(device)
    rs_late_r = _run_mild_resampling_with_types(
        model, tokenizer, adapter, device, r_texts,
        bands["late"], r_texts, token_type_map)
    rs_late_n = _run_mild_resampling_with_types(
        model, tokenizer, adapter, device, n_texts,
        bands["late"], n_texts, token_type_map)
    _clear_mem(device)

    results = {}

    print(f"\n    === Whitespace-Excluded vs Full CAI ===")
    for op_name, er, en, lr, ln in [
        ("mean_blend", mb_early_r, mb_early_n, mb_late_r, mb_late_n),
        ("mild_resampling", rs_early_r, rs_early_n, rs_late_r, rs_late_n),
    ]:
        results[op_name] = {}
        for variant in ("full", "nonws"):
            results[op_name][variant] = {}
            for metric in ("top1", "logprob"):
                for k in (1, 3, 5):
                    key = f"H{k}_{metric}"
                    if variant == "nonws":
                        d = _ttype_cai(ctrl_r, ctrl_n, er, en, lr, ln,
                                       k, "nonws", metric)
                    else:
                        cr = np.array([_seq_metric(s, k, metric) for s in ctrl_r])
                        cn = np.array([_seq_metric(s, k, metric) for s in ctrl_n])
                        ear = np.array([_seq_metric(s, k, metric) for s in er])
                        ean = np.array([_seq_metric(s, k, metric) for s in en])
                        lar = np.array([_seq_metric(s, k, metric) for s in lr])
                        lan = np.array([_seq_metric(s, k, metric) for s in ln])
                        d = _cai_from_arrays(cr, cn, ear, ean, lar, lan)
                    results[op_name][variant][key] = d
                    s = _status(d) if not d.get("insufficient") else "INSUF"
                    print(f"    {op_name:18s} {variant:6s} {key}: CAI={d['cai']:+.5f} "
                          f"[{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] {s}")

    return results


# ── extension_direction_erasure: Extension Direction Erasure ─────────────────────────────────────

def _compute_domain_mean_directions(r_means, n_means, n_layers):
    """Compute unit between-domain direction at each layer."""
    directions = {}
    for l in range(n_layers):
        r_m = r_means[l].float()
        n_m = n_means[l].float()
        n_pos = min(r_m.shape[0], n_m.shape[0])
        diff = (r_m[:n_pos] - n_m[:n_pos]).mean(dim=0)
        norm = diff.norm()
        if norm > 1e-8:
            directions[l] = diff / norm
        else:
            directions[l] = torch.zeros_like(diff)
    return directions


def _run_direction_erasure_pass(model, tokenizer, adapter, device,
                                texts, band_layers, directions, token_type_map):
    """Run forward with domain-direction erasure and collect metrics."""
    base = adapter.get_base_model(model)
    layers = adapter.get_layers(base)
    hooks = []

    for l_idx in band_layers:
        d_hat = directions.get(l_idx)
        if d_hat is None:
            continue

        def _make_hook(direction):
            def fn(module, inp, out):
                if isinstance(out, tuple):
                    h = out[0]
                    d = direction.to(h.device, h.dtype)
                    proj = (h * d).sum(dim=-1, keepdim=True) * d
                    return (h - proj,) + out[1:]
                d = direction.to(out.device, out.dtype)
                proj = (out * d).sum(dim=-1, keepdim=True) * d
                return out - proj
            return fn

        hooks.append(layers[l_idx].register_forward_hook(_make_hook(d_hat)))

    results = []
    try:
        for seq_idx, text in enumerate(texts):
            input_ids = _tokenize(tokenizer, text, device)
            T = input_ids.shape[1]
            with torch.inference_mode():
                logits = model(input_ids).logits[0].float()
            log_probs = F.log_softmax(logits, dim=-1)
            ids_cpu = input_ids[0].cpu()
            seq_result = {"seq_idx": seq_idx, "n_tokens": int(T)}

            for k in range(1, MAX_HORIZON + 1):
                n_valid = T - k
                if n_valid <= 0:
                    for pfx in ("top1", "top5", "logprob_sum", "rank_sum",
                                "num_top1", "num_total", "punct_top1", "punct_total",
                                "ws_top1", "ws_total", "func_top1", "func_total",
                                "content_top1", "content_total"):
                        seq_result[f"H{k}_{pfx}"] = 0
                    seq_result[f"H{k}_total"] = 0
                    continue

                pred = logits[:n_valid]
                lp = log_probs[:n_valid]
                targets = ids_cpu[k:k + n_valid]
                top1 = (pred.argmax(dim=-1).cpu() == targets)
                top5_idx = pred.topk(5, dim=-1).indices.cpu()
                top5 = (top5_idx == targets.unsqueeze(1)).any(dim=1)
                tgt_lp = lp[torch.arange(n_valid), targets].cpu()
                tgt_logit = pred[torch.arange(n_valid), targets]
                ranks = (pred > tgt_logit.unsqueeze(1)).sum(dim=1).cpu()

                seq_result[f"H{k}_top1"] = int(top1.sum().item())
                seq_result[f"H{k}_top5"] = int(top5.sum().item())
                seq_result[f"H{k}_total"] = int(n_valid)
                seq_result[f"H{k}_logprob_sum"] = float(tgt_lp.sum().item())
                seq_result[f"H{k}_rank_sum"] = float(ranks.float().sum().item())

                for ttype, short in [("number", "num"), ("punctuation", "punct"),
                                     ("whitespace", "ws"), ("function_word", "func"),
                                     ("content_word", "content")]:
                    mask = torch.tensor([token_type_map.get(int(t), "content_word") == ttype
                                         for t in targets], dtype=torch.bool)
                    seq_result[f"H{k}_{short}_top1"] = int(top1[mask].sum().item()) if mask.any() else 0
                    seq_result[f"H{k}_{short}_total"] = int(mask.sum().item())

            results.append(seq_result)
            del logits, log_probs
            _maybe_clear(device, seq_idx + 1)
            if (seq_idx + 1) % 100 == 0:
                print(f"      dir-erase: {seq_idx+1}/{len(texts)}", file=sys.stderr)
    finally:
        for h in hooks:
            h.remove()

    return results


def run_extension_direction_erasure(model, tokenizer, adapter, device,
                                       token_type_map, gsm8k_texts, wiki_texts,
                                       n_layers, bands):
    """extension_direction_erasure: Direction erasure on extension families for 5/5 breadth."""
    print(f"\n  == extension_direction_erasure: Extension Direction Erasure ==")

    n_sub = min(200, len(gsm8k_texts))
    r_texts = gsm8k_texts[:n_sub]
    n_texts = wiki_texts[:n_sub]

    # Control pass (also gives means)
    print(f"    Control pass R (n={n_sub})...")
    r_means, _, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map)
    print(f"    Control pass N (n={n_sub})...")
    n_means, _, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map)

    # Compute between-domain direction
    directions = _compute_domain_mean_directions(r_means, n_means, n_layers)

    # Run direction erasure on each band
    results = {}
    for band_name in ("early", "late"):
        bl = bands[band_name]
        print(f"\n    Direction erasure on {band_name} band (L{bl[0]}-L{bl[-1]}):")
        print(f"      R...")
        er_r = _run_direction_erasure_pass(
            model, tokenizer, adapter, device, r_texts, bl, directions, token_type_map)
        print(f"      N...")
        er_n = _run_direction_erasure_pass(
            model, tokenizer, adapter, device, n_texts, bl, directions, token_type_map)
        results[f"{band_name}_r"] = er_r
        results[f"{band_name}_n"] = er_n
        _clear_mem(device)

    # Also mean-blend reference
    print(f"\n    Mean-blend reference:")
    mb_results = {}
    for band_name in ("early", "late"):
        bl = bands[band_name]
        cfg_r = {"type": "mean_blend", "layers": bl, "pos_means": r_means, "alpha": ALPHA}
        cfg_n = {"type": "mean_blend", "layers": bl, "pos_means": n_means, "alpha": ALPHA}
        mb_results[f"{band_name}_r"] = _extended_ablation_pass(
            model, tokenizer, adapter, r_texts, device, token_type_map, cfg_r)
        mb_results[f"{band_name}_n"] = _extended_ablation_pass(
            model, tokenizer, adapter, n_texts, device, token_type_map, cfg_n)
    _clear_mem(device)

    # Compute CAIs
    cai_out = {}
    for operator, op_data in [("direction_erasure", results), ("mean_blend_ref", mb_results)]:
        cai_out[operator] = {}
        for metric in ("top1", "logprob"):
            for k in (1, 3, 5):
                key = f"H{k}_{metric}"
                cr = np.array([_seq_metric(s, k, metric) for s in ctrl_r])
                cn = np.array([_seq_metric(s, k, metric) for s in ctrl_n])
                er = np.array([_seq_metric(s, k, metric) for s in op_data["early_r"]])
                en = np.array([_seq_metric(s, k, metric) for s in op_data["early_n"]])
                lr = np.array([_seq_metric(s, k, metric) for s in op_data["late_r"]])
                ln = np.array([_seq_metric(s, k, metric) for s in op_data["late_n"]])
                d = _cai_from_arrays(cr, cn, er, en, lr, ln)
                cai_out[operator][key] = d
                s = _status(d)
                print(f"    {operator:20s} {key}: CAI={d['cai']:+.5f} [{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] {s}")

    results["cai"] = cai_out
    return results


# ── hotpot_agnews_h1: Cross-Domain H1 Replication ────────────────────────────────────

def load_hotpotqa(tokenizer, n=500, min_tok=30, max_tok=250, seed=42):
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(ds))
    seqs = []
    for i in idx:
        item = ds[int(i)]
        q = item["question"]
        a = item["answer"]
        context_parts = []
        for title, sents in zip(item["context"]["title"],
                                item["context"]["sentences"]):
            context_parts.append(f"{title}: {''.join(sents)}")
        context = " ".join(context_parts[:3])
        text = f"Question: {q}\nContext: {context}\nAnswer: {a}"
        ids = tokenizer.encode(text, add_special_tokens=False)
        if min_tok <= len(ids) <= max_tok:
            seqs.append({"text": text, "n_tokens": len(ids)})
        if len(seqs) >= n:
            break
    return seqs


def load_agnews(tokenizer, n=500, min_tok=30, max_tok=250, seed=42):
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


def run_hotpot_agnews_h1(model, tokenizer, adapter, device,
                            token_type_map, n_layers, bands, n_seqs=250):
    """hotpot_agnews_h1: H1 under mild resampling on HotpotQA vs AG News."""
    print(f"\n  == hotpot_agnews_h1: Cross-Domain H1 (HotpotQA vs AG News) ==")

    hotpot_raw = load_hotpotqa(tokenizer, n=n_seqs + 200)
    agnews_raw = load_agnews(tokenizer, n=n_seqs + 200)
    hotpot, agnews = length_match(hotpot_raw, agnews_raw, target=n_seqs)
    r_texts = [s["text"] for s in hotpot]
    n_texts = [s["text"] for s in agnews]
    print(f"    Matched: {len(r_texts)} HotpotQA, {len(n_texts)} AG News")

    # Control pass
    print(f"    Control pass...")
    _, _, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map)
    _, _, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map)

    # Mild resampling with token types
    print(f"    Mild resampling (early band)...")
    rs_early_r = _run_mild_resampling_with_types(
        model, tokenizer, adapter, device, r_texts,
        bands["early"], r_texts, token_type_map)
    rs_early_n = _run_mild_resampling_with_types(
        model, tokenizer, adapter, device, n_texts,
        bands["early"], n_texts, token_type_map)
    _clear_mem(device)
    print(f"    Mild resampling (late band)...")
    rs_late_r = _run_mild_resampling_with_types(
        model, tokenizer, adapter, device, r_texts,
        bands["late"], r_texts, token_type_map)
    rs_late_n = _run_mild_resampling_with_types(
        model, tokenizer, adapter, device, n_texts,
        bands["late"], n_texts, token_type_map)
    _clear_mem(device)

    results = {"n_reasoning": len(r_texts), "n_nonreasoning": len(n_texts)}

    # Overall H1 and H3
    print(f"\n    === Overall CAI (HotpotQA vs AG News, mild resampling) ===")
    for metric in ("top1", "logprob"):
        for k in (1, 3, 5):
            key = f"H{k}_{metric}"
            cr = np.array([_seq_metric(s, k, metric) for s in ctrl_r])
            cn = np.array([_seq_metric(s, k, metric) for s in ctrl_n])
            er = np.array([_seq_metric(s, k, metric) for s in rs_early_r])
            en = np.array([_seq_metric(s, k, metric) for s in rs_early_n])
            lr = np.array([_seq_metric(s, k, metric) for s in rs_late_r])
            ln = np.array([_seq_metric(s, k, metric) for s in rs_late_n])
            d = _cai_from_arrays(cr, cn, er, en, lr, ln)
            results[f"overall_{key}"] = d
            print(f"    resamp overall {key}: {d['cai']:+.5f} [{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] {_status(d)}")

    # Token-type stratified H1
    print(f"\n    === Token-Type H1 (HotpotQA vs AG News, mild resampling) ===")
    for ttype_short in ("content", "num", "punct", "ws", "func", "nonws"):
        for metric in ("top1",):
            d = _ttype_cai(ctrl_r, ctrl_n,
                           rs_early_r, rs_early_n,
                           rs_late_r, rs_late_n,
                           1, ttype_short, metric)
            results[f"H1_{ttype_short}_{metric}"] = d
            s = _status(d) if not d.get("insufficient") else "INSUF"
            print(f"    resamp {ttype_short:>8} H1_{metric}: {d['cai']:+.5f} "
                  f"[{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] {s}")

    return results


# ── random_band_null: H1 Random-Band Null under Mild Resampling ──────────────────────

def run_random_band_null(model, tokenizer, adapter, device,
                                token_type_map, gsm8k_texts, wiki_texts,
                                n_layers, bands):
    """random_band_null: Is the early band special for H1 under mild resampling?"""
    print(f"\n  == random_band_null: H1 Random-Band Null (Mild Resampling) ==")

    n_sub = min(150, len(gsm8k_texts))
    r_texts = gsm8k_texts[:n_sub]
    n_texts = wiki_texts[:n_sub]

    # Control pass
    print(f"    Control pass (n={n_sub})...")
    _, _, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map)
    _, _, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map)

    band_size = len(bands["early"])
    late_layers = bands["late"]

    # Late-band resampling as fixed reference
    print(f"    Late-band resampling...")
    rs_late_r = _run_mild_resampling_with_types(
        model, tokenizer, adapter, device, r_texts,
        late_layers, r_texts, token_type_map)
    rs_late_n = _run_mild_resampling_with_types(
        model, tokenizer, adapter, device, n_texts,
        late_layers, n_texts, token_type_map)
    _clear_mem(device)

    # Sweep contiguous bands
    max_start = n_layers - band_size
    n_bands = min(max_start + 1, 15)  # Cap at 15 for compute budget
    step = max(1, (max_start + 1) // n_bands)
    band_starts = list(range(0, max_start + 1, step))
    if band_starts[-1] != max_start:
        band_starts.append(max_start)

    results = {"bands": [], "early_band": list(bands["early"])}

    for start in band_starts:
        bl = list(range(start, start + band_size))
        print(f"    Band L{bl[0]}-L{bl[-1]}...")
        rs_r = _run_mild_resampling_with_types(
            model, tokenizer, adapter, device, r_texts,
            bl, r_texts, token_type_map)
        rs_n = _run_mild_resampling_with_types(
            model, tokenizer, adapter, device, n_texts,
            bl, n_texts, token_type_map)
        _clear_mem(device)

        band_result = {"start": start, "layers": bl}
        for metric in ("top1",):
            for k in (1, 3):
                key = f"H{k}_{metric}"
                cr = np.array([_seq_metric(s, k, metric) for s in ctrl_r])
                cn = np.array([_seq_metric(s, k, metric) for s in ctrl_n])
                er = np.array([_seq_metric(s, k, metric) for s in rs_r])
                en = np.array([_seq_metric(s, k, metric) for s in rs_n])
                lr = np.array([_seq_metric(s, k, metric) for s in rs_late_r])
                ln = np.array([_seq_metric(s, k, metric) for s in rs_late_n])
                d = _cai_from_arrays(cr, cn, er, en, lr, ln)
                band_result[key] = d
                is_early = (start == bands["early"][0])
                marker = " <-- EARLY" if is_early else ""
                print(f"      {key}: {d['cai']:+.5f} [{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] {_status(d)}{marker}")

        results["bands"].append(band_result)

    # Compute where early band falls in the null distribution
    early_start = bands["early"][0]
    for k in (1, 3):
        key = f"H{k}_top1"
        values = [b[key]["cai"] for b in results["bands"]]
        early_val = None
        for b in results["bands"]:
            if b["start"] == early_start:
                early_val = b[key]["cai"]
                break
        if early_val is not None:
            pctile = sum(1 for v in values if v <= early_val) / len(values) * 100
            results[f"early_percentile_{key}"] = pctile
            print(f"\n    Early band {key}: percentile={pctile:.0f}% "
                  f"(val={early_val:+.5f}, null mean={np.mean(values):+.5f}±{np.std(values):.5f})")

    return results


# ── Main orchestrator ───────────────────────────────────────────────────

def run_model(model_id, n_seqs, tasks, is_extension=False):
    short = model_id.split("/")[-1]
    print(f"\n{'='*70}")
    print(f"MODEL: {short} {'(extension)' if is_extension else ''}")
    print(f"Tasks: {tasks}")
    print(f"{'='*70}")

    loaded = load_model_and_tokenizer(model_id)
    model, tokenizer, device = loaded.model, loaded.tokenizer, loaded.device
    adapter = resolve_adapter(model)
    base = adapter.get_base_model(model)
    n_layers = len(adapter.get_layers(base))
    bands = get_bands(n_layers)

    print(f"  Layers: {n_layers}, Early: L{bands['early'][0]}-{bands['early'][-1]}, "
          f"Late: L{bands['late'][0]}-{bands['late'][-1]}")

    token_type_map = _build_token_type_map(tokenizer)

    # Load data
    gsm8k_raw = load_gsm8k(tokenizer, n=n_seqs + 200)
    wiki_raw = load_wikitext(tokenizer, n=n_seqs + 200)
    gsm8k, wiki = length_match(gsm8k_raw, wiki_raw, target=n_seqs)
    gsm8k_texts = [s["text"] for s in gsm8k]
    wiki_texts = [s["text"] for s in wiki]
    print(f"  Matched: {len(gsm8k_texts)} GSM8K, {len(wiki_texts)} Wiki")

    results = {"model": short, "n_layers": n_layers,
               "n_reasoning": len(gsm8k_texts), "n_nonreasoning": len(wiki_texts)}

    if "h1_target_type_resample" in tasks:
        results["h1_target_type_resample"] = run_h1_target_type_resample(
            model, tokenizer, adapter, device, token_type_map,
            gsm8k_texts, wiki_texts, n_layers, bands)
        _clear_mem(device)

    if "whitespace_excluded" in tasks:
        results["whitespace_excluded_whitespace_excluded"] = run_whitespace_excluded(
            model, tokenizer, adapter, device, token_type_map,
            gsm8k_texts, wiki_texts, n_layers, bands)
        _clear_mem(device)

    if "extension_direction_erasure" in tasks:
        results["extension_direction_erasure_extension_direction_erasure"] = run_extension_direction_erasure(
            model, tokenizer, adapter, device, token_type_map,
            gsm8k_texts, wiki_texts, n_layers, bands)
        _clear_mem(device)

    if "hotpot_agnews_h1" in tasks:
        results["hotpot_agnews_h1"] = run_hotpot_agnews_h1(
            model, tokenizer, adapter, device, token_type_map,
            n_layers, bands, n_seqs=n_seqs)
        _clear_mem(device)

    if "random_band_null" in tasks:
        results["random_band_null"] = run_random_band_null(
            model, tokenizer, adapter, device, token_type_map,
            gsm8k_texts, wiki_texts, n_layers, bands)
        _clear_mem(device)

    # Save
    out_path = OUTPUT_DIR / f"{short}_results.json"
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text())
            for k, v in results.items():
                existing[k] = v
            results = existing
        except (json.JSONDecodeError, KeyError):
            pass
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved: {out_path}")

    del model, tokenizer, loaded, adapter
    _clear_mem(device)
    return results


def compile_summary(all_results):
    summary = {"models": {}, "critical_verdicts": {}}

    for r in all_results:
        m_name = r["model"]
        m = {}

        # h1_target_type_resample: H1 token-type under resampling
        v1 = r.get("h1_target_type_resample", {})
        if "mild_resampling" in v1:
            for ttype in ("content", "num", "punct", "ws", "func", "nonws"):
                for key in ("H1_top1", "H3_top1", "H1_logprob"):
                    d = v1["mild_resampling"].get(ttype, {}).get(key)
                    if d:
                        m[f"h1_target_type_resample_resamp_{ttype}_{key}"] = {
                            "cai": d["cai"], "ci": d["ci"],
                            "pass": d.get("excl_zero", False) and d["cai"] > 0}

        # h1_target_type_resample: Overall reference
        if "overall_resampling" in v1:
            for key in ("H1_top1", "H3_top1", "H1_logprob", "H3_logprob"):
                d = v1["overall_resampling"].get(key)
                if d:
                    m[f"h1_target_type_resample_resamp_overall_{key}"] = {
                        "cai": d["cai"], "ci": d["ci"],
                        "pass": d.get("excl_zero", False) and d["cai"] > 0}

        # whitespace_excluded
        v2 = r.get("whitespace_excluded_whitespace_excluded", {})
        for op in ("mean_blend", "mild_resampling"):
            if op in v2:
                for variant in ("full", "nonws"):
                    for key in ("H1_top1", "H3_top1"):
                        d = v2[op].get(variant, {}).get(key)
                        if d:
                            m[f"whitespace_excluded_{op}_{variant}_{key}"] = {
                                "cai": d["cai"], "ci": d["ci"],
                                "pass": d.get("excl_zero", False) and d["cai"] > 0}

        # extension_direction_erasure
        v3 = r.get("extension_direction_erasure_extension_direction_erasure", {}).get("cai", {})
        for op in ("direction_erasure", "mean_blend_ref"):
            if op in v3:
                for key in ("H1_top1", "H3_top1", "H1_logprob", "H3_logprob"):
                    d = v3[op].get(key)
                    if d:
                        m[f"extension_direction_erasure_{op}_{key}"] = {
                            "cai": d["cai"], "ci": d["ci"],
                            "pass": d.get("excl_zero", False) and d["cai"] > 0}

        # hotpot_agnews_h1
        v4 = r.get("hotpot_agnews_h1", {})
        for key in ("overall_H1_top1", "overall_H3_top1", "overall_H1_logprob",
                     "H1_content_top1", "H1_ws_top1", "H1_nonws_top1"):
            d = v4.get(key)
            if d:
                m[f"hotpot_agnews_h1_{key}"] = {
                    "cai": d["cai"], "ci": d["ci"],
                    "pass": d.get("excl_zero", False) and d["cai"] > 0}

        summary["models"][m_name] = m

    # Aggregate verdicts
    tests = set()
    for m_data in summary["models"].values():
        tests.update(m_data.keys())
    for test in sorted(tests):
        passes = sum(1 for m in summary["models"].values()
                     if test in m and m[test].get("pass", False))
        total = sum(1 for m in summary["models"].values() if test in m)
        if total > 0:
            summary["critical_verdicts"][test] = f"{passes}/{total}"

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--tasks", type=str, default="h1_target_type_resample,whitespace_excluded,hotpot_agnews_h1")
    parser.add_argument("--n-seqs", type=int, default=300)
    parser.add_argument("--include-extension", action="store_true")
    parser.add_argument("--allow-concurrent", action="store_true")
    args = parser.parse_args()

    run_lock = None
    try:
        if not args.allow_concurrent:
            try:
                run_lock = _acquire_lock()
            except RuntimeError as e:
                raise SystemExit(str(e))

        tasks = [p.strip() for p in args.tasks.split(",") if p.strip()]
        print("H=1 mild-resample support checks")
        print(f"Tasks: {tasks}")
        print(f"N sequences: {args.n_seqs}")

        all_results = []

        # Primary models: h1_target_type_resample, whitespace_excluded, hotpot_agnews_h1, random_band_null
        primary_tasks = [p for p in tasks if p != "extension_direction_erasure"]
        if primary_tasks:
            models = PRIMARY_MODELS[:]
            if args.model:
                models = [m for m in models if args.model.lower() in m.lower()]
            for model_id in models:
                r = run_model(model_id, args.n_seqs, primary_tasks)
                all_results.append(r)

        # Extension models: h1_target_type_resample (token-type resampling) + extension_direction_erasure (direction erasure)
        ext_tasks = [p for p in tasks if p in ("h1_target_type_resample", "extension_direction_erasure")]
        if ext_tasks and args.include_extension:
            models = EXTENSION_MODELS[:]
            if args.model:
                models = [m for m in models if args.model.lower() in m.lower()]
            for model_id in models:
                r = run_model(model_id, args.n_seqs, ext_tasks, is_extension=True)
                all_results.append(r)

        # Load all results from disk for summary
        all_on_disk = []
        for path in sorted(OUTPUT_DIR.glob("*_results.json")):
            try:
                all_on_disk.append(json.loads(path.read_text()))
            except (json.JSONDecodeError, OSError):
                continue

        summary = compile_summary(all_on_disk)
        summary_path = OUTPUT_DIR / "cross_model_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"\nCross-model summary: {summary_path}")

        print(f"\n{'='*70}")
        print("H1 SUPPORT CHECK VERDICT TABLE")
        print(f"{'='*70}")
        for test, verdict in sorted(summary.get("critical_verdicts", {}).items()):
            print(f"  {test}: {verdict}")

        return all_results
    finally:
        _release_lock(run_lock)


if __name__ == "__main__":
    main()
