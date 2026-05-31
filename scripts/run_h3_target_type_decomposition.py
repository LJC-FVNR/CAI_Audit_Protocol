"""Run the H=3 mean-blend target-type decomposition for GSM8K versus Wikitext.

This script produces the conditional CAI cells and mixture diagnostics behind the main whitespace-confound result.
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
    _seq_metric, compute_cai_extended, get_bands,
    HiddenStateCollector,
    ALPHA, MAX_HORIZON, N_BOOT, RNG,
)

OUTPUT_DIR = ROOT / "results" / "raw" / "h3_target_type_decomposition"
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
        raise RuntimeError("Another run_u run is active.")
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


# ── extension_resample: Extension families mild resampling ────────────────────────────────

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


class MildResamplingAblator:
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


def _run_mild_resampling(model, tokenizer, adapter, device,
                         texts, band_layers, repl_texts, alpha=ALPHA):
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
            for k in range(1, MAX_HORIZON + 1):
                n_valid = T - k
                if n_valid <= 0:
                    seq_result[f"H{k}_top1"] = 0
                    seq_result[f"H{k}_total"] = 0
                    seq_result[f"H{k}_logprob_sum"] = 0.0
                    continue
                pred = logits[:n_valid]
                lp = log_probs[:n_valid]
                targets = ids_cpu[k:k + n_valid]
                top1 = (pred.argmax(dim=-1).cpu() == targets)
                tgt_lp = lp[torch.arange(n_valid), targets].cpu()
                seq_result[f"H{k}_top1"] = int(top1.sum().item())
                seq_result[f"H{k}_total"] = int(n_valid)
                seq_result[f"H{k}_logprob_sum"] = float(tgt_lp.sum().item())

            results.append(seq_result)
            del logits, log_probs, input_ids, repl_states
            _maybe_clear(device, seq_idx + 1)
        finally:
            ablator.remove()

    return results


def run_extension_resample(model, tokenizer, adapter, device,
                                token_type_map, gsm8k_texts, wiki_texts,
                                n_layers, bands):
    """extension_resample: mild resampling on extension families for breadth confirmation."""
    print(f"\n  == extension_resample: Extension mild resampling ==")

    n_sub = min(200, len(gsm8k_texts))
    r_texts = gsm8k_texts[:n_sub]
    n_texts = wiki_texts[:n_sub]

    # Control pass
    print(f"    Control pass (n={n_sub})...")
    _, _, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map)
    _, _, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map)

    # Also need mean-blend CAI as the reference
    r_means, _, _ = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map)
    n_means, _, _ = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map)

    results = {"mean_blend": {}, "mild_resampling": {}}

    # Mean-blend ablation (reference)
    print(f"    Mean-blend ablation (reference)...")
    for band_name in ("early", "late"):
        bl = bands[band_name]
        cfg_r = {"type": "mean_blend", "layers": bl, "pos_means": r_means, "alpha": ALPHA}
        cfg_n = {"type": "mean_blend", "layers": bl, "pos_means": n_means, "alpha": ALPHA}
        abl_r = _extended_ablation_pass(model, tokenizer, adapter, r_texts, device, token_type_map, cfg_r)
        abl_n = _extended_ablation_pass(model, tokenizer, adapter, n_texts, device, token_type_map, cfg_n)
        results["mean_blend"][f"{band_name}_r"] = abl_r
        results["mean_blend"][f"{band_name}_n"] = abl_n
    _clear_mem(device)

    # Mild resampling
    print(f"    Mild resampling...")
    for band_name in ("early", "late"):
        bl = bands[band_name]
        print(f"      {band_name} R...")
        rs_r = _run_mild_resampling(model, tokenizer, adapter, device, r_texts, bl, r_texts)
        print(f"      {band_name} N...")
        rs_n = _run_mild_resampling(model, tokenizer, adapter, device, n_texts, bl, n_texts)
        results["mild_resampling"][f"{band_name}_r"] = rs_r
        results["mild_resampling"][f"{band_name}_n"] = rs_n
    _clear_mem(device)

    # Compute CAIs
    cai_out = {}
    for operator in ("mean_blend", "mild_resampling"):
        cai_out[operator] = {}
        for metric in ("top1", "logprob"):
            for k in range(1, MAX_HORIZON + 1):
                key = f"H{k}_{metric}"
                cr = np.array([_seq_metric(s, k, metric) for s in ctrl_r])
                cn = np.array([_seq_metric(s, k, metric) for s in ctrl_n])
                er = np.array([_seq_metric(s, k, metric) for s in results[operator]["early_r"]])
                en = np.array([_seq_metric(s, k, metric) for s in results[operator]["early_n"]])
                lr = np.array([_seq_metric(s, k, metric) for s in results[operator]["late_r"]])
                ln = np.array([_seq_metric(s, k, metric) for s in results[operator]["late_n"]])
                d = _cai_from_arrays(cr, cn, er, en, lr, ln)
                cai_out[operator][key] = d
                s = _status(d)
                print(f"    {operator} {key}: CAI={d['cai']:+.5f} [{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] {s}")

    return {"cai": cai_out, "n_sub": n_sub}


# ── domain_mean_erasure: Domain-mean direction erasure ─────────────────────────────────────

class DirectionErasureAblator:
    """Project out a specific direction from hidden states at target layers.

    h' = h - (h . d_hat) * d_hat

    where d_hat is the unit between-domain mean direction at that layer.
    """

    def __init__(self, model, adapter, target_layers, directions):
        self.hooks = []
        self.target_layers = set(target_layers)
        self.directions = directions  # {layer: unit_direction_tensor}
        base = adapter.get_base_model(model)
        self.layers = adapter.get_layers(base)

    def register(self):
        for l_idx in self.target_layers:
            layer = self.layers[l_idx]
            d_hat = self.directions.get(l_idx)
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

            self.hooks.append(layer.register_forward_hook(_make_hook(d_hat)))

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


def _compute_domain_mean_directions(r_means, n_means, n_layers):
    """Compute unit between-domain direction at each layer (pooled across positions)."""
    directions = {}
    for l in range(n_layers):
        r_m = r_means[l].float()  # [max_len, d]
        n_m = n_means[l].float()
        # Pool across positions (weighted equally)
        n_pos = min(r_m.shape[0], n_m.shape[0])
        diff = (r_m[:n_pos] - n_m[:n_pos]).mean(dim=0)  # [d]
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


def run_domain_mean_erasure(model, tokenizer, adapter, device,
                             token_type_map, gsm8k_texts, wiki_texts,
                             n_layers, bands):
    """domain_mean_erasure: Project out domain-mean direction from hidden states."""
    print(f"\n  == domain_mean_erasure: Domain-mean direction erasure ==")

    n_sub = min(250, len(gsm8k_texts))
    r_texts = gsm8k_texts[:n_sub]
    n_texts = wiki_texts[:n_sub]

    # Control pass (also gives us means)
    print(f"    Control pass R (n={n_sub})...")
    r_means, _, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map)
    print(f"    Control pass N (n={n_sub})...")
    n_means, _, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map)

    # Compute between-domain direction at each layer
    directions = _compute_domain_mean_directions(r_means, n_means, n_layers)

    # Compute direction norms (before normalization) for reporting
    dir_norms = {}
    for l in range(n_layers):
        r_m = r_means[l].float()
        n_m = n_means[l].float()
        n_pos = min(r_m.shape[0], n_m.shape[0])
        diff = (r_m[:n_pos] - n_m[:n_pos]).mean(dim=0)
        dir_norms[l] = float(diff.norm().item())
    print(f"    Domain direction norms: early={np.mean([dir_norms[l] for l in bands['early']]):.3f}, "
          f"late={np.mean([dir_norms[l] for l in bands['late']]):.3f}")

    # Run direction erasure on each band
    results = {"direction_norms": {str(l): v for l, v in dir_norms.items()}}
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

    # Also run standard mean-blend for comparison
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

    # Compute CAIs for both operators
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
                print(f"    {operator} {key}: CAI={d['cai']:+.5f} [{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] {s}")

    results["cai"] = cai_out
    return results


# ── perplexity_control: Perplexity-matched domain control ─────────────────────────────────

def _compute_per_seq_perplexity(model, tokenizer, device, texts, max_length=MAX_SEQ_LEN):
    """Compute per-sequence perplexity."""
    ppls = []
    for seq_idx, text in enumerate(texts):
        input_ids = _tokenize(tokenizer, text, device, max_length)
        T = input_ids.shape[1]
        if T < 2:
            ppls.append(float('inf'))
            continue
        with torch.inference_mode():
            logits = model(input_ids).logits[0, :-1].float()
        targets = input_ids[0, 1:]
        loss = F.cross_entropy(logits, targets, reduction='mean')
        ppls.append(float(torch.exp(loss).item()))
        del logits
        _maybe_clear(device, seq_idx + 1, every=50)
    return ppls


def _perplexity_match(seqs_a, ppls_a, seqs_b, ppls_b, target=200, tol=0.3):
    """Match sequences from two lists by perplexity within tolerance.

    For each seq in A, find closest-perplexity seq in B (within tol fraction).
    Returns matched pairs.
    """
    used_b = set()
    matched_a, matched_b = [], []

    # Sort A by perplexity for systematic matching
    order_a = np.argsort(ppls_a)
    ppls_b_arr = np.array(ppls_b)

    for ia in order_a:
        pa = ppls_a[ia]
        if pa == float('inf') or pa < 1.0:
            continue
        # Find closest unused match in B within tolerance
        diffs = np.abs(ppls_b_arr - pa)
        sorted_b = np.argsort(diffs)
        for ib in sorted_b:
            ib = int(ib)
            if ib in used_b:
                continue
            if ppls_b[ib] == float('inf') or ppls_b[ib] < 1.0:
                continue
            if abs(ppls_b[ib] - pa) / max(pa, 1.0) <= tol:
                matched_a.append(seqs_a[ia])
                matched_b.append(seqs_b[ib])
                used_b.add(ib)
                break
        if len(matched_a) >= target:
            break

    return matched_a, matched_b


def run_perplexity_control(model, tokenizer, adapter, device,
                              token_type_map, gsm8k_raw, wiki_raw,
                              n_layers, bands):
    """perplexity_control: Perplexity-matched domain control."""
    print(f"\n  == perplexity_control: Perplexity-matched domain control ==")

    r_texts_all = [s["text"] for s in gsm8k_raw[:500]]
    n_texts_all = [s["text"] for s in wiki_raw[:500]]

    print(f"    Computing perplexities (GSM8K n={len(r_texts_all)})...")
    r_ppls = _compute_per_seq_perplexity(model, tokenizer, device, r_texts_all)
    _clear_mem(device)
    print(f"    Computing perplexities (Wiki n={len(n_texts_all)})...")
    n_ppls = _compute_per_seq_perplexity(model, tokenizer, device, n_texts_all)
    _clear_mem(device)

    print(f"    GSM8K ppl: mean={np.mean([p for p in r_ppls if p < 1e6]):.1f}, "
          f"median={np.median([p for p in r_ppls if p < 1e6]):.1f}")
    print(f"    Wiki ppl: mean={np.mean([p for p in n_ppls if p < 1e6]):.1f}, "
          f"median={np.median([p for p in n_ppls if p < 1e6]):.1f}")

    # Match by perplexity
    target_n = 200
    r_matched, n_matched = _perplexity_match(
        gsm8k_raw[:500], r_ppls, wiki_raw[:500], n_ppls,
        target=target_n, tol=0.30)
    print(f"    Perplexity-matched: {len(r_matched)} pairs")

    if len(r_matched) < 50:
        print(f"    WARNING: too few matches ({len(r_matched)}), trying wider tolerance")
        r_matched, n_matched = _perplexity_match(
            gsm8k_raw[:500], r_ppls, wiki_raw[:500], n_ppls,
            target=target_n, tol=0.50)
        print(f"    Wider-tol matched: {len(r_matched)} pairs")

    if len(r_matched) < 30:
        print(f"    INSUFFICIENT matches, skipping perplexity_control")
        return {"error": "insufficient_matches", "n_matched": len(r_matched)}

    r_texts = [s["text"] for s in r_matched]
    n_texts = [s["text"] for s in n_matched]

    # Run standard CAI on perplexity-matched data
    print(f"    Control pass (ppl-matched, n={len(r_texts)})...")
    r_means, _, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map)
    n_means, _, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map)

    for band_name in ("early", "late"):
        bl = bands[band_name]
        cfg_r = {"type": "mean_blend", "layers": bl, "pos_means": r_means, "alpha": ALPHA}
        cfg_n = {"type": "mean_blend", "layers": bl, "pos_means": n_means, "alpha": ALPHA}
        early_r = _extended_ablation_pass(model, tokenizer, adapter, r_texts, device, token_type_map, cfg_r)
        early_n = _extended_ablation_pass(model, tokenizer, adapter, n_texts, device, token_type_map, cfg_n)
        if band_name == "early":
            abl_early_r, abl_early_n = early_r, early_n
        else:
            abl_late_r, abl_late_n = early_r, early_n
    _clear_mem(device)

    cai_out = {}
    for metric in ("top1", "logprob"):
        for k in (1, 3, 5):
            key = f"H{k}_{metric}"
            cr = np.array([_seq_metric(s, k, metric) for s in ctrl_r])
            cn = np.array([_seq_metric(s, k, metric) for s in ctrl_n])
            er = np.array([_seq_metric(s, k, metric) for s in abl_early_r])
            en = np.array([_seq_metric(s, k, metric) for s in abl_early_n])
            lr = np.array([_seq_metric(s, k, metric) for s in abl_late_r])
            ln = np.array([_seq_metric(s, k, metric) for s in abl_late_n])
            d = _cai_from_arrays(cr, cn, er, en, lr, ln)
            cai_out[key] = d
            s = _status(d)
            print(f"    Ppl-matched {key}: CAI={d['cai']:+.5f} [{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] {s}")

    return {
        "n_matched": len(r_texts),
        "cai": cai_out,
        "r_ppl_summary": {"mean": float(np.mean([p for p in r_ppls if p < 1e6])),
                          "median": float(np.median([p for p in r_ppls if p < 1e6]))},
        "n_ppl_summary": {"mean": float(np.mean([p for p in n_ppls if p < 1e6])),
                          "median": float(np.median([p for p in n_ppls if p < 1e6]))},
    }


# ── target_type_decomposition: Token-type decomposition ─────────────────────────────────────────

def _seq_ttype_metric(seq, k, ttype_short):
    """Extract per-sequence token-type-stratified top1 accuracy for horizon k."""
    total = seq.get(f"H{k}_{ttype_short}_total", 0)
    if total == 0:
        return None  # no tokens of this type in this sequence
    return seq.get(f"H{k}_{ttype_short}_top1", 0) / total


def _ttype_cai(ctrl_r, ctrl_n, early_r, early_n, late_r, late_n, k, ttype_short):
    """Compute stratified CAI for a specific token type."""
    cr, cn, er, en, lr, ln = [], [], [], [], [], []
    n = min(len(ctrl_r), len(early_r), len(late_r))
    for i in range(n):
        v_cr = _seq_ttype_metric(ctrl_r[i], k, ttype_short)
        v_er = _seq_ttype_metric(early_r[i], k, ttype_short)
        v_lr = _seq_ttype_metric(late_r[i], k, ttype_short)
        if v_cr is not None and v_er is not None and v_lr is not None:
            cr.append(v_cr)
            er.append(v_er)
            lr.append(v_lr)
    n2 = min(len(ctrl_n), len(early_n), len(late_n))
    for i in range(n2):
        v_cn = _seq_ttype_metric(ctrl_n[i], k, ttype_short)
        v_en = _seq_ttype_metric(early_n[i], k, ttype_short)
        v_ln = _seq_ttype_metric(late_n[i], k, ttype_short)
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


def run_target_type_decomposition(model, tokenizer, adapter, device,
                               token_type_map, gsm8k_texts, wiki_texts,
                               n_layers, bands):
    """target_type_decomposition: Complete token-type decomposition to find what drives positive CAI."""
    print(f"\n  == target_type_decomposition: Token-type decomposition ==")

    n_sub = min(300, len(gsm8k_texts))
    r_texts = gsm8k_texts[:n_sub]
    n_texts = wiki_texts[:n_sub]

    print(f"    Control + ablation passes (n={n_sub})...")
    r_means, _, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map)
    n_means, _, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map)

    early_r = _extended_ablation_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map,
        {"type": "mean_blend", "layers": bands["early"], "pos_means": r_means, "alpha": ALPHA})
    early_n = _extended_ablation_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map,
        {"type": "mean_blend", "layers": bands["early"], "pos_means": n_means, "alpha": ALPHA})
    late_r = _extended_ablation_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map,
        {"type": "mean_blend", "layers": bands["late"], "pos_means": r_means, "alpha": ALPHA})
    late_n = _extended_ablation_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map,
        {"type": "mean_blend", "layers": bands["late"], "pos_means": n_means, "alpha": ALPHA})
    _clear_mem(device)

    # Compute stratified CAI for each token type
    results = {}
    for ttype_short in ("content", "num", "punct", "ws", "func"):
        results[ttype_short] = {}
        for k in (1, 3, 5):
            key = f"H{k}"
            d = _ttype_cai(ctrl_r, ctrl_n, early_r, early_n, late_r, late_n,
                           k, ttype_short)
            results[ttype_short][key] = d
            s = _status(d) if not d.get("insufficient") else "INSUF"
            print(f"    {ttype_short:>8} {key}: CAI={d['cai']:+.5f} "
                  f"[{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] n_r={d['n_r']} n_n={d['n_n']} {s}")

    # Also report overall top1 for reference
    for k in (1, 3, 5):
        cr = np.array([_seq_metric(s, k, "top1") for s in ctrl_r])
        cn = np.array([_seq_metric(s, k, "top1") for s in ctrl_n])
        er = np.array([_seq_metric(s, k, "top1") for s in early_r])
        en = np.array([_seq_metric(s, k, "top1") for s in early_n])
        lr = np.array([_seq_metric(s, k, "top1") for s in late_r])
        ln = np.array([_seq_metric(s, k, "top1") for s in late_n])
        d = _cai_from_arrays(cr, cn, er, en, lr, ln)
        results[f"overall_H{k}"] = d
        print(f"    {'overall':>8} H{k}: CAI={d['cai']:+.5f} "
              f"[{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] {_status(d)}")

    # Token-type distribution summary
    r_type_counts = defaultdict(int)
    n_type_counts = defaultdict(int)
    for seq in ctrl_r:
        for ttype_short in ("content", "num", "punct", "ws", "func"):
            r_type_counts[ttype_short] += seq.get(f"H3_{ttype_short}_total", 0)
    for seq in ctrl_n:
        for ttype_short in ("content", "num", "punct", "ws", "func"):
            n_type_counts[ttype_short] += seq.get(f"H3_{ttype_short}_total", 0)
    results["token_distribution"] = {
        "reasoning": dict(r_type_counts),
        "nonreasoning": dict(n_type_counts),
    }
    print(f"\n    Token distribution (H3 targets):")
    print(f"      R: {dict(r_type_counts)}")
    print(f"      N: {dict(n_type_counts)}")

    return results


# ── horizon_curve: Full horizon curve under both operators ──────────────────────────

def run_horizon_curve(model, tokenizer, adapter, device,
                         token_type_map, gsm8k_texts, wiki_texts,
                         n_layers, bands):
    """horizon_curve: Full H1-H8 curve for mean-blend vs mild-resampling."""
    print(f"\n  == horizon_curve: Full horizon curve (mean-blend vs resampling) ==")

    n_sub = min(200, len(gsm8k_texts))
    r_texts = gsm8k_texts[:n_sub]
    n_texts = wiki_texts[:n_sub]

    # Control
    print(f"    Control pass (n={n_sub})...")
    r_means, _, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map)
    n_means, _, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map)

    # Mean-blend ablation
    print(f"    Mean-blend ablation...")
    mb = {}
    for band_name in ("early", "late"):
        bl = bands[band_name]
        cfg_r = {"type": "mean_blend", "layers": bl, "pos_means": r_means, "alpha": ALPHA}
        cfg_n = {"type": "mean_blend", "layers": bl, "pos_means": n_means, "alpha": ALPHA}
        mb[f"{band_name}_r"] = _extended_ablation_pass(
            model, tokenizer, adapter, r_texts, device, token_type_map, cfg_r)
        mb[f"{band_name}_n"] = _extended_ablation_pass(
            model, tokenizer, adapter, n_texts, device, token_type_map, cfg_n)
    _clear_mem(device)

    # Mild resampling
    print(f"    Mild resampling ablation...")
    rs = {}
    for band_name in ("early", "late"):
        bl = bands[band_name]
        print(f"      {band_name} R...")
        rs[f"{band_name}_r"] = _run_mild_resampling(
            model, tokenizer, adapter, device, r_texts, bl, r_texts)
        print(f"      {band_name} N...")
        rs[f"{band_name}_n"] = _run_mild_resampling(
            model, tokenizer, adapter, device, n_texts, bl, n_texts)
    _clear_mem(device)

    # Compute full horizon curves
    results = {"mean_blend": {}, "mild_resampling": {}}
    print(f"\n    Horizon curve:")
    for operator, data in [("mean_blend", mb), ("mild_resampling", rs)]:
        for metric in ("top1", "logprob"):
            curve = {}
            for k in range(1, MAX_HORIZON + 1):
                cr = np.array([_seq_metric(s, k, metric) for s in ctrl_r])
                cn = np.array([_seq_metric(s, k, metric) for s in ctrl_n])
                er = np.array([_seq_metric(s, k, metric) for s in data["early_r"]])
                en = np.array([_seq_metric(s, k, metric) for s in data["early_n"]])
                lr = np.array([_seq_metric(s, k, metric) for s in data["late_r"]])
                ln = np.array([_seq_metric(s, k, metric) for s in data["late_n"]])
                d = _cai_from_arrays(cr, cn, er, en, lr, ln)
                curve[f"H{k}"] = d
                s = _status(d)
                print(f"      {operator:20s} {metric:8s} H{k}: {d['cai']:+.5f} {s}")
            results[operator][metric] = curve

    return results


# ── Main orchestrator ────────────────────────────────────────────────────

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

    if "extension_resample" in tasks:
        results["extension_resample"] = run_extension_resample(
            model, tokenizer, adapter, device, token_type_map,
            gsm8k_texts, wiki_texts, n_layers, bands)
        _clear_mem(device)

    if "domain_mean_erasure" in tasks:
        results["domain_mean_erasure"] = run_domain_mean_erasure(
            model, tokenizer, adapter, device, token_type_map,
            gsm8k_texts, wiki_texts, n_layers, bands)
        _clear_mem(device)

    if "perplexity_control" in tasks:
        results["perplexity_control"] = run_perplexity_control(
            model, tokenizer, adapter, device, token_type_map,
            gsm8k_raw, wiki_raw, n_layers, bands)
        _clear_mem(device)

    if "target_type_decomposition" in tasks:
        results["target_type_decomposition"] = run_target_type_decomposition(
            model, tokenizer, adapter, device, token_type_map,
            gsm8k_texts, wiki_texts, n_layers, bands)
        _clear_mem(device)

    if "horizon_curve" in tasks:
        results["horizon_curve"] = run_horizon_curve(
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
    summary = {"models": {}, "verdicts": {}}

    for r in all_results:
        m_name = r["model"]
        m = {}

        # extension_resample
        if "extension_resample" in r:
            u1 = r["extension_resample"].get("cai", {})
            for op in ("mean_blend", "mild_resampling"):
                for key in ("H1_top1", "H3_top1", "H3_logprob", "H5_top1"):
                    if op in u1 and key in u1[op]:
                        d = u1[op][key]
                        m[f"extension_resample_{op}_{key}"] = {
                            "cai": d["cai"], "ci": d["ci"],
                            "pass": d["excl_zero"] and d["cai"] > 0}

        # domain_mean_erasure
        if "domain_mean_erasure" in r:
            u2 = r["domain_mean_erasure"].get("cai", {})
            for op in ("direction_erasure", "mean_blend_ref"):
                for key in ("H1_top1", "H3_top1", "H3_logprob"):
                    if op in u2 and key in u2[op]:
                        d = u2[op][key]
                        m[f"domain_mean_erasure_{op}_{key}"] = {
                            "cai": d["cai"], "ci": d["ci"],
                            "pass": d["excl_zero"] and d["cai"] > 0}

        # perplexity_control
        if "perplexity_control" in r:
            u3 = r["perplexity_control"].get("cai", {})
            for key in ("H3_top1", "H3_logprob"):
                if key in u3:
                    d = u3[key]
                    m[f"perplexity_control_{key}"] = {
                        "cai": d["cai"], "ci": d["ci"],
                        "pass": d["excl_zero"] and d["cai"] > 0}

        # target_type_decomposition
        if "target_type_decomposition" in r:
            u4 = r["target_type_decomposition"]
            for ttype in ("content", "num", "punct", "ws", "func"):
                if ttype in u4 and "H3" in u4[ttype]:
                    d = u4[ttype]["H3"]
                    m[f"target_type_decomposition_{ttype}_H3"] = {
                        "cai": d["cai"], "ci": d["ci"],
                        "pass": d["excl_zero"] and d["cai"] > 0}

        # horizon_curve
        if "horizon_curve" in r:
            u5 = r["horizon_curve"]
            for op in ("mean_blend", "mild_resampling"):
                if op in u5 and "top1" in u5[op]:
                    for hk in ("H1", "H2", "H3", "H4", "H5"):
                        if hk in u5[op]["top1"]:
                            d = u5[op]["top1"][hk]
                            m[f"horizon_curve_{op}_top1_{hk}"] = {
                                "cai": d["cai"], "ci": d["ci"],
                                "pass": d["excl_zero"] and d["cai"] > 0}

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
            summary["verdicts"][test] = f"{passes}/{total}"

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--tasks", type=str, default="domain_mean_erasure,perplexity_control,target_type_decomposition,horizon_curve")
    parser.add_argument("--n-seqs", type=int, default=350)
    parser.add_argument("--include-extension", action="store_true",
                        help="Run extension-resample checks on extension models")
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
        print("H=3 target-type decomposition")
        print(f"Tasks: {tasks}")
        print(f"N sequences: {args.n_seqs}")

        all_results = []

        # Primary models: domain_mean_erasure-horizon_curve
        primary_tasks = [p for p in tasks if p != "extension_resample"]
        if primary_tasks:
            models = PRIMARY_MODELS[:]
            if args.model:
                models = [m for m in models if args.model.lower() in m.lower()]
            for model_id in models:
                r = run_model(model_id, args.n_seqs, primary_tasks)
                all_results.append(r)

        # Extension models: extension_resample
        if "extension_resample" in tasks or args.include_extension:
            ext_tasks = ["extension_resample"]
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
        print("TARGET-TYPE DECOMPOSITION VERDICT TABLE")
        print(f"{'='*70}")
        for test, verdict in sorted(summary.get("verdicts", {}).items()):
            print(f"  {test}: {verdict}")

        return all_results
    finally:
        _release_lock(run_lock)


if __name__ == "__main__":
    main()
