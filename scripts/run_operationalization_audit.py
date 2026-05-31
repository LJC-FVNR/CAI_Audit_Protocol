"""Run the token-type by operationalization audit and patching checks.

The main audit compares the H=3 mean-blend whitespace/content cells with the H=1 mild-resample whitespace/content cells using per-sequence bootstrap resampling.
"""

import sys
import json
import gc
import os
import fcntl
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional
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

OUTPUT_DIR = ROOT / "results" / "raw" / "operationalization_audit"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

N_BOOT_FAST = 2000
MAX_SEQ_LEN = 256
MEMORY_CLEAR_EVERY = 20
LOCK_PATH = OUTPUT_DIR / ".run.lock"

MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "google/gemma-2-2b-it",
]


# ── Utilities ────────────────────────────────────────────────────────────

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
        raise RuntimeError("Another run_z run is active.")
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


def _boot_ci(values, n_boot=N_BOOT_FAST, rng=None):
    if rng is None:
        rng = np.random.default_rng(42)
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    boot = np.array([np.mean(rng.choice(arr, len(arr))) for _ in range(n_boot)])
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def _cai_from_arrays(cr, cn, er, en, lr, ln, rng=None):
    """CAI from per-sequence arrays with proper bootstrap."""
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


def _status(d):
    if d is None or d.get("cai") is None:
        return "INSUF"
    if d.get("pass"):
        return "PASS"
    if d.get("neg"):
        return "NEG"
    return "NS"


# ── Hidden-state collection for patching ─────────────────────────────────

def _collect_layer_hidden(model, tokenizer, adapter, text, device,
                          target_layers, max_length=MAX_SEQ_LEN):
    """Collect hidden states at target layers for a single sequence."""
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


class ResamplingWithLogitLensAblator:
    """Mild resampling on target layers + logit-lens collection at ALL layers."""

    def __init__(self, model, adapter, target_layers, replacement_states,
                 alpha=ALPHA):
        self.hooks = []
        self.target_layers = set(target_layers)
        self.replacement_states = replacement_states
        self.alpha = alpha
        base = adapter.get_base_model(model)
        self.layers = adapter.get_layers(base)
        self.collected_states = {}  # layer_idx -> hidden state

    def register(self):
        for l_idx, layer in enumerate(self.layers):
            repl = self.replacement_states.get(l_idx)
            is_target = l_idx in self.target_layers and repl is not None

            def _make_hook(layer_idx, replacement, do_perturb, a):
                def fn(module, inp, out):
                    if isinstance(out, tuple):
                        h = out[0]
                    else:
                        h = out
                    if do_perturb:
                        slen = min(h.shape[1], replacement.shape[0])
                        h = h.clone()
                        h[0, :slen] = (a * replacement[:slen].to(h.device, h.dtype)
                                       + (1 - a) * h[0, :slen])
                    self.collected_states[layer_idx] = h.detach()
                    if isinstance(out, tuple):
                        return (h,) + out[1:]
                    return h
                return fn
            self.hooks.append(layer.register_forward_hook(
                _make_hook(l_idx, repl, is_target, self.alpha)))

    def clear(self):
        self.collected_states.clear()

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        self.collected_states.clear()


# ── logit_lens_mediation: Causal Logit-Lens Mediation ──────────────────────────────────────

def run_logit_lens_mediation(model_id, n_seqs=200):
    """Causal logit-lens mediation: perturb early band with mild resampling,
    then at each layer measure logit-lens H1 accuracy. Compare to baseline."""

    short = model_id.split("/")[-1]
    print(f"\n{'='*70}")
    print(f"logit_lens_mediation: {short} — Causal logit-lens mediation")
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
    early_layers = bands["early"]

    # Get lm_head and final norm
    lm_head = model.lm_head
    final_norm = None
    for attr in ("model.norm", "model.final_layernorm", "transformer.ln_f"):
        try:
            obj = model
            for part in attr.split("."):
                obj = getattr(obj, part)
            final_norm = obj
            break
        except AttributeError:
            continue

    # Load data
    gsm8k_raw = load_gsm8k(tokenizer, n=500)
    wiki_raw = load_wikitext(tokenizer, n=500)
    gsm8k_seqs, wiki_seqs = length_match(gsm8k_raw, wiki_raw, target=n_seqs)
    r_texts = [s["text"] for s in gsm8k_seqs]
    n_texts = [s["text"] for s in wiki_seqs]
    n_use = min(len(r_texts), len(n_texts))
    r_texts, n_texts = r_texts[:n_use], n_texts[:n_use]
    print(f"  Layers: {n_layers}, early band: {bands['early']}, seqs/side: {n_use}")

    rng_rs = np.random.RandomState(42)
    derange = _sample_derangement(n_use, rng_rs)

    results = {"model": model_id, "n_layers": n_layers, "n_seqs": n_use,
               "early_band": bands["early"]}

    for domain, texts, repl_texts, label in [
        ("R", r_texts, r_texts, "reasoning"),
        ("N", n_texts, n_texts, "nonreasoning"),
    ]:
        print(f"\n  --- {label} ---")

        # Baseline logit-lens (no perturbation)
        baseline_correct = defaultdict(lambda: {"overall": 0, "content": 0,
                                                 "ws": 0, "total": 0,
                                                 "content_total": 0, "ws_total": 0})
        # Perturbed logit-lens (mild resampling on early band)
        perturbed_correct = defaultdict(lambda: {"overall": 0, "content": 0,
                                                  "ws": 0, "total": 0,
                                                  "content_total": 0, "ws_total": 0})

        for pass_name, do_perturb in [("baseline", False), ("perturbed", True)]:
            accum = perturbed_correct if do_perturb else baseline_correct
            print(f"    {pass_name} pass...")

            for seq_idx, text in enumerate(texts):
                repl_text = repl_texts[derange[seq_idx]]

                if do_perturb:
                    repl_states = _collect_layer_hidden(
                        model, tokenizer, adapter, repl_text, device, early_layers)
                    ablator = ResamplingWithLogitLensAblator(
                        model, adapter, early_layers, repl_states, alpha=ALPHA)
                else:
                    ablator = ResamplingWithLogitLensAblator(
                        model, adapter, early_layers, {}, alpha=ALPHA)

                ablator.register()
                ablator.clear()
                try:
                    input_ids = _tokenize(tokenizer, text, device)
                    T = input_ids.shape[1]
                    if T < 2:
                        continue

                    with torch.inference_mode():
                        model(input_ids)

                    ids_cpu = input_ids[0].cpu()
                    targets_h1 = ids_cpu[1:]

                    for l_idx in range(n_layers):
                        h = ablator.collected_states.get(l_idx)
                        if h is None:
                            continue
                        h_seq = h[0][:T - 1]

                        with torch.inference_mode():
                            h_normed = final_norm(h_seq) if final_norm else h_seq
                            logits_l = lm_head(h_normed)

                        preds = logits_l.argmax(dim=-1).cpu()
                        correct = (preds == targets_h1)

                        accum[l_idx]["overall"] += int(correct.sum().item())
                        accum[l_idx]["total"] += int(len(targets_h1))

                        for pos in range(len(targets_h1)):
                            tid = int(targets_h1[pos])
                            ttype = token_type_map.get(tid, "content_word")
                            if ttype == "content_word":
                                accum[l_idx]["content"] += int(correct[pos].item())
                                accum[l_idx]["content_total"] += 1
                            elif ttype == "whitespace":
                                accum[l_idx]["ws"] += int(correct[pos].item())
                                accum[l_idx]["ws_total"] += 1

                        del logits_l, h_normed, h_seq

                    ablator.clear()
                    del input_ids
                    if do_perturb:
                        del repl_states
                    _maybe_clear(device, seq_idx + 1)
                    if (seq_idx + 1) % 50 == 0:
                        print(f"      {seq_idx + 1}/{n_use}", file=sys.stderr)
                finally:
                    ablator.remove()

        # Store per-layer results
        domain_results = {}
        for l_idx in range(n_layers):
            bl = baseline_correct[l_idx]
            pt = perturbed_correct[l_idx]
            bl_acc = bl["overall"] / max(bl["total"], 1)
            pt_acc = pt["overall"] / max(pt["total"], 1)
            bl_cont = bl["content"] / max(bl["content_total"], 1)
            pt_cont = pt["content"] / max(pt["content_total"], 1)
            bl_ws = bl["ws"] / max(bl["ws_total"], 1)
            pt_ws = pt["ws"] / max(pt["ws_total"], 1)
            domain_results[str(l_idx)] = {
                "baseline_overall": round(bl_acc, 6),
                "perturbed_overall": round(pt_acc, 6),
                "delta_overall": round(pt_acc - bl_acc, 6),
                "baseline_content": round(bl_cont, 6),
                "perturbed_content": round(pt_cont, 6),
                "delta_content": round(pt_cont - bl_cont, 6),
                "baseline_ws": round(bl_ws, 6),
                "perturbed_ws": round(pt_ws, 6),
                "delta_ws": round(pt_ws - bl_ws, 6),
            }
        results[f"logit_lens_{domain}"] = domain_results

    # Compute mediation summary: per-band averages
    summary = {}
    for band_name, band_layer_list in bands.items():
        for domain in ["R", "N"]:
            key = f"logit_lens_{domain}"
            bl_vals = [results[key][str(l)]["baseline_content"]
                       for l in band_layer_list if str(l) in results[key]]
            pt_vals = [results[key][str(l)]["perturbed_content"]
                       for l in band_layer_list if str(l) in results[key]]
            if bl_vals and pt_vals:
                summary[f"{band_name}_{domain}_baseline_content"] = round(np.mean(bl_vals), 6)
                summary[f"{band_name}_{domain}_perturbed_content"] = round(np.mean(pt_vals), 6)
                summary[f"{band_name}_{domain}_delta_content"] = round(
                    np.mean(pt_vals) - np.mean(bl_vals), 6)

    # Mediation interaction: does perturbation reduce late-layer R more than N?
    late_R_delta = summary.get("late_R_delta_content", 0)
    late_N_delta = summary.get("late_N_delta_content", 0)
    mid_R_delta = summary.get("middle_R_delta_content", 0)
    mid_N_delta = summary.get("middle_N_delta_content", 0)
    mediation_late = late_R_delta - late_N_delta
    mediation_mid = mid_R_delta - mid_N_delta
    summary["mediation_interaction_late"] = round(mediation_late, 6)
    summary["mediation_interaction_mid"] = round(mediation_mid, 6)
    summary["mediation_interpretation"] = (
        "POSITIVE: early perturbation reduces late-layer R content readout MORE than N"
        if mediation_late < -0.001 else
        "NEGATIVE/NULL: no differential mediation"
    )
    results["mediation_summary"] = summary

    print(f"\n  Mediation interaction (late): {mediation_late:.6f}")
    print(f"  Mediation interaction (mid):  {mediation_mid:.6f}")
    print(f"  Interpretation: {summary['mediation_interpretation']}")

    out_path = OUTPUT_DIR / f"{short}_z1_causal_mediation.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved: {out_path}")

    del model, tokenizer
    _clear_mem(device)
    return results


# ── activation_patching: Cross-Domain Activation Patching ─────────────────────────────────

def run_activation_patching(model_id, n_seqs=200):
    """Cross-domain patching: replace R early-band activations with N's,
    and vice versa. Compare H1 accuracy to same-domain resampling."""

    short = model_id.split("/")[-1]
    print(f"\n{'='*70}")
    print(f"activation_patching: {short} — Cross-domain activation patching")
    print(f"{'='*70}")

    loaded = load_model_and_tokenizer(model_id)
    model, tokenizer, device = loaded.model, loaded.tokenizer, loaded.device
    model.eval()
    adapter = resolve_adapter(model)
    token_type_map = _build_token_type_map(tokenizer)

    base = adapter.get_base_model(model)
    layers_list = adapter.get_layers(base)
    n_layers = len(layers_list)
    bands = get_bands(n_layers)
    early_layers = bands["early"]

    # Load data
    gsm8k_raw = load_gsm8k(tokenizer, n=500)
    wiki_raw = load_wikitext(tokenizer, n=500)
    gsm8k_seqs, wiki_seqs = length_match(gsm8k_raw, wiki_raw, target=n_seqs)
    r_texts = [s["text"] for s in gsm8k_seqs]
    n_texts = [s["text"] for s in wiki_seqs]
    n_use = min(len(r_texts), len(n_texts))
    r_texts, n_texts = r_texts[:n_use], n_texts[:n_use]
    print(f"  Layers: {n_layers}, early band: L{early_layers[0]}-{early_layers[-1]}, seqs/side: {n_use}")

    rng_rs = np.random.RandomState(42)
    same_derange = _sample_derangement(n_use, rng_rs)
    # For cross-domain: R uses N's sequences as replacement sources (and vice versa)
    # Use identity mapping since domains are different
    cross_idx = list(range(n_use))

    results = {"model": model_id, "n_layers": n_layers, "n_seqs": n_use,
               "early_band": bands["early"]}

    def _run_patch_pass(texts, repl_texts, repl_idx, band_layers, label):
        """Run mild resampling pass with given replacement texts."""
        print(f"    {label}...")
        per_seq = []
        for seq_idx, text in enumerate(texts):
            repl_text = repl_texts[repl_idx[seq_idx]]
            repl_states = _collect_layer_hidden(
                model, tokenizer, adapter, repl_text, device, band_layers)
            ablator = MildResamplingAblator(
                model, adapter, band_layers, repl_states, alpha=ALPHA)
            ablator.register()
            try:
                input_ids = _tokenize(tokenizer, text, device)
                T = input_ids.shape[1]
                with torch.inference_mode():
                    logits = model(input_ids).logits[0].float()
                ids_cpu = input_ids[0].cpu()

                # H1 metrics
                n_valid = T - 1
                if n_valid > 0:
                    pred = logits[:n_valid]
                    targets = ids_cpu[1:1 + n_valid]
                    top1 = (pred.argmax(dim=-1).cpu() == targets)
                    lp = F.log_softmax(logits[:n_valid], dim=-1)
                    tgt_lp = lp[torch.arange(n_valid), targets].cpu()

                    content_mask = torch.tensor(
                        [token_type_map.get(int(t), "content_word") == "content_word"
                         for t in targets], dtype=torch.bool)
                    ws_mask = torch.tensor(
                        [token_type_map.get(int(t), "content_word") == "whitespace"
                         for t in targets], dtype=torch.bool)

                    per_seq.append({
                        "H1_top1": int(top1.sum().item()),
                        "H1_total": int(n_valid),
                        "H1_logprob_sum": float(tgt_lp.sum().item()),
                        "H1_content_top1": int(top1[content_mask].sum().item()) if content_mask.any() else 0,
                        "H1_content_total": int(content_mask.sum().item()),
                        "H1_ws_top1": int(top1[ws_mask].sum().item()) if ws_mask.any() else 0,
                        "H1_ws_total": int(ws_mask.sum().item()),
                    })
                    del logits, lp
                del input_ids, repl_states
                _maybe_clear(device, seq_idx + 1)
            finally:
                ablator.remove()
            if (seq_idx + 1) % 50 == 0:
                print(f"      {seq_idx + 1}/{n_use}", file=sys.stderr)
        return per_seq

    # Control pass (no perturbation) — need to collect same metrics
    def _run_control(texts, label):
        print(f"    {label}...")
        per_seq = []
        for seq_idx, text in enumerate(texts):
            input_ids = _tokenize(tokenizer, text, device)
            T = input_ids.shape[1]
            with torch.inference_mode():
                logits = model(input_ids).logits[0].float()
            ids_cpu = input_ids[0].cpu()
            n_valid = T - 1
            if n_valid > 0:
                pred = logits[:n_valid]
                targets = ids_cpu[1:1 + n_valid]
                top1 = (pred.argmax(dim=-1).cpu() == targets)
                lp = F.log_softmax(logits[:n_valid], dim=-1)
                tgt_lp = lp[torch.arange(n_valid), targets].cpu()
                content_mask = torch.tensor(
                    [token_type_map.get(int(t), "content_word") == "content_word"
                     for t in targets], dtype=torch.bool)
                ws_mask = torch.tensor(
                    [token_type_map.get(int(t), "content_word") == "whitespace"
                     for t in targets], dtype=torch.bool)
                per_seq.append({
                    "H1_top1": int(top1.sum().item()),
                    "H1_total": int(n_valid),
                    "H1_logprob_sum": float(tgt_lp.sum().item()),
                    "H1_content_top1": int(top1[content_mask].sum().item()) if content_mask.any() else 0,
                    "H1_content_total": int(content_mask.sum().item()),
                    "H1_ws_top1": int(top1[ws_mask].sum().item()) if ws_mask.any() else 0,
                    "H1_ws_total": int(ws_mask.sum().item()),
                })
                del logits, lp
            del input_ids
            _maybe_clear(device, seq_idx + 1)
            if (seq_idx + 1) % 100 == 0:
                print(f"      {seq_idx + 1}/{len(texts)}", file=sys.stderr)
        return per_seq

    # Run all conditions
    ctrl_R = _run_control(r_texts, "Control R")
    ctrl_N = _run_control(n_texts, "Control N")
    same_R = _run_patch_pass(r_texts, r_texts, same_derange, early_layers, "Same-domain resamp R")
    same_N = _run_patch_pass(n_texts, n_texts, same_derange, early_layers, "Same-domain resamp N")
    cross_R = _run_patch_pass(r_texts, n_texts, cross_idx, early_layers, "Cross-domain R←N")
    cross_N = _run_patch_pass(n_texts, r_texts, cross_idx, early_layers, "Cross-domain N←R")

    def _extract(seq_list, key):
        return np.array([s[key] / max(s.get(key.replace("top1", "total")
                         .replace("logprob_sum", "total"), s.get("H1_total", 1)), 1)
                         for s in seq_list], dtype=float)

    def _extract_metric(seq_list, metric):
        vals = []
        for s in seq_list:
            if metric == "top1":
                vals.append(s["H1_top1"] / max(s["H1_total"], 1))
            elif metric == "content_top1":
                ct = s.get("H1_content_total", 0)
                vals.append(s["H1_content_top1"] / max(ct, 1) if ct > 0 else 0.0)
            elif metric == "ws_top1":
                ct = s.get("H1_ws_total", 0)
                vals.append(s["H1_ws_top1"] / max(ct, 1) if ct > 0 else 0.0)
            elif metric == "logprob":
                vals.append(s["H1_logprob_sum"] / max(s["H1_total"], 1))
        return np.array(vals, dtype=float)

    # Compute CAIs for same-domain vs cross-domain
    rng = np.random.default_rng(42)
    z2_results = {}
    for metric in ("top1", "content_top1", "ws_top1", "logprob"):
        cr = _extract_metric(ctrl_R, metric)
        cn = _extract_metric(ctrl_N, metric)

        # Same-domain resampling CAI (early vs late=ctrl as reference)
        sr = _extract_metric(same_R, metric)
        sn = _extract_metric(same_N, metric)
        same_cai_val = float(np.mean(cr - sr) - np.mean(cn - sn))

        # Cross-domain patching CAI
        xr = _extract_metric(cross_R, metric)
        xn = _extract_metric(cross_N, metric)
        cross_cai_val = float(np.mean(cr - xr) - np.mean(cn - xn))

        # Bootstrap CIs for both
        boot_same, boot_cross = [], []
        for _ in range(N_BOOT_FAST):
            ir = rng.integers(0, len(cr), len(cr))
            inn = rng.integers(0, len(cn), len(cn))
            bs = float(np.mean(cr[ir] - sr[ir]) - np.mean(cn[inn] - sn[inn]))
            bx = float(np.mean(cr[ir] - xr[ir]) - np.mean(cn[inn] - xn[inn]))
            boot_same.append(bs)
            boot_cross.append(bx)
        boot_same = np.array(boot_same)
        boot_cross = np.array(boot_cross)

        z2_results[f"H1_{metric}"] = {
            "same_domain": {
                "cai": round(same_cai_val, 6),
                "ci": [round(float(np.percentile(boot_same, 2.5)), 6),
                       round(float(np.percentile(boot_same, 97.5)), 6)],
                "pass": bool(np.percentile(boot_same, 2.5) > 0),
            },
            "cross_domain": {
                "cai": round(cross_cai_val, 6),
                "ci": [round(float(np.percentile(boot_cross, 2.5)), 6),
                       round(float(np.percentile(boot_cross, 97.5)), 6)],
                "pass": bool(np.percentile(boot_cross, 2.5) > 0),
            },
            "cross_minus_same": round(cross_cai_val - same_cai_val, 6),
        }

        s = "PASS" if z2_results[f"H1_{metric}"]["same_domain"]["pass"] else "NS/NEG"
        x = "PASS" if z2_results[f"H1_{metric}"]["cross_domain"]["pass"] else "NS/NEG"
        print(f"  H1 {metric}: same={same_cai_val:+.4f} [{s}], "
              f"cross={cross_cai_val:+.4f} [{x}], "
              f"diff={cross_cai_val - same_cai_val:+.4f}")

    # RAW accuracy means for interpretability
    z2_results["raw_means"] = {
        "ctrl_R_top1": round(float(np.mean(_extract_metric(ctrl_R, "top1"))), 6),
        "ctrl_N_top1": round(float(np.mean(_extract_metric(ctrl_N, "top1"))), 6),
        "same_R_top1": round(float(np.mean(_extract_metric(same_R, "top1"))), 6),
        "same_N_top1": round(float(np.mean(_extract_metric(same_N, "top1"))), 6),
        "cross_R_top1": round(float(np.mean(_extract_metric(cross_R, "top1"))), 6),
        "cross_N_top1": round(float(np.mean(_extract_metric(cross_N, "top1"))), 6),
    }

    results["z2_patching"] = z2_results

    out_path = OUTPUT_DIR / f"{short}_z2_cross_domain_patching.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved: {out_path}")

    del model, tokenizer
    _clear_mem(device)
    return results


# ── dd_bootstrap: Proper Per-Sequence DD Bootstrap ─────────────────────────────────

def run_dd_bootstrap(model_id, n_seqs=200):
    """Run both mean-blend (H3) and mild resampling (H1) on the SAME sequences,
    collecting per-sequence per-token-type data, then compute proper bootstrap
    DD interaction test."""

    short = model_id.split("/")[-1]
    print(f"\n{'='*70}")
    print(f"dd_bootstrap: {short} — Proper per-sequence DD bootstrap")
    print(f"{'='*70}")

    loaded = load_model_and_tokenizer(model_id)
    model, tokenizer, device = loaded.model, loaded.tokenizer, loaded.device
    model.eval()
    adapter = resolve_adapter(model)
    token_type_map = _build_token_type_map(tokenizer)

    base = adapter.get_base_model(model)
    layers_list = adapter.get_layers(base)
    n_layers = len(layers_list)
    bands = get_bands(n_layers)
    early_layers = bands["early"]
    late_layers = bands["late"]

    # Load data
    gsm8k_raw = load_gsm8k(tokenizer, n=500)
    wiki_raw = load_wikitext(tokenizer, n=500)
    gsm8k_seqs, wiki_seqs = length_match(gsm8k_raw, wiki_raw, target=n_seqs)
    r_texts = [s["text"] for s in gsm8k_seqs]
    n_texts = [s["text"] for s in wiki_seqs]
    n_use = min(len(r_texts), len(n_texts))
    r_texts, n_texts = r_texts[:n_use], n_texts[:n_use]
    print(f"  Layers: {n_layers}, seqs/side: {n_use}")

    rng_rs = np.random.RandomState(42)
    derange = _sample_derangement(n_use, rng_rs)

    # Collect position-aware means for mean-blend
    print("  Collecting domain means for mean-blend...")
    pos_means_R, _, ctrl_R_raw = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map, max_horizon=3)
    pos_means_N, _, ctrl_N_raw = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map, max_horizon=3)

    # Mean-blend ablation: early band on R and N
    print("  Mean-blend early on R...")
    mb_early_R = _extended_ablation_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map,
        {"type": "mean_blend", "layers": early_layers,
         "pos_means": pos_means_R, "alpha": ALPHA},
        max_horizon=3)
    print("  Mean-blend early on N...")
    mb_early_N = _extended_ablation_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map,
        {"type": "mean_blend", "layers": early_layers,
         "pos_means": pos_means_N, "alpha": ALPHA},
        max_horizon=3)
    print("  Mean-blend late on R...")
    mb_late_R = _extended_ablation_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map,
        {"type": "mean_blend", "layers": late_layers,
         "pos_means": pos_means_R, "alpha": ALPHA},
        max_horizon=3)
    print("  Mean-blend late on N...")
    mb_late_N = _extended_ablation_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map,
        {"type": "mean_blend", "layers": late_layers,
         "pos_means": pos_means_N, "alpha": ALPHA},
        max_horizon=3)

    # Mild resampling: early band on R and N
    def _mild_resamp_pass(texts, repl_texts, band, label):
        print(f"  {label}...")
        per_seq = []
        for seq_idx, text in enumerate(texts):
            repl_text = repl_texts[derange[seq_idx]]
            repl_states = _collect_layer_hidden(
                model, tokenizer, adapter, repl_text, device, band)
            ablator = MildResamplingAblator(
                model, adapter, band, repl_states, alpha=ALPHA)
            ablator.register()
            try:
                input_ids = _tokenize(tokenizer, text, device)
                T = input_ids.shape[1]
                with torch.inference_mode():
                    logits = model(input_ids).logits[0].float()
                log_probs = F.log_softmax(logits, dim=-1)
                ids_cpu = input_ids[0].cpu()
                seq_result = {"seq_idx": seq_idx, "n_tokens": int(T)}
                for k in [1, 3]:
                    n_valid = T - k
                    if n_valid <= 0:
                        for pfx in ("top1", "logprob_sum", "content_top1",
                                    "content_total", "ws_top1", "ws_total"):
                            seq_result[f"H{k}_{pfx}"] = 0
                        seq_result[f"H{k}_total"] = 0
                        continue
                    pred = logits[:n_valid]
                    targets = ids_cpu[k:k + n_valid]
                    top1 = (pred.argmax(dim=-1).cpu() == targets)
                    tgt_lp = log_probs[:n_valid][torch.arange(n_valid), targets].cpu()
                    seq_result[f"H{k}_top1"] = int(top1.sum().item())
                    seq_result[f"H{k}_total"] = int(n_valid)
                    seq_result[f"H{k}_logprob_sum"] = float(tgt_lp.sum().item())
                    for ttype, short_name in [("content_word", "content"),
                                              ("whitespace", "ws")]:
                        mask = torch.tensor(
                            [token_type_map.get(int(t), "content_word") == ttype
                             for t in targets], dtype=torch.bool)
                        seq_result[f"H{k}_{short_name}_top1"] = (
                            int(top1[mask].sum().item()) if mask.any() else 0)
                        seq_result[f"H{k}_{short_name}_total"] = int(mask.sum().item())
                per_seq.append(seq_result)
                del logits, log_probs, input_ids, repl_states
                _maybe_clear(device, seq_idx + 1)
            finally:
                ablator.remove()
            if (seq_idx + 1) % 50 == 0:
                print(f"    {seq_idx + 1}/{n_use}", file=sys.stderr)
        return per_seq

    rs_early_R = _mild_resamp_pass(r_texts, r_texts, early_layers, "Resamp early R")
    rs_early_N = _mild_resamp_pass(n_texts, n_texts, early_layers, "Resamp early N")
    rs_late_R = _mild_resamp_pass(r_texts, r_texts, late_layers, "Resamp late R")
    rs_late_N = _mild_resamp_pass(n_texts, n_texts, late_layers, "Resamp late N")

    # Compute per-sequence CAI values for each cell of the DD
    def _per_seq_cai(ctrl, early_abl, late_abl, k, metric):
        """Per-sequence CAI: (ctrl - early) - (ctrl - late) = late - early."""
        vals = []
        for c, e, l in zip(ctrl, early_abl, late_abl):
            if metric == "top1":
                ct = c.get(f"H{k}_total", 0)
                if ct == 0:
                    vals.append(0.0)
                    continue
                cv = c[f"H{k}_top1"] / ct
                ev = e[f"H{k}_top1"] / max(e.get(f"H{k}_total", 1), 1)
                lv = l[f"H{k}_top1"] / max(l.get(f"H{k}_total", 1), 1)
            elif metric == "logprob":
                ct = c.get(f"H{k}_total", 0)
                if ct == 0:
                    vals.append(0.0)
                    continue
                cv = c[f"H{k}_logprob_sum"] / ct
                ev = e[f"H{k}_logprob_sum"] / max(e.get(f"H{k}_total", 1), 1)
                lv = l[f"H{k}_logprob_sum"] / max(l.get(f"H{k}_total", 1), 1)
            elif metric in ("content_top1", "ws_top1"):
                cat = metric.replace("_top1", "")
                cat_total_c = c.get(f"H{k}_{cat}_total", 0)
                cat_total_e = e.get(f"H{k}_{cat}_total", 0)
                cat_total_l = l.get(f"H{k}_{cat}_total", 0)
                if cat_total_c == 0:
                    vals.append(0.0)
                    continue
                cv = c.get(f"H{k}_{cat}_top1", 0) / cat_total_c
                ev = e.get(f"H{k}_{cat}_top1", 0) / max(cat_total_e, 1)
                lv = l.get(f"H{k}_{cat}_top1", 0) / max(cat_total_l, 1)
            else:
                vals.append(0.0)
                continue
            vals.append((cv - ev) - (cv - lv))  # = lv - ev
        return np.array(vals, dtype=float)

    # Proper bootstrap DD test
    rng = np.random.default_rng(42)
    dd_results = {}

    # DD cells: mean-blend H3 ws, mean-blend H3 content, resamp H1 ws, resamp H1 content
    for metric_pair_name, cells in [
        ("DD_ws_content", [
            ("mb_H3_ws", ctrl_R_raw, ctrl_N_raw, mb_early_R, mb_early_N, mb_late_R, mb_late_N, 3, "ws_top1"),
            ("mb_H3_content", ctrl_R_raw, ctrl_N_raw, mb_early_R, mb_early_N, mb_late_R, mb_late_N, 3, "content_top1"),
            ("rs_H1_ws", ctrl_R_raw, ctrl_N_raw, rs_early_R, rs_early_N, rs_late_R, rs_late_N, 1, "ws_top1"),
            ("rs_H1_content", ctrl_R_raw, ctrl_N_raw, rs_early_R, rs_early_N, rs_late_R, rs_late_N, 1, "content_top1"),
        ]),
    ]:
        cai_values = {}
        per_seq_r = {}
        per_seq_n = {}
        for name, ctrl_r, ctrl_n, early_r, early_n, late_r, late_n, k, metric in cells:
            # Compute per-sequence domain-level damage
            r_vals = _per_seq_cai(ctrl_r, early_r, late_r, k, metric)
            n_vals = _per_seq_cai(ctrl_n, early_n, late_n, k, metric)
            cai_val = float(np.mean(r_vals) - np.mean(n_vals))
            per_seq_r[name] = r_vals
            per_seq_n[name] = n_vals
            cai_values[name] = cai_val
            print(f"  {name}: CAI = {cai_val:+.6f}")

        # Interaction I = (mb_H3_ws - mb_H3_content) - (rs_H1_ws - rs_H1_content)
        obs_I = ((cai_values["mb_H3_ws"] - cai_values["mb_H3_content"])
                 - (cai_values["rs_H1_ws"] - cai_values["rs_H1_content"]))

        # Proper bootstrap: resample sequences, recompute all 4 CAIs, compute I
        boot_I = []
        nr = min(len(per_seq_r["mb_H3_ws"]), len(per_seq_r["mb_H3_content"]),
                 len(per_seq_r["rs_H1_ws"]), len(per_seq_r["rs_H1_content"]))
        nn = min(len(per_seq_n["mb_H3_ws"]), len(per_seq_n["mb_H3_content"]),
                 len(per_seq_n["rs_H1_ws"]), len(per_seq_n["rs_H1_content"]))

        for _ in range(N_BOOT_FAST):
            ir = rng.integers(0, nr, nr)
            inn = rng.integers(0, nn, nn)
            cais_boot = {}
            for name in ["mb_H3_ws", "mb_H3_content", "rs_H1_ws", "rs_H1_content"]:
                r_boot = np.mean(per_seq_r[name][ir])
                n_boot = np.mean(per_seq_n[name][inn])
                cais_boot[name] = r_boot - n_boot
            I_boot = ((cais_boot["mb_H3_ws"] - cais_boot["mb_H3_content"])
                      - (cais_boot["rs_H1_ws"] - cais_boot["rs_H1_content"]))
            boot_I.append(I_boot)

        boot_I = np.array(boot_I)
        p_val = float(np.mean(boot_I <= 0))
        ci_lo = float(np.percentile(boot_I, 2.5))
        ci_hi = float(np.percentile(boot_I, 97.5))

        dd_results[metric_pair_name] = {
            "I_observed": round(obs_I, 6),
            "I_ci": [round(ci_lo, 6), round(ci_hi, 6)],
            "p_value": round(p_val, 6),
            "significant": bool(ci_lo > 0),
            "cells": {k: round(v, 6) for k, v in cai_values.items()},
            "n_R_seqs": int(nr),
            "n_N_seqs": int(nn),
        }
        print(f"\n  DD Interaction I = {obs_I:+.6f}, CI [{ci_lo:.4f}, {ci_hi:.4f}], p = {p_val:.4f}")

    results = {"model": model_id, "n_seqs": n_use, "dd_bootstrap": dd_results}

    out_path = OUTPUT_DIR / f"{short}_z3_dd_bootstrap.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved: {out_path}")

    del model, tokenizer
    _clear_mem(device)
    return results


# ── single_layer_resample: Per-Layer Single-Layer Mild Resampling ───────────────────────────

def run_single_layer_resample(model_id, n_seqs=200):
    """Per-layer mild resampling: perturb each layer individually,
    measure H1 content top-1 CAI. Gives maximum resolution depth profile."""

    short = model_id.split("/")[-1]
    print(f"\n{'='*70}")
    print(f"single_layer_resample: {short} — Per-layer single-layer mild resampling")
    print(f"{'='*70}")

    loaded = load_model_and_tokenizer(model_id)
    model, tokenizer, device = loaded.model, loaded.tokenizer, loaded.device
    model.eval()
    adapter = resolve_adapter(model)
    token_type_map = _build_token_type_map(tokenizer)

    base = adapter.get_base_model(model)
    layers_list = adapter.get_layers(base)
    n_layers = len(layers_list)
    bands = get_bands(n_layers)

    # Load data
    gsm8k_raw = load_gsm8k(tokenizer, n=500)
    wiki_raw = load_wikitext(tokenizer, n=500)
    gsm8k_seqs, wiki_seqs = length_match(gsm8k_raw, wiki_raw, target=n_seqs)
    r_texts = [s["text"] for s in gsm8k_seqs]
    n_texts = [s["text"] for s in wiki_seqs]
    n_use = min(len(r_texts), len(n_texts))
    r_texts, n_texts = r_texts[:n_use], n_texts[:n_use]
    print(f"  Layers: {n_layers}, seqs/side: {n_use}")

    rng_rs = np.random.RandomState(42)
    derange = _sample_derangement(n_use, rng_rs)

    # Control pass: collect baseline H1 per-sequence
    def _control_pass(texts, label):
        per_seq = []
        for seq_idx, text in enumerate(texts):
            input_ids = _tokenize(tokenizer, text, device)
            T = input_ids.shape[1]
            with torch.inference_mode():
                logits = model(input_ids).logits[0].float()
            ids_cpu = input_ids[0].cpu()
            n_valid = T - 1
            content_mask = torch.tensor(
                [token_type_map.get(int(ids_cpu[t + 1]), "content_word") == "content_word"
                 for t in range(n_valid)], dtype=torch.bool) if n_valid > 0 else torch.tensor([], dtype=torch.bool)
            if n_valid > 0:
                targets = ids_cpu[1:1 + n_valid]
                top1 = (logits[:n_valid].argmax(dim=-1).cpu() == targets)
                per_seq.append({
                    "H1_top1": int(top1.sum().item()),
                    "H1_total": int(n_valid),
                    "H1_content_top1": int(top1[content_mask].sum().item()) if content_mask.any() else 0,
                    "H1_content_total": int(content_mask.sum().item()),
                })
            del logits, input_ids
            _maybe_clear(device, seq_idx + 1)
        return per_seq

    print("  Control R...")
    ctrl_R = _control_pass(r_texts, "R")
    print("  Control N...")
    ctrl_N = _control_pass(n_texts, "N")

    results = {"model": model_id, "n_layers": n_layers, "n_seqs": n_use,
               "bands": {k: list(v) for k, v in bands.items()}}
    per_layer = {}

    for layer_idx in range(n_layers):
        target_layers = [layer_idx]
        abl_R, abl_N = [], []

        for domain_texts, repl_texts, abl_list, domain_label in [
            (r_texts, r_texts, abl_R, "R"),
            (n_texts, n_texts, abl_N, "N"),
        ]:
            for seq_idx, text in enumerate(domain_texts):
                repl_text = repl_texts[derange[seq_idx]]
                repl_states = _collect_layer_hidden(
                    model, tokenizer, adapter, repl_text, device, target_layers)
                ablator = MildResamplingAblator(
                    model, adapter, target_layers, repl_states, alpha=ALPHA)
                ablator.register()
                try:
                    input_ids = _tokenize(tokenizer, text, device)
                    T = input_ids.shape[1]
                    with torch.inference_mode():
                        logits = model(input_ids).logits[0].float()
                    ids_cpu = input_ids[0].cpu()
                    n_valid = T - 1
                    if n_valid > 0:
                        targets = ids_cpu[1:1 + n_valid]
                        top1 = (logits[:n_valid].argmax(dim=-1).cpu() == targets)
                        content_mask = torch.tensor(
                            [token_type_map.get(int(t), "content_word") == "content_word"
                             for t in targets], dtype=torch.bool)
                        abl_list.append({
                            "H1_top1": int(top1.sum().item()),
                            "H1_total": int(n_valid),
                            "H1_content_top1": int(top1[content_mask].sum().item()) if content_mask.any() else 0,
                            "H1_content_total": int(content_mask.sum().item()),
                        })
                    del logits, input_ids, repl_states
                    _maybe_clear(device, seq_idx + 1)
                finally:
                    ablator.remove()

        # Compute CAI for this single layer (using ctrl as "late" reference)
        cr = np.array([s["H1_content_top1"] / max(s["H1_content_total"], 1)
                       for s in ctrl_R], dtype=float)
        cn = np.array([s["H1_content_top1"] / max(s["H1_content_total"], 1)
                       for s in ctrl_N], dtype=float)
        er = np.array([s["H1_content_top1"] / max(s["H1_content_total"], 1)
                       for s in abl_R], dtype=float)
        en = np.array([s["H1_content_top1"] / max(s["H1_content_total"], 1)
                       for s in abl_N], dtype=float)

        # Single-layer damage interaction: (ctrl_R - abl_R) - (ctrl_N - abl_N)
        n_min = min(len(cr), len(er))
        cr_t, er_t = cr[:n_min], er[:n_min]
        cn_t, en_t = cn[:n_min], en[:n_min]
        damage_R = float(np.mean(cr_t - er_t))
        damage_N = float(np.mean(cn_t - en_t))
        interaction = damage_R - damage_N

        # Bootstrap
        rng = np.random.default_rng(42)
        boot = []
        for _ in range(1000):
            ir = rng.integers(0, n_min, n_min)
            inn = rng.integers(0, n_min, n_min)
            b = float(np.mean(cr_t[ir] - er_t[ir]) - np.mean(cn_t[inn] - en_t[inn]))
            boot.append(b)
        boot = np.array(boot)

        per_layer[str(layer_idx)] = {
            "H1_content_interaction": round(interaction, 6),
            "ci": [round(float(np.percentile(boot, 2.5)), 6),
                   round(float(np.percentile(boot, 97.5)), 6)],
            "pass": bool(np.percentile(boot, 2.5) > 0),
            "damage_R": round(damage_R, 6),
            "damage_N": round(damage_N, 6),
        }

        status = "PASS" if per_layer[str(layer_idx)]["pass"] else "ns"
        print(f"  L{layer_idx:2d}: interaction={interaction:+.4f} [{status}]"
              f"  damage_R={damage_R:+.4f}  damage_N={damage_N:+.4f}")

    results["per_layer"] = per_layer

    # Summary: which layers pass, peak location
    passing = [int(l) for l, v in per_layer.items() if v["pass"]]
    if passing:
        peak_layer = max(passing, key=lambda l: per_layer[str(l)]["H1_content_interaction"])
        results["summary"] = {
            "n_passing": len(passing),
            "n_total": n_layers,
            "peak_layer": peak_layer,
            "peak_interaction": per_layer[str(peak_layer)]["H1_content_interaction"],
            "passing_layers": passing,
        }
    else:
        results["summary"] = {"n_passing": 0, "n_total": n_layers, "passing_layers": []}

    out_path = OUTPUT_DIR / f"{short}_z4_per_layer.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved: {out_path}")

    del model, tokenizer
    _clear_mem(device)
    return results


# ── Cross-model summary ──────────────────────────────────────────────────

def build_cross_model_summary():
    """Build cross-model summary from individual model results."""
    summary = {"task_set": "operationalization_audit", "models": {}}

    for pat in OUTPUT_DIR.glob("*_z1_*.json"):
        with open(pat) as f:
            d = json.load(f)
        model = d["model"]
        med = d.get("mediation_summary", {})
        summary["models"].setdefault(model, {})["z1_mediation"] = {
            "late_interaction": med.get("mediation_interaction_late"),
            "mid_interaction": med.get("mediation_interaction_mid"),
            "interpretation": med.get("mediation_interpretation"),
        }

    for pat in OUTPUT_DIR.glob("*_z2_*.json"):
        with open(pat) as f:
            d = json.load(f)
        model = d["model"]
        z2 = d.get("z2_patching", {})
        summary["models"].setdefault(model, {})["z2_patching"] = {
            metric: {
                "same_cai": z2[metric]["same_domain"]["cai"],
                "cross_cai": z2[metric]["cross_domain"]["cai"],
                "diff": z2[metric]["cross_minus_same"],
            }
            for metric in z2 if metric != "raw_means"
        }

    for pat in OUTPUT_DIR.glob("*_z3_*.json"):
        with open(pat) as f:
            d = json.load(f)
        model = d["model"]
        dd = d.get("dd_bootstrap", {})
        summary["models"].setdefault(model, {})["z3_dd"] = {
            k: {"I": v["I_observed"], "p": v["p_value"], "sig": v["significant"]}
            for k, v in dd.items()
        }

    for pat in OUTPUT_DIR.glob("*_z4_*.json"):
        with open(pat) as f:
            d = json.load(f)
        model = d["model"]
        summ = d.get("summary", {})
        summary["models"].setdefault(model, {})["z4_per_layer"] = summ

    out_path = OUTPUT_DIR / "cross_model_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nCross-model summary saved: {out_path}")
    return summary


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="logit_lens_mediation,activation_patching,dd_bootstrap,single_layer_resample",
                        help="Comma-separated tasks to run")
    parser.add_argument("--n-seqs", type=int, default=200,
                        help="Sequences per side")
    parser.add_argument("--models", default=None,
                        help="Comma-separated model filter")
    args = parser.parse_args()

    tasks = [p.strip() for p in args.tasks.split(",") if p.strip()]
    models = MODELS
    if args.models:
        filt = [m.strip() for m in args.models.split(",")]
        models = [m for m in MODELS if any(f in m for f in filt)]

    lock = None
    try:
        lock = _acquire_lock()

        for model_id in models:
            if "logit_lens_mediation" in tasks:
                run_logit_lens_mediation(model_id, n_seqs=args.n_seqs)
            if "activation_patching" in tasks:
                run_activation_patching(model_id, n_seqs=args.n_seqs)
            if "dd_bootstrap" in tasks:
                run_dd_bootstrap(model_id, n_seqs=args.n_seqs)
            if "single_layer_resample" in tasks:
                run_single_layer_resample(model_id, n_seqs=args.n_seqs)

        build_cross_model_summary()
    finally:
        _release_lock(lock)


if __name__ == "__main__":
    main()
