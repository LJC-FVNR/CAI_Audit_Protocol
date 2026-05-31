"""Run control and robustness checks for the whitespace-confound audit.

The checks include easy/hard GSM8K splits, shuffled-rationale controls, base-checkpoint reproduction, and operator sanity checks used by the paper.
"""

import sys
import json
import re
import gc
import os
import fcntl
import argparse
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
from base_cai_runner import (
    _build_token_type_map, load_gsm8k, load_wikitext, length_match,
    _extended_control_pass, _extended_ablation_pass,
    _seq_metric, compute_cai_extended, get_bands, ALPHA, MAX_HORIZON,
    N_BOOT, N_PERM, RNG,
)

OUTPUT_DIR = ROOT / "results" / "raw" / "controls"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

PRIMARY_MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "google/gemma-2-2b-it",
]

BASE_MODELS = [
    ("Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct"),
    ("google/gemma-2-2b", "google/gemma-2-2b-it"),
    ("allenai/OLMo-2-1124-7B", "allenai/OLMo-2-1124-7B-Instruct"),
]

EXTENSION_MODELS = [
    "allenai/OLMo-2-1124-7B-Instruct",
]

N_BOOT_FAST = 1000  # faster bootstrap for null distribution
N_RANDOM_BANDS = 30
MAX_SEQ_LEN = 256
MEMORY_CLEAR_EVERY = 25
LOCK_PATH = OUTPUT_DIR / ".run_controls.lock"


def _clear_device_memory(device):
    """Release Python and CUDA allocator state after heavy passes."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _maybe_clear_device_memory(device, step, every=MEMORY_CLEAR_EVERY):
    if step % every == 0:
        _clear_device_memory(device)


def _tokenize_text(tokenizer, text, device, max_length=MAX_SEQ_LEN):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    return inputs["input_ids"].to(device)


def _sample_derangement(n, rng):
    """Sample a permutation with no fixed points."""
    if n < 2:
        raise ValueError("Need at least two sequences for resampling.")

    order = np.arange(n)
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == order):
            return perm.tolist()


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def _register_mean_blend_hooks(model, adapter, device, ablation_config):
    """Register temporary mean-blend hooks and return the hook handles."""
    if not ablation_config:
        return []

    base = adapter.get_base_model(model)
    layers = adapter.get_layers(base)
    hooks = []
    abl_layers = ablation_config["layers"]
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
                slen = out.shape[1]
                m = pos_mean[:slen].to(out.dtype).unsqueeze(0).expand_as(out)
                return a * m + (1 - a) * out

            return fn

        hooks.append(layers[l_idx].register_forward_hook(_make_hook(pm, alpha)))

    return hooks


def _acquire_run_lock():
    """Prevent multiple heavyweight control jobs from overlapping by default."""
    lock_handle = open(LOCK_PATH, "w")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_handle.close()
        raise RuntimeError(
            "Another run_controls.py run is already active. "
            "Wait for it to finish or rerun with --allow-concurrent "
            "(unsafe on a single-GPU host)."
        )

    lock_handle.write(f"pid={os.getpid()}\n")
    lock_handle.flush()
    return lock_handle


def _release_run_lock(lock_handle):
    if lock_handle is None:
        return
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
    finally:
        lock_handle.close()


def _load_primary_results_from_disk():
    results = []
    for path in sorted(OUTPUT_DIR.glob("*_results.json")):
        try:
            results.append(_load_json(path))
        except (json.JSONDecodeError, OSError):
            continue
    return results


def _base_result_path(short_base):
    return OUTPUT_DIR / f"base_vs_instruct_{short_base}.json"


def _load_base_results_from_disk():
    results = []
    for path in sorted(OUTPUT_DIR.glob("base_vs_instruct_*.json")):
        try:
            results.append(_load_json(path))
        except (json.JSONDecodeError, OSError):
            continue
    return results


# ── reasoning_intensity: Reasoning intensity gradient ─────────────────────────────────────

def count_reasoning_steps(raw_answer: str) -> int:
    """Count reasoning steps in a GSM8K solution by sentence splitting."""
    clean = re.sub(r'<<.*?>>', '', raw_answer)
    # Remove final answer marker
    clean = re.sub(r'####.*', '', clean).strip()
    # Split by sentence boundaries
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+', clean)
                 if s.strip() and len(s.strip()) > 5]
    return max(len(sentences), 1)


def split_gsm8k_by_difficulty(gsm8k_seqs, tokenizer, n_per_group=120):
    """Split GSM8K into easy (few steps) and hard (many steps) groups."""
    for s in gsm8k_seqs:
        s["n_steps"] = count_reasoning_steps(s.get("raw_answer", ""))

    sorted_seqs = sorted(gsm8k_seqs, key=lambda x: x["n_steps"])
    n = len(sorted_seqs)

    # Tertile split
    t1 = n // 3
    t2 = 2 * n // 3
    easy = sorted_seqs[:t1]
    hard = sorted_seqs[t2:]

    # Trim to same size
    n_use = min(len(easy), len(hard), n_per_group)
    easy = easy[:n_use]
    hard = hard[:n_use]

    easy_steps = [s["n_steps"] for s in easy]
    hard_steps = [s["n_steps"] for s in hard]

    print(f"    Easy: n={len(easy)}, steps range [{min(easy_steps)}, {max(easy_steps)}], "
          f"mean={np.mean(easy_steps):.1f}")
    print(f"    Hard: n={len(hard)}, steps range [{min(hard_steps)}, {max(hard_steps)}], "
          f"mean={np.mean(hard_steps):.1f}")

    return easy, hard


def run_reasoning_intensity(model, tokenizer, adapter, device,
                               token_type_map, gsm8k_raw, wiki_raw,
                               n_layers, bands):
    """reasoning_intensity: Compare CAI on easy vs hard GSM8K problems."""
    print(f"\n  ── reasoning_intensity: Reasoning intensity gradient ──")

    easy, hard = split_gsm8k_by_difficulty(gsm8k_raw, tokenizer, n_per_group=150)

    # Length-match each group against wiki
    easy_m, wiki_e = length_match(easy, wiki_raw, target=min(len(easy), 140))
    hard_m, wiki_h = length_match(hard, wiki_raw, target=min(len(hard), 140))

    easy_texts = [s["text"] for s in easy_m]
    hard_texts = [s["text"] for s in hard_m]
    wiki_e_texts = [s["text"] for s in wiki_e]
    wiki_h_texts = [s["text"] for s in wiki_h]
    print(f"    Matched: {len(easy_texts)} easy, {len(hard_texts)} hard")

    results = {}

    for label, r_texts, n_texts in [("easy", easy_texts, wiki_e_texts),
                                     ("hard", hard_texts, wiki_h_texts)]:
        print(f"\n    {label.upper()} group:")
        print(f"      Control pass (reasoning)...")
        r_means, r_stds, ctrl_r = _extended_control_pass(
            model, tokenizer, adapter, r_texts, device, token_type_map)
        print(f"      Control pass (non-reasoning)...")
        n_means, n_stds, ctrl_n = _extended_control_pass(
            model, tokenizer, adapter, n_texts, device, token_type_map)

        # Early ablation
        early_cfg_r = {"type": "mean_blend", "layers": bands["early"],
                       "pos_means": r_means, "alpha": ALPHA}
        early_cfg_n = {"type": "mean_blend", "layers": bands["early"],
                       "pos_means": n_means, "alpha": ALPHA}
        late_cfg_r = {"type": "mean_blend", "layers": bands["late"],
                      "pos_means": r_means, "alpha": ALPHA}
        late_cfg_n = {"type": "mean_blend", "layers": bands["late"],
                      "pos_means": n_means, "alpha": ALPHA}

        print(f"      Early ablation (R)...")
        early_r = _extended_ablation_pass(
            model, tokenizer, adapter, r_texts, device,
            token_type_map, early_cfg_r)
        print(f"      Early ablation (N)...")
        early_n = _extended_ablation_pass(
            model, tokenizer, adapter, n_texts, device,
            token_type_map, early_cfg_n)
        print(f"      Late ablation (R)...")
        late_r = _extended_ablation_pass(
            model, tokenizer, adapter, r_texts, device,
            token_type_map, late_cfg_r)
        print(f"      Late ablation (N)...")
        late_n = _extended_ablation_pass(
            model, tokenizer, adapter, n_texts, device,
            token_type_map, late_cfg_n)

        cai = compute_cai_extended(ctrl_r, ctrl_n, early_r, early_n,
                                   late_r, late_n,
                                   metrics=("top1", "logprob"),
                                   horizons=(1, 3, 5))
        results[label] = {
            "n_reasoning": len(r_texts),
            "n_nonreasoning": len(n_texts),
            "cai": cai,
            "mean_steps": float(np.mean([s["n_steps"] for s in
                                         (easy_m if label == "easy" else hard_m)])),
        }

        for key in ("H3_top1", "H3_logprob", "H5_top1"):
            d = cai[key]
            sign = "+" if d["cai"] > 0 else ""
            status = "PASS" if d["excl_zero"] and d["cai"] > 0 else \
                     "NEG" if d["excl_zero"] and d["cai"] < 0 else "NS"
            print(f"      {key}: CAI={sign}{d['cai']:.5f} "
                  f"[{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] → {status}")

    # Compute easy-hard difference
    for metric in ("H3_top1", "H3_logprob"):
        e_cai = results["easy"]["cai"][metric]["cai"]
        h_cai = results["hard"]["cai"][metric]["cai"]
        diff = h_cai - e_cai
        # Bootstrap the difference
        boot_diff = []
        for _ in range(N_BOOT):
            # Resample from each group independently
            e_boot = RNG.normal(e_cai, abs(results["easy"]["cai"][metric]["ci"][1] -
                                           results["easy"]["cai"][metric]["ci"][0]) / 3.92)
            h_boot = RNG.normal(h_cai, abs(results["hard"]["cai"][metric]["ci"][1] -
                                           results["hard"]["cai"][metric]["ci"][0]) / 3.92)
            boot_diff.append(h_boot - e_boot)
        boot_diff = np.array(boot_diff)
        lo, hi = float(np.percentile(boot_diff, 2.5)), float(np.percentile(boot_diff, 97.5))
        results[f"hard_minus_easy_{metric}"] = {
            "diff": float(diff), "ci": [lo, hi],
            "hard_larger": bool(lo > 0),
            "easy_larger": bool(hi < 0),
        }
        sign = "+" if diff > 0 else ""
        verdict = "HARD>EASY" if lo > 0 else "EASY>HARD" if hi < 0 else "NO_DIFF"
        print(f"\n    Hard−Easy {metric}: {sign}{diff:.5f} [{lo:.5f}, {hi:.5f}] → {verdict}")

    return results


# ── cross_domain_mean: Cross-domain mean ablation ────────────────────────────────────────

def run_cross_domain_mean(model, tokenizer, adapter, device,
                             token_type_map, gsm8k_texts, wiki_texts,
                             n_layers, bands):
    """cross_domain_mean: Ablate GSM8K using Wiki means and vice versa."""
    print(f"\n  ── cross_domain_mean: Cross-domain mean ablation ──")

    # Collect means from both domains
    print(f"    Control pass (GSM8K) for means...")
    r_means, r_stds, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, gsm8k_texts, device, token_type_map)
    print(f"    Control pass (Wiki) for means...")
    n_means, n_stds, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, wiki_texts, device, token_type_map)

    results = {}

    # Cross-domain: ablate GSM8K with Wiki means and Wiki with GSM8K means
    for xdomain_label, r_abl_means, n_abl_means in [
        ("cross", n_means, r_means),   # GSM8K ablated with Wiki means, Wiki with GSM8K means
        ("same", r_means, n_means),     # Standard: each domain's own means (baseline)
    ]:
        print(f"\n    {xdomain_label}-domain means:")
        early_cfg_r = {"type": "mean_blend", "layers": bands["early"],
                       "pos_means": r_abl_means, "alpha": ALPHA}
        early_cfg_n = {"type": "mean_blend", "layers": bands["early"],
                       "pos_means": n_abl_means, "alpha": ALPHA}
        late_cfg_r = {"type": "mean_blend", "layers": bands["late"],
                      "pos_means": r_abl_means, "alpha": ALPHA}
        late_cfg_n = {"type": "mean_blend", "layers": bands["late"],
                      "pos_means": n_abl_means, "alpha": ALPHA}

        print(f"      Early(R)...")
        early_r = _extended_ablation_pass(
            model, tokenizer, adapter, gsm8k_texts, device,
            token_type_map, early_cfg_r)
        print(f"      Early(N)...")
        early_n = _extended_ablation_pass(
            model, tokenizer, adapter, wiki_texts, device,
            token_type_map, early_cfg_n)
        print(f"      Late(R)...")
        late_r = _extended_ablation_pass(
            model, tokenizer, adapter, gsm8k_texts, device,
            token_type_map, late_cfg_r)
        print(f"      Late(N)...")
        late_n = _extended_ablation_pass(
            model, tokenizer, adapter, wiki_texts, device,
            token_type_map, late_cfg_n)

        cai = compute_cai_extended(ctrl_r, ctrl_n, early_r, early_n,
                                   late_r, late_n,
                                   metrics=("top1", "logprob"),
                                   horizons=(1, 3, 5))
        results[xdomain_label] = cai

        for key in ("H3_top1", "H3_logprob"):
            d = cai[key]
            sign = "+" if d["cai"] > 0 else ""
            status = "PASS" if d["excl_zero"] and d["cai"] > 0 else \
                     "NEG" if d["excl_zero"] and d["cai"] < 0 else "NS"
            print(f"      {key}: CAI={sign}{d['cai']:.5f} "
                  f"[{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] → {status}")

    # Compare cross vs same
    for metric in ("H3_top1", "H3_logprob"):
        cross_cai = results["cross"][metric]["cai"]
        same_cai = results["same"][metric]["cai"]
        print(f"\n    {metric}: same-domain={same_cai:.5f}, "
              f"cross-domain={cross_cai:.5f}, "
              f"ratio={cross_cai/same_cai:.2f}" if same_cai != 0 else "")

    return results


# ── random_band_null: Random band null distribution ─────────────────────────────────────

def run_random_band_null_control(model, tokenizer, adapter, device,
                            token_type_map, gsm8k_texts, wiki_texts,
                            n_layers, bands, n_random=N_RANDOM_BANDS):
    """random_band_null: Null distribution of CAI from random contiguous bands."""
    print(f"\n  ── random_band_null: Random band null distribution ({n_random} bands) ──")

    early_size = len(bands["early"])
    print(f"    Band size: {early_size} layers, total layers: {n_layers}")

    # Use subset for speed
    n_sub = min(200, len(gsm8k_texts))
    gsm8k_sub = gsm8k_texts[:n_sub]
    wiki_sub = wiki_texts[:n_sub]

    # Control pass on subset
    print(f"    Control pass (GSM8K, n={n_sub})...")
    r_means, r_stds, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, gsm8k_sub, device, token_type_map)
    print(f"    Control pass (Wiki, n={n_sub})...")
    n_means, n_stds, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, wiki_sub, device, token_type_map)

    # Late band reference (fixed)
    print(f"    Late band ablation (reference)...")
    late_cfg_r = {"type": "mean_blend", "layers": bands["late"],
                  "pos_means": r_means, "alpha": ALPHA}
    late_cfg_n = {"type": "mean_blend", "layers": bands["late"],
                  "pos_means": n_means, "alpha": ALPHA}
    late_r = _extended_ablation_pass(
        model, tokenizer, adapter, gsm8k_sub, device,
        token_type_map, late_cfg_r, max_horizon=5)
    late_n = _extended_ablation_pass(
        model, tokenizer, adapter, wiki_sub, device,
        token_type_map, late_cfg_n, max_horizon=5)

    # Generate random bands
    rng_band = np.random.RandomState(42)
    all_starts = list(range(0, n_layers - early_size + 1))
    # Always include the actual early band start for reference
    early_start = bands["early"][0]
    random_starts = rng_band.choice(all_starts, size=min(n_random, len(all_starts)),
                                     replace=False).tolist()
    if early_start not in random_starts:
        random_starts.append(early_start)

    null_cais = {"H3_top1": [], "H3_logprob": [], "H5_top1": []}
    early_cais = {}

    for i, start in enumerate(sorted(random_starts)):
        band_layers = list(range(start, start + early_size))
        tag = f"L{start}-{start + early_size - 1}"
        is_early = (start == early_start)
        prefix = "EARLY" if is_early else f"rand-{i}"

        print(f"    [{i+1}/{len(random_starts)}] Band {tag} ({prefix})...")
        cfg_r = {"type": "mean_blend", "layers": band_layers,
                 "pos_means": r_means, "alpha": ALPHA}
        cfg_n = {"type": "mean_blend", "layers": band_layers,
                 "pos_means": n_means, "alpha": ALPHA}
        band_r = _extended_ablation_pass(
            model, tokenizer, adapter, gsm8k_sub, device,
            token_type_map, cfg_r, max_horizon=5)
        band_n = _extended_ablation_pass(
            model, tokenizer, adapter, wiki_sub, device,
            token_type_map, cfg_n, max_horizon=5)

        # Compute CAI using this band as "early" and fixed late band
        for metric in ("top1", "logprob"):
            for k in (3, 5):
                key = f"H{k}_{metric}"
                cr = np.array([_seq_metric(s, k, metric) for s in ctrl_r])
                cn = np.array([_seq_metric(s, k, metric) for s in ctrl_n])
                br = np.array([_seq_metric(s, k, metric) for s in band_r])
                bn = np.array([_seq_metric(s, k, metric) for s in band_n])
                lr = np.array([_seq_metric(s, k, metric) for s in late_r])
                ln = np.array([_seq_metric(s, k, metric) for s in late_n])
                cai = float((np.mean(cr - br) - np.mean(cn - bn))
                            - (np.mean(cr - lr) - np.mean(cn - ln)))

                if is_early:
                    early_cais[key] = cai
                if key in null_cais:
                    null_cais[key].append({"start": start, "cai": cai,
                                           "is_early": is_early, "tag": tag})

    # Compute percentile of early band in null distribution
    results = {}
    for key in ("H3_top1", "H3_logprob", "H5_top1"):
        all_cais = np.array([x["cai"] for x in null_cais[key]])
        early_val = early_cais.get(key, 0)
        pct = float(np.mean(all_cais <= early_val) * 100)
        results[key] = {
            "early_cai": float(early_val),
            "null_mean": float(np.mean(all_cais)),
            "null_std": float(np.std(all_cais)),
            "null_min": float(np.min(all_cais)),
            "null_max": float(np.max(all_cais)),
            "early_percentile": pct,
            "n_bands": len(all_cais),
            "bands": null_cais[key],
        }
        print(f"\n    {key}: early={early_val:.5f}, "
              f"null mean={np.mean(all_cais):.5f}±{np.std(all_cais):.5f}, "
              f"percentile={pct:.1f}%")
        if pct > 90:
            print(f"    → Early band is in TOP {100-pct:.0f}% — SPECIAL")
        elif pct < 10:
            print(f"    → Early band is in BOTTOM {pct:.0f}% — NOT special")
        else:
            print(f"    → Early band is UNREMARKABLE in the null distribution")

    return results


# ── middle_band: Middle band full reporting ────────────────────────────────────────

def get_three_bands(n_layers):
    t = n_layers // 3
    return {
        "early": list(range(0, t)),
        "middle": list(range(t, 2 * t)),
        "late": list(range(2 * t, n_layers)),
    }


def run_middle_band(model, tokenizer, adapter, device,
                       token_type_map, gsm8k_texts, wiki_texts,
                       n_layers):
    """middle_band: Full early/middle/late three-way comparison."""
    print(f"\n  ── middle_band: Middle band full reporting ──")

    three_bands = get_three_bands(n_layers)
    print(f"    Early: L{three_bands['early'][0]}-{three_bands['early'][-1]}")
    print(f"    Middle: L{three_bands['middle'][0]}-{three_bands['middle'][-1]}")
    print(f"    Late: L{three_bands['late'][0]}-{three_bands['late'][-1]}")

    # Control pass
    print(f"    Control pass (GSM8K)...")
    r_means, r_stds, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, gsm8k_texts, device, token_type_map)
    print(f"    Control pass (Wiki)...")
    n_means, n_stds, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, wiki_texts, device, token_type_map)

    results = {}
    for band_name, band_layers in three_bands.items():
        print(f"\n    {band_name} band ablation:")
        cfg_r = {"type": "mean_blend", "layers": band_layers,
                 "pos_means": r_means, "alpha": ALPHA}
        cfg_n = {"type": "mean_blend", "layers": band_layers,
                 "pos_means": n_means, "alpha": ALPHA}
        print(f"      GSM8K...")
        abl_r = _extended_ablation_pass(
            model, tokenizer, adapter, gsm8k_texts, device,
            token_type_map, cfg_r)
        print(f"      Wiki...")
        abl_n = _extended_ablation_pass(
            model, tokenizer, adapter, wiki_texts, device,
            token_type_map, cfg_n)

        # Compute single-band damage differentials
        band_results = {}
        for metric in ("top1", "logprob"):
            for k in (1, 3, 5):
                key = f"H{k}_{metric}"
                cr = np.array([_seq_metric(s, k, metric) for s in ctrl_r])
                cn = np.array([_seq_metric(s, k, metric) for s in ctrl_n])
                ar = np.array([_seq_metric(s, k, metric) for s in abl_r])
                an = np.array([_seq_metric(s, k, metric) for s in abl_n])

                # Damage: ctrl - ablated (positive = ablation hurts)
                d_r = float(np.mean(cr - ar))
                d_n = float(np.mean(cn - an))
                diff = d_r - d_n  # domain interaction

                # RAW values
                band_results[key] = {
                    "ctrl_reasoning": float(np.mean(cr)),
                    "ctrl_nonreasoning": float(np.mean(cn)),
                    "abl_reasoning": float(np.mean(ar)),
                    "abl_nonreasoning": float(np.mean(an)),
                    "damage_reasoning": d_r,
                    "damage_nonreasoning": d_n,
                    "domain_interaction": diff,
                }

                sign = "+" if diff > 0 else ""
                print(f"      {key}: D(R)={d_r:+.5f}, D(N)={d_n:+.5f}, "
                      f"interaction={sign}{diff:.5f}")

        results[band_name] = band_results

    # Compute E-M, E-L, M-L pairwise CAIs
    pairwise = {}
    for pair_name, test_band, ref_band in [
        ("early_vs_late", "early", "late"),
        ("early_vs_middle", "early", "middle"),
        ("middle_vs_late", "middle", "late"),
    ]:
        pair_res = {}
        for metric in ("top1", "logprob"):
            for k in (3, 5):
                key = f"H{k}_{metric}"
                test_d = results[test_band][key]["domain_interaction"]
                ref_d = results[ref_band][key]["domain_interaction"]
                cai = test_d - ref_d
                pair_res[key] = {"cai": float(cai)}
        pairwise[pair_name] = pair_res
        print(f"\n    {pair_name} H3_top1 CAI: {pair_res['H3_top1']['cai']:+.5f}")
        print(f"    {pair_name} H3_logprob CAI: {pair_res['H3_logprob']['cai']:+.5f}")

    results["pairwise"] = pairwise
    return results


# ── activation_resampling: Activation resampling ablation ────────────────────────────────────

class ResamplingAblator:
    """Replace activations with a single sampled replacement sequence.

    This preserves the distributional structure of real activations but
    removes sequence-specific information.
    """
    def __init__(self, model, adapter, target_layers, replacement_states):
        """
        replacement_states: dict[layer_idx] -> tensor for one replacement seq
        """
        self.hooks = []
        self.target_layers = set(target_layers)
        self.replacement_states = replacement_states
        base = adapter.get_base_model(model)
        self.layers = adapter.get_layers(base)

    def register(self):
        for l_idx in self.target_layers:
            layer = self.layers[l_idx]
            repl = self.replacement_states[l_idx]

            def _make_hook(replacement):
                def fn(module, inp, out):
                    if isinstance(out, tuple):
                        h = out[0]
                        slen = min(h.shape[1], replacement.shape[0])
                        new_h = h.clone()
                        new_h[0, :slen] = replacement[:slen].to(h.device, h.dtype)
                        return (new_h,) + out[1:]

                    slen = min(out.shape[1], replacement.shape[0])
                    new_out = out.clone()
                    new_out[0, :slen] = replacement[:slen].to(out.device, out.dtype)
                    return new_out

                return fn

            self.hooks.append(layer.register_forward_hook(_make_hook(repl)))

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


def collect_hidden_states_for_resampling(model, tokenizer, adapter, text,
                                         device, target_layers, max_length=MAX_SEQ_LEN):
    """Collect target-layer hidden states for a single replacement sequence."""
    from base_cai_runner import HiddenStateCollector

    collector = HiddenStateCollector(model, adapter)
    collector.register()

    states = {}
    try:
        collector.clear()
        input_ids = _tokenize_text(tokenizer, text, device, max_length=max_length)
        with torch.inference_mode():
            model(input_ids)
        for l in target_layers:
            if l in collector.hidden_states:
                states[l] = collector.hidden_states[l][0].cpu()
            else:
                states[l] = torch.zeros(1, model.config.hidden_size)
    finally:
        collector.remove()

    return states


def run_activation_resampling(model, tokenizer, adapter, device,
                                 token_type_map, gsm8k_texts, wiki_texts,
                                 n_layers, bands):
    """activation_resampling: Replace activations with those from random other sequences."""
    print(f"\n  ── activation_resampling: Activation resampling ablation ──")

    # Use subset for memory efficiency
    n_sub = min(200, len(gsm8k_texts))
    r_texts = gsm8k_texts[:n_sub]
    n_texts = wiki_texts[:n_sub]

    # Control pass
    print(f"    Control pass (GSM8K, n={n_sub})...")
    _, _, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map)
    print(f"    Control pass (Wiki, n={n_sub})...")
    _, _, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map)

    results = {}

    for band_name in ("early", "late"):
        band_layers = bands[band_name]
        rng_rs = np.random.RandomState(42)

        for domain_label, texts in [
            ("reasoning", r_texts),
            ("nonreasoning", n_texts),
        ]:
            print(f"      Resampling {band_name} {domain_label}...")
            n_seqs = len(texts)
            repl_indices = _sample_derangement(n_seqs, rng_rs)

            abl_results = []
            for seq_idx, text in enumerate(texts):
                replacement_text = texts[repl_indices[seq_idx]]
                replacement_states = collect_hidden_states_for_resampling(
                    model, tokenizer, adapter, replacement_text, device, band_layers
                )
                ablator = ResamplingAblator(
                    model, adapter, band_layers, replacement_states
                )
                ablator.register()
                try:
                    input_ids = _tokenize_text(tokenizer, text, device)
                    T = input_ids.shape[1]

                    with torch.inference_mode():
                        outputs = model(input_ids)
                        logits = outputs.logits[0].float()

                    log_probs = F.log_softmax(logits, dim=-1)
                    ids_cpu = input_ids[0].cpu()
                    seq_result = {"seq_idx": seq_idx, "n_tokens": int(T)}

                    for k in range(1, 6):
                        n_valid = T - k
                        if n_valid <= 0:
                            seq_result[f"H{k}_top1"] = 0
                            seq_result[f"H{k}_total"] = 0
                            seq_result[f"H{k}_logprob_sum"] = 0.0
                            continue
                        pred_logits = logits[:n_valid]
                        pred_lp = log_probs[:n_valid]
                        targets = ids_cpu[k:k + n_valid]
                        top1 = (pred_logits.argmax(dim=-1).cpu() == targets)
                        tgt_lp = pred_lp[torch.arange(n_valid), targets].cpu()
                        seq_result[f"H{k}_top1"] = int(top1.sum().item())
                        seq_result[f"H{k}_total"] = int(n_valid)
                        seq_result[f"H{k}_logprob_sum"] = float(tgt_lp.sum().item())

                    abl_results.append(seq_result)
                    del logits, outputs, log_probs, input_ids, replacement_states
                    _maybe_clear_device_memory(device, seq_idx + 1)
                finally:
                    ablator.remove()

            results[f"{band_name}_{domain_label}"] = abl_results

        _clear_device_memory(device)

    # Compute CAI with resampling
    cai_results = {}
    for metric in ("top1", "logprob"):
        for k in (3, 5):
            key = f"H{k}_{metric}"
            cr = np.array([_seq_metric(s, k, metric) for s in ctrl_r])
            cn = np.array([_seq_metric(s, k, metric) for s in ctrl_n])
            er = np.array([_seq_metric(s, k, metric) for s in results["early_reasoning"]])
            en = np.array([_seq_metric(s, k, metric) for s in results["early_nonreasoning"]])
            lr = np.array([_seq_metric(s, k, metric) for s in results["late_reasoning"]])
            ln = np.array([_seq_metric(s, k, metric) for s in results["late_nonreasoning"]])

            cai = float((np.mean(cr - er) - np.mean(cn - en))
                        - (np.mean(cr - lr) - np.mean(cn - ln)))

            # Bootstrap
            boot = []
            for _ in range(N_BOOT_FAST):
                ir = RNG.integers(0, len(cr), len(cr))
                inn = RNG.integers(0, len(cn), len(cn))
                b = (np.mean(cr[ir] - er[ir]) - np.mean(cn[inn] - en[inn])) \
                    - (np.mean(cr[ir] - lr[ir]) - np.mean(cn[inn] - ln[inn]))
                boot.append(b)
            boot = np.array(boot)
            lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

            cai_results[key] = {
                "cai": cai, "ci": [lo, hi],
                "excl_zero": bool(lo > 0 or hi < 0),
            }
            sign = "+" if cai > 0 else ""
            status = "PASS" if lo > 0 else "NEG" if hi < 0 else "NS"
            print(f"    Resampling {key}: CAI={sign}{cai:.5f} "
                  f"[{lo:.5f}, {hi:.5f}] → {status}")

    return {"cai": cai_results}


# ── base_vs_instruct: Base vs instruct ──────────────────────────────────────────────────

def run_base_vs_instruct(base_model_id, instruct_model_id, n_seqs=300):
    """base_vs_instruct: Run full protocol on base checkpoint and compare with instruct."""
    short_base = base_model_id.split("/")[-1]
    short_inst = instruct_model_id.split("/")[-1]
    print(f"\n  ── base_vs_instruct: Base vs instruct: {short_base} ──")

    loaded = load_model_and_tokenizer(base_model_id)
    model, tokenizer, device = loaded.model, loaded.tokenizer, loaded.device
    adapter = resolve_adapter(model)
    base_m = adapter.get_base_model(model)
    n_layers = len(adapter.get_layers(base_m))
    bands = get_bands(n_layers)

    token_type_map = _build_token_type_map(tokenizer)

    # Load data
    gsm8k_raw = load_gsm8k(tokenizer, n=n_seqs + 100)
    wiki_raw = load_wikitext(tokenizer, n=n_seqs + 100)
    gsm8k, wiki = length_match(gsm8k_raw, wiki_raw, target=n_seqs)
    gsm8k_texts = [s["text"] for s in gsm8k]
    wiki_texts = [s["text"] for s in wiki]
    print(f"    Matched: {len(gsm8k_texts)} GSM8K, {len(wiki_texts)} Wiki")

    # Control pass
    print(f"    Control pass (GSM8K)...")
    r_means, _, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, gsm8k_texts, device, token_type_map)
    print(f"    Control pass (Wiki)...")
    n_means, _, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, wiki_texts, device, token_type_map)

    # Ablation
    early_r = _extended_ablation_pass(
        model, tokenizer, adapter, gsm8k_texts, device, token_type_map,
        {"type": "mean_blend", "layers": bands["early"],
         "pos_means": r_means, "alpha": ALPHA})
    early_n = _extended_ablation_pass(
        model, tokenizer, adapter, wiki_texts, device, token_type_map,
        {"type": "mean_blend", "layers": bands["early"],
         "pos_means": n_means, "alpha": ALPHA})
    late_r = _extended_ablation_pass(
        model, tokenizer, adapter, gsm8k_texts, device, token_type_map,
        {"type": "mean_blend", "layers": bands["late"],
         "pos_means": r_means, "alpha": ALPHA})
    late_n = _extended_ablation_pass(
        model, tokenizer, adapter, wiki_texts, device, token_type_map,
        {"type": "mean_blend", "layers": bands["late"],
         "pos_means": n_means, "alpha": ALPHA})

    cai = compute_cai_extended(ctrl_r, ctrl_n, early_r, early_n,
                               late_r, late_n,
                               metrics=("top1", "logprob"),
                               horizons=(1, 3, 5))

    result = {
        "model": short_base,
        "instruct_pair": short_inst,
        "n_layers": n_layers,
        "n_reasoning": len(gsm8k_texts),
        "n_nonreasoning": len(wiki_texts),
        "cai": cai,
    }

    for key in ("H3_top1", "H3_logprob", "H5_top1", "H5_logprob"):
        d = cai[key]
        sign = "+" if d["cai"] > 0 else ""
        status = "PASS" if d["excl_zero"] and d["cai"] > 0 else \
                 "NEG" if d["excl_zero"] and d["cai"] < 0 else "NS"
        print(f"    BASE {key}: CAI={sign}{d['cai']:.5f} "
              f"[{d['ci'][0]:.5f}, {d['ci'][1]:.5f}] → {status}")

    out_path = _base_result_path(short_base)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"    Saved: {out_path}")

    # Cleanup
    del model, tokenizer, loaded
    _clear_device_memory(device)

    return result


# ── kl_entropy: KL divergence / entropy analysis ──────────────────────────────────

def run_kl_entropy(model, tokenizer, adapter, device,
                      token_type_map, gsm8k_texts, wiki_texts,
                      n_layers, bands):
    """kl_entropy: KL divergence and entropy-based distributional metrics."""
    print(f"\n  ── kl_entropy: KL divergence & entropy analysis ──")

    n_sub = min(200, len(gsm8k_texts))
    r_texts = gsm8k_texts[:n_sub]
    n_texts = wiki_texts[:n_sub]

    def _forward_distribution(text, ablation_config=None):
        hooks = _register_mean_blend_hooks(model, adapter, device, ablation_config)
        try:
            input_ids = _tokenize_text(tokenizer, text, device)
            with torch.inference_mode():
                logits = model(input_ids).logits[0].float()
            lp = F.log_softmax(logits, dim=-1)
            probs = lp.exp()
            entropy = -(probs * lp).sum(dim=-1)
            del logits, probs, input_ids
            return lp, entropy
        finally:
            for h in hooks:
                h.remove()

    def _collect_paired_metrics(texts, ablation_config, label):
        kl_vals = []
        ent_changes = []
        print(f"    {label}...")
        for seq_idx, text in enumerate(texts):
            ctrl_lp, ctrl_ent = _forward_distribution(text)
            abl_lp, abl_ent = _forward_distribution(text, ablation_config=ablation_config)
            T = min(ctrl_lp.shape[0], abl_lp.shape[0])
            if T > 0:
                kl = F.kl_div(
                    abl_lp[:T],
                    ctrl_lp[:T].exp(),
                    reduction="batchmean",
                    log_target=False,
                ).item()
                ent_delta = float((abl_ent[:T] - ctrl_ent[:T]).mean().item())
                kl_vals.append(kl)
                ent_changes.append(ent_delta)

            del ctrl_lp, ctrl_ent, abl_lp, abl_ent
            _maybe_clear_device_memory(device, seq_idx + 1)

        return np.array(kl_vals), np.array(ent_changes)

    # Means for ablation
    print(f"    Computing means...")
    r_means, _, _ = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map)
    n_means, _, _ = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map)

    results = {}
    for band_name in ("early", "late"):
        band_layers = bands[band_name]
        cfg_r = {"type": "mean_blend", "layers": band_layers,
                 "pos_means": r_means, "alpha": ALPHA}
        cfg_n = {"type": "mean_blend", "layers": band_layers,
                 "pos_means": n_means, "alpha": ALPHA}

        kl_r, ec_r = _collect_paired_metrics(
            r_texts, cfg_r, f"{band_name} ablation distributions (GSM8K)"
        )
        kl_n, ec_n = _collect_paired_metrics(
            n_texts, cfg_n, f"{band_name} ablation distributions (Wiki)"
        )

        results[band_name] = {
            "kl_reasoning_mean": float(np.mean(kl_r)),
            "kl_nonreasoning_mean": float(np.mean(kl_n)),
            "kl_ratio": float(np.mean(kl_r) / max(np.mean(kl_n), 1e-10)),
            "entropy_change_reasoning": float(np.mean(ec_r)),
            "entropy_change_nonreasoning": float(np.mean(ec_n)),
            "entropy_change_diff": float(np.mean(ec_r) - np.mean(ec_n)),
        }
        print(f"\n    {band_name}: KL(R)={np.mean(kl_r):.4f}, KL(N)={np.mean(kl_n):.4f}, "
              f"ratio={np.mean(kl_r)/max(np.mean(kl_n), 1e-10):.3f}")
        print(f"    {band_name}: ΔH(R)={np.mean(ec_r):+.4f}, ΔH(N)={np.mean(ec_n):+.4f}, "
              f"diff={np.mean(ec_r)-np.mean(ec_n):+.4f}")
        _clear_device_memory(device)

    # Compute interaction: is the KL asymmetry stronger for early than late?
    kl_interaction = (results["early"]["kl_reasoning_mean"] -
                      results["early"]["kl_nonreasoning_mean"]) - \
                     (results["late"]["kl_reasoning_mean"] -
                      results["late"]["kl_nonreasoning_mean"])
    ent_interaction = results["early"]["entropy_change_diff"] - \
                      results["late"]["entropy_change_diff"]
    results["kl_interaction"] = float(kl_interaction)
    results["entropy_interaction"] = float(ent_interaction)
    print(f"\n    KL domain×band interaction: {kl_interaction:+.4f}")
    print(f"    Entropy domain×band interaction: {ent_interaction:+.4f}")

    return results


# ── Main orchestrator ─────────────────────────────────────────────────────

def run_primary_model(model_id, n_seqs, tasks):
    """Run all requested tasks for a single primary model."""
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

    print(f"  Layers: {n_layers}, Early: L{bands['early'][0]}-{bands['early'][-1]}, "
          f"Late: L{bands['late'][0]}-{bands['late'][-1]}")

    token_type_map = _build_token_type_map(tokenizer)

    # Load data
    gsm8k_raw = load_gsm8k(tokenizer, n=n_seqs + 150)
    wiki_raw = load_wikitext(tokenizer, n=n_seqs + 150)
    gsm8k, wiki = length_match(gsm8k_raw, wiki_raw, target=n_seqs)
    gsm8k_texts = [s["text"] for s in gsm8k]
    wiki_texts = [s["text"] for s in wiki]
    print(f"  Matched: {len(gsm8k_texts)} GSM8K, {len(wiki_texts)} Wiki")

    results = {"model": short, "n_layers": n_layers,
               "n_reasoning": len(gsm8k_texts), "n_nonreasoning": len(wiki_texts)}

    if "reasoning_intensity" in tasks:
        results["reasoning_intensity"] = run_reasoning_intensity(
            model, tokenizer, adapter, device, token_type_map,
            gsm8k_raw, wiki_raw, n_layers, bands)
        _clear_device_memory(device)

    if "cross_domain_mean" in tasks:
        results["cross_domain_mean"] = run_cross_domain_mean(
            model, tokenizer, adapter, device, token_type_map,
            gsm8k_texts, wiki_texts, n_layers, bands)
        _clear_device_memory(device)

    if "random_band_null" in tasks:
        results["random_band_null"] = run_random_band_null_control(
            model, tokenizer, adapter, device, token_type_map,
            gsm8k_texts, wiki_texts, n_layers, bands)
        _clear_device_memory(device)

    if "middle_band" in tasks:
        results["middle_band_middle_band"] = run_middle_band(
            model, tokenizer, adapter, device, token_type_map,
            gsm8k_texts, wiki_texts, n_layers)
        _clear_device_memory(device)

    if "activation_resampling" in tasks:
        results["activation_resampling"] = run_activation_resampling(
            model, tokenizer, adapter, device, token_type_map,
            gsm8k_texts, wiki_texts, n_layers, bands)
        _clear_device_memory(device)

    if "kl_entropy" in tasks:
        results["kl_entropy"] = run_kl_entropy(
            model, tokenizer, adapter, device, token_type_map,
            gsm8k_texts, wiki_texts, n_layers, bands)
        _clear_device_memory(device)

    # Merge with existing results on disk (don't overwrite previous task outputs)
    out_path = OUTPUT_DIR / f"{short}_results.json"
    if out_path.exists():
        try:
            existing = _load_json(out_path)
            for k, v in results.items():
                existing[k] = v  # new task outputs overwrite, metadata updates
            results = existing
        except (json.JSONDecodeError, KeyError):
            pass
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved (merged): {out_path}")

    # Cleanup
    del model, tokenizer, loaded, adapter
    _clear_device_memory(device)

    return results


def compile_cross_model_summary(all_results, base_results=None):
    """Build cross-model summary table."""
    summary = {"models": {}, "verdicts": {}}

    for r in all_results:
        model = r["model"]
        summary["models"][model] = {}

        # reasoning_intensity summary
        if "reasoning_intensity" in r:
            s1 = r["reasoning_intensity"]
            for diff_key in ("hard_minus_easy_H3_top1", "hard_minus_easy_H3_logprob"):
                if diff_key in s1:
                    summary["models"][model][f"reasoning_intensity_{diff_key}"] = s1[diff_key]
            for group in ("easy", "hard"):
                if group in s1:
                    for metric in ("H3_top1", "H3_logprob"):
                        if metric in s1[group]["cai"]:
                            d = s1[group]["cai"][metric]
                            summary["models"][model][f"reasoning_intensity_{group}_{metric}"] = {
                                "cai": d["cai"], "ci": d["ci"],
                                "pass": d["excl_zero"] and d["cai"] > 0,
                            }

        # cross_domain_mean summary
        if "cross_domain_mean" in r:
            s2 = r["cross_domain_mean"]
            for domain_type in ("cross", "same"):
                if domain_type in s2:
                    for metric in ("H3_top1", "H3_logprob"):
                        if metric in s2[domain_type]:
                            d = s2[domain_type][metric]
                            summary["models"][model][f"cross_domain_mean_{domain_type}_{metric}"] = {
                                "cai": d["cai"], "ci": d["ci"],
                                "pass": d["excl_zero"] and d["cai"] > 0,
                            }

        # random_band_null summary
        if "random_band_null" in r:
            s3 = r["random_band_null"]
            for key in ("H3_top1", "H3_logprob", "H5_top1"):
                if key in s3:
                    summary["models"][model][f"random_band_null_{key}"] = {
                        "early_cai": s3[key]["early_cai"],
                        "null_mean": s3[key]["null_mean"],
                        "null_std": s3[key]["null_std"],
                        "percentile": s3[key]["early_percentile"],
                        "special": s3[key]["early_percentile"] > 80,
                    }

        # middle_band summary
        if "middle_band_middle_band" in r:
            s4 = r["middle_band_middle_band"]
            if "pairwise" in s4:
                for pair in ("early_vs_late", "early_vs_middle", "middle_vs_late"):
                    if pair in s4["pairwise"]:
                        for metric in ("H3_top1", "H3_logprob"):
                            if metric in s4["pairwise"][pair]:
                                summary["models"][model][f"middle_band_{pair}_{metric}"] = \
                                    s4["pairwise"][pair][metric]

        # activation_resampling summary
        if "activation_resampling" in r:
            s5 = r["activation_resampling"]
            if "cai" in s5:
                for key in ("H3_top1", "H3_logprob", "H5_top1"):
                    if key in s5["cai"]:
                        d = s5["cai"][key]
                        summary["models"][model][f"activation_resampling_{key}"] = {
                            "cai": d["cai"], "ci": d["ci"],
                            "pass": d["excl_zero"] and d["cai"] > 0,
                        }

        # kl_entropy summary
        if "kl_entropy" in r:
            s7 = r["kl_entropy"]
            summary["models"][model]["kl_entropy_kl_interaction"] = s7.get("kl_interaction")
            summary["models"][model]["kl_entropy_entropy_interaction"] = s7.get("entropy_interaction")

    # Base vs instruct summary
    if base_results:
        summary["base_vs_instruct"] = {}
        for br in base_results:
            model = br["model"]
            summary["base_vs_instruct"][model] = {}
            if "cai" in br:
                for key in ("H3_top1", "H3_logprob"):
                    if key in br["cai"]:
                        d = br["cai"][key]
                        summary["base_vs_instruct"][model][key] = {
                            "cai": d["cai"], "ci": d["ci"],
                            "pass": d["excl_zero"] and d["cai"] > 0,
                        }

    # Verdicts
    for test in ("reasoning_intensity_easy_H3_top1", "reasoning_intensity_hard_H3_top1",
                 "reasoning_intensity_easy_H3_logprob", "reasoning_intensity_hard_H3_logprob",
                 "cross_domain_mean_cross_H3_top1", "cross_domain_mean_cross_H3_logprob",
                 "activation_resampling_H3_top1", "activation_resampling_H3_logprob"):
        passes = 0
        total = 0
        for model, data in summary["models"].items():
            if test in data:
                total += 1
                if data[test].get("pass", False):
                    passes += 1
        if total > 0:
            summary["verdicts"][test] = f"{passes}/{total} PASS"

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None,
                        help="Filter to specific model (substring match)")
    parser.add_argument("--tasks", type=str, default="reasoning_intensity,cross_domain_mean,random_band_null,middle_band,activation_resampling,kl_entropy",
                        help="Comma-separated tasks to run")
    parser.add_argument("--n-seqs", type=int, default=350,
                        help="Sequences per side")
    parser.add_argument("--include-base", action="store_true",
                        help="Include base vs instruct comparison")
    parser.add_argument("--include-extension", action="store_true",
                        help="Include extension models")
    parser.add_argument("--allow-concurrent", action="store_true",
                        help="Allow concurrent control runs (unsafe on single-GPU hosts)")
    args = parser.parse_args()

    run_lock = None
    try:
        if not args.allow_concurrent and os.environ.get("CONTROLS_ALLOW_CONCURRENT") != "1":
            try:
                run_lock = _acquire_run_lock()
            except RuntimeError as e:
                raise SystemExit(str(e))

        tasks = [p.strip() for p in args.tasks.split(",") if p.strip()]
        print(f"Tasks: {tasks}")
        print(f"N sequences: {args.n_seqs}")

        models = PRIMARY_MODELS[:]
        if args.include_extension:
            models.extend(EXTENSION_MODELS)

        if args.model:
            models = [m for m in models if args.model.lower() in m.lower()]
            print(f"Filtered models: {models}")

        all_results = []
        for model_id in models:
            r = run_primary_model(model_id, args.n_seqs, tasks)
            all_results.append(r)

        # base_vs_instruct: base vs instruct
        if args.include_base or "base_vs_instruct" in tasks:
            for base_id, inst_id in BASE_MODELS:
                if args.model and args.model.lower() not in base_id.lower():
                    continue
                try:
                    run_base_vs_instruct(base_id, inst_id, n_seqs=args.n_seqs)
                except Exception as e:
                    print(f"  base_vs_instruct failed for {base_id}: {e}")

        primary_results = _load_primary_results_from_disk()
        base_results = _load_base_results_from_disk()

        # Compile summary from all persisted results, not just the current subset.
        summary = compile_cross_model_summary(primary_results, base_results)
        summary_path = OUTPUT_DIR / "cross_model_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"\nCross-model summary saved: {summary_path}")

        # Print final verdict table
        print(f"\n{'='*70}")
        print("FINAL VERDICT TABLE")
        print(f"{'='*70}")
        for test, verdict in sorted(summary.get("verdicts", {}).items()):
            print(f"  {test}: {verdict}")

        return all_results
    finally:
        _release_run_lock(run_lock)


if __name__ == "__main__":
    main()
