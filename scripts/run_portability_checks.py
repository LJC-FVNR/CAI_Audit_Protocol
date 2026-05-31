"""Run supplemental portability checks beyond the primary CAI readout.

The checks include target-type split logprob CAI, non-intervention logit-lens audits, and activation-patching uncertainty summaries.
"""

import argparse
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from hook_registry import resolve_adapter
from load_model import load_model_and_tokenizer
from base_cai_runner import (
    ALPHA,
    HiddenStateCollector,
    _build_token_type_map,
    get_bands,
    length_match,
    load_gsm8k,
    load_wikitext,
)


OUTPUT_DIR = ROOT / "results" / "raw" / "portability_checks"
EVENT_DIR = OUTPUT_DIR / "events"
PAPER_CORE_DIR = Path(__file__).resolve().parents[1] / "paper_core"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
EVENT_DIR.mkdir(exist_ok=True, parents=True)
PAPER_CORE_DIR.mkdir(exist_ok=True, parents=True)

PRIMARY_MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "google/gemma-2-2b-it",
]

TYPE_SHORTS = {
    "number": "num",
    "punctuation": "punct",
    "whitespace": "ws",
    "function_word": "func",
    "content_word": "content",
}
TYPE_ORDER = ["ws", "content", "num", "punct", "func"]
NONWS_TYPES = ["content", "num", "punct", "func"]
RNG = np.random.default_rng(122)
MAX_LENGTH = 256


def _clear_mem(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _short_model(model_id: str) -> str:
    return model_id.split("/")[-1]


def _tokenize(tokenizer, text: str, device, max_length: int = MAX_LENGTH):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    return inputs["input_ids"].to(device)


def _target_type_short(token_type_map: Dict[int, str], token_id: int) -> str:
    return TYPE_SHORTS.get(token_type_map.get(int(token_id), "content_word"), "content")


def _init_seq_fields(seq_result: Dict, horizon: int):
    for field in ("top1", "logprob_sum", "rank_sum", "margin_sum", "total"):
        seq_result[f"H{horizon}_{field}"] = 0
    for short in TYPE_ORDER:
        for field in ("top1", "logprob_sum", "rank_sum", "margin_sum", "total"):
            seq_result[f"H{horizon}_{short}_{field}"] = 0


def _add_metric_fields(
    seq_result: Dict,
    horizon: int,
    targets_cpu: torch.Tensor,
    token_type_map: Dict[int, str],
    top1_cpu: torch.Tensor,
    target_lp_cpu: torch.Tensor,
    rank_cpu: torch.Tensor,
    margin_cpu: torch.Tensor,
):
    total = int(targets_cpu.numel())
    seq_result[f"H{horizon}_top1"] = int(top1_cpu.sum().item())
    seq_result[f"H{horizon}_logprob_sum"] = float(target_lp_cpu.sum().item())
    seq_result[f"H{horizon}_rank_sum"] = float(rank_cpu.float().sum().item())
    seq_result[f"H{horizon}_margin_sum"] = float(margin_cpu.float().sum().item())
    seq_result[f"H{horizon}_total"] = total

    type_ids = [_target_type_short(token_type_map, int(t)) for t in targets_cpu]
    for short in TYPE_ORDER:
        mask = torch.tensor([t == short for t in type_ids], dtype=torch.bool)
        seq_result[f"H{horizon}_{short}_top1"] = int(top1_cpu[mask].sum().item()) if mask.any() else 0
        seq_result[f"H{horizon}_{short}_logprob_sum"] = float(target_lp_cpu[mask].sum().item()) if mask.any() else 0.0
        seq_result[f"H{horizon}_{short}_rank_sum"] = float(rank_cpu[mask].float().sum().item()) if mask.any() else 0.0
        seq_result[f"H{horizon}_{short}_margin_sum"] = float(margin_cpu[mask].float().sum().item()) if mask.any() else 0.0
        seq_result[f"H{horizon}_{short}_total"] = int(mask.sum().item())


def _position_metrics(logits: torch.Tensor, targets_device: torch.Tensor):
    logits_f = logits.float()
    target_logits = logits_f[torch.arange(targets_device.numel(), device=logits.device), targets_device]
    pred = logits_f.argmax(dim=-1)
    top1 = pred == targets_device
    target_lp = target_logits - torch.logsumexp(logits_f, dim=-1)
    rank = (logits_f > target_logits.unsqueeze(1)).sum(dim=1)
    top2_vals, top2_idx = logits_f.topk(2, dim=-1)
    best_other = torch.where(top2_idx[:, 0] == targets_device, top2_vals[:, 1], top2_vals[:, 0])
    margin = target_logits - best_other
    return top1.detach().cpu(), target_lp.detach().cpu(), rank.detach().cpu(), margin.detach().cpu()


def _write_events(
    event_handle,
    model_id: str,
    domain_pair: str,
    domain: str,
    seq_idx: int,
    horizon: int,
    targets_cpu: torch.Tensor,
    token_type_map: Dict[int, str],
    top1_cpu: torch.Tensor,
    target_lp_cpu: torch.Tensor,
    rank_cpu: torch.Tensor,
    margin_cpu: torch.Tensor,
    condition: str,
    operator: str,
    band_or_layer: str,
    tokenizer,
):
    if event_handle is None:
        return
    for pos, tid in enumerate(targets_cpu.tolist()):
        row = {
            "model": model_id,
            "domain_pair": domain_pair,
            "domain": domain,
            "seq_id": seq_idx,
            "position": pos,
            "horizon": horizon,
            "target_id": int(tid),
            "target_text": tokenizer.decode([int(tid)]),
            "target_type": _target_type_short(token_type_map, int(tid)),
            "condition": condition,
            "operator": operator,
            "band_or_layer": band_or_layer,
            "top1_correct": int(top1_cpu[pos].item()),
            "target_logprob": float(target_lp_cpu[pos].item()),
            "rank": int(rank_cpu[pos].item()),
            "margin": float(margin_cpu[pos].item()),
        }
        event_handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _collect_control_pass(
    model,
    tokenizer,
    adapter,
    texts: List[str],
    device,
    token_type_map: Dict[int, str],
    horizons: Iterable[int],
    emit_events: bool,
    model_id: str,
    domain: str,
):
    base = adapter.get_base_model(model)
    layers = adapter.get_layers(base)
    n_layers = len(layers)
    d_model = model.config.hidden_size
    pos_sums = {l: torch.zeros(MAX_LENGTH, d_model, dtype=torch.float32) for l in range(n_layers)}
    pos_counts = {l: torch.zeros(MAX_LENGTH, dtype=torch.int64) for l in range(n_layers)}

    collector = HiddenStateCollector(model, adapter)
    collector.register()
    results = []
    event_handle = None
    if emit_events:
        event_path = EVENT_DIR / f"{_short_model(model_id)}_B1_control_{domain}.jsonl"
        event_handle = event_path.open("w")

    try:
        for seq_idx, text in enumerate(texts):
            collector.clear()
            input_ids = _tokenize(tokenizer, text, device)
            with torch.inference_mode():
                logits = model(input_ids).logits[0]

            for l_idx, h in collector.hidden_states.items():
                h_cpu = h[0].float().cpu()
                slen = min(h_cpu.shape[0], MAX_LENGTH)
                pos_sums[l_idx][:slen] += h_cpu[:slen]
                pos_counts[l_idx][:slen] += 1

            ids_cpu = input_ids[0].detach().cpu()
            seq_result = {"seq_idx": seq_idx, "n_tokens": int(input_ids.shape[1])}
            for k in horizons:
                _init_seq_fields(seq_result, k)
                n_valid = input_ids.shape[1] - k
                if n_valid <= 0:
                    continue
                targets_device = input_ids[0, k:k + n_valid]
                targets_cpu = ids_cpu[k:k + n_valid]
                top1, target_lp, rank, margin = _position_metrics(logits[:n_valid], targets_device)
                _add_metric_fields(seq_result, k, targets_cpu, token_type_map, top1, target_lp, rank, margin)
                _write_events(
                    event_handle, model_id, "GSM8K_vs_Wikitext", domain, seq_idx, k,
                    targets_cpu, token_type_map, top1, target_lp, rank, margin,
                    "control", "none", "none", tokenizer,
                )

            results.append(seq_result)
            del logits, input_ids
            if (seq_idx + 1) % 25 == 0:
                print(f"    control {domain}: {seq_idx + 1}/{len(texts)}", file=sys.stderr)
                _clear_mem(device)
    finally:
        collector.remove()
        if event_handle is not None:
            event_handle.close()

    pos_means = {}
    for l_idx in range(n_layers):
        counts = pos_counts[l_idx].unsqueeze(1).clamp(min=1).float()
        pos_means[l_idx] = pos_sums[l_idx] / counts
    return pos_means, results


def _register_mean_blend_hooks(model, adapter, layers_to_ablate: List[int], pos_means: Dict[int, torch.Tensor], device, alpha: float):
    base = adapter.get_base_model(model)
    layers = adapter.get_layers(base)
    hooks = []
    for l_idx in layers_to_ablate:
        pos_mean = pos_means[l_idx].to(device)

        def _make_hook(pm, a):
            def fn(module, inp, out):
                if isinstance(out, tuple):
                    h = out[0]
                    slen = h.shape[1]
                    m = pm[:slen].to(h.dtype).unsqueeze(0).expand_as(h)
                    return (a * m + (1 - a) * h,) + out[1:]
                slen = out.shape[1]
                m = pm[:slen].to(out.dtype).unsqueeze(0).expand_as(out)
                return a * m + (1 - a) * out
            return fn

        hooks.append(layers[l_idx].register_forward_hook(_make_hook(pos_mean, alpha)))
    return hooks


def _collect_layer_hidden(model, tokenizer, adapter, text: str, device, target_layers: List[int]):
    collector = HiddenStateCollector(model, adapter)
    collector.register()
    states = {}
    try:
        input_ids = _tokenize(tokenizer, text, device)
        with torch.inference_mode():
            model(input_ids)
        for layer_idx in target_layers:
            if layer_idx in collector.hidden_states:
                states[layer_idx] = collector.hidden_states[layer_idx][0].detach().cpu()
        del input_ids
    finally:
        collector.remove()
    return states


class ActivationPatchAblator:
    """Patch selected layer activations with activations from another sequence."""

    def __init__(self, model, adapter, target_layers: List[int], replacement_states: Dict[int, torch.Tensor], alpha: float = ALPHA):
        self.hooks = []
        self.target_layers = set(target_layers)
        self.replacement_states = replacement_states
        self.alpha = alpha
        base = adapter.get_base_model(model)
        self.layers = adapter.get_layers(base)

    def register(self):
        for layer_idx in self.target_layers:
            replacement = self.replacement_states.get(layer_idx)
            if replacement is None:
                continue
            layer = self.layers[layer_idx]

            def _make_hook(repl, a):
                def fn(module, inp, out):
                    if isinstance(out, tuple):
                        h = out[0]
                        slen = min(h.shape[1], repl.shape[0])
                        patched = h.clone()
                        patched[0, :slen] = a * repl[:slen].to(h.device, h.dtype) + (1 - a) * h[0, :slen]
                        return (patched,) + out[1:]
                    slen = min(out.shape[1], repl.shape[0])
                    patched = out.clone()
                    patched[0, :slen] = a * repl[:slen].to(out.device, out.dtype) + (1 - a) * out[0, :slen]
                    return patched
                return fn

            self.hooks.append(layer.register_forward_hook(_make_hook(replacement, self.alpha)))

    def remove(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()


def _collect_ablation_pass(
    model,
    tokenizer,
    adapter,
    texts: List[str],
    device,
    token_type_map: Dict[int, str],
    horizons: Iterable[int],
    layers_to_ablate: List[int],
    pos_means: Dict[int, torch.Tensor],
    band_name: str,
    emit_events: bool,
    model_id: str,
    domain: str,
):
    hooks = _register_mean_blend_hooks(model, adapter, layers_to_ablate, pos_means, device, ALPHA)
    results = []
    event_handle = None
    if emit_events:
        event_path = EVENT_DIR / f"{_short_model(model_id)}_B1_mean_blend_{band_name}_{domain}.jsonl"
        event_handle = event_path.open("w")

    try:
        for seq_idx, text in enumerate(texts):
            input_ids = _tokenize(tokenizer, text, device)
            with torch.inference_mode():
                logits = model(input_ids).logits[0]

            ids_cpu = input_ids[0].detach().cpu()
            seq_result = {"seq_idx": seq_idx, "n_tokens": int(input_ids.shape[1])}
            for k in horizons:
                _init_seq_fields(seq_result, k)
                n_valid = input_ids.shape[1] - k
                if n_valid <= 0:
                    continue
                targets_device = input_ids[0, k:k + n_valid]
                targets_cpu = ids_cpu[k:k + n_valid]
                top1, target_lp, rank, margin = _position_metrics(logits[:n_valid], targets_device)
                _add_metric_fields(seq_result, k, targets_cpu, token_type_map, top1, target_lp, rank, margin)
                _write_events(
                    event_handle, model_id, "GSM8K_vs_Wikitext", domain, seq_idx, k,
                    targets_cpu, token_type_map, top1, target_lp, rank, margin,
                    f"mean_blend_{band_name}", "mean_blend", band_name, tokenizer,
                )

            results.append(seq_result)
            del logits, input_ids
            if (seq_idx + 1) % 25 == 0:
                print(f"    mean-blend {band_name} {domain}: {seq_idx + 1}/{len(texts)}", file=sys.stderr)
                _clear_mem(device)
    finally:
        for hook in hooks:
            hook.remove()
        if event_handle is not None:
            event_handle.close()
    return results


def _seq_metric(seq: Dict, horizon: int, metric: str, target_type: Optional[str]):
    if target_type is None or target_type == "pooled":
        total = seq.get(f"H{horizon}_total", 0)
        prefix = f"H{horizon}"
    elif target_type == "nonws":
        total = sum(seq.get(f"H{horizon}_{t}_total", 0) for t in NONWS_TYPES)
        if total <= 0:
            return None
        if metric == "top1":
            return sum(seq.get(f"H{horizon}_{t}_top1", 0) for t in NONWS_TYPES) / total
        if metric == "logprob":
            return sum(seq.get(f"H{horizon}_{t}_logprob_sum", 0.0) for t in NONWS_TYPES) / total
        if metric == "rank":
            return sum(seq.get(f"H{horizon}_{t}_rank_sum", 0.0) for t in NONWS_TYPES) / total
        if metric == "margin":
            return sum(seq.get(f"H{horizon}_{t}_margin_sum", 0.0) for t in NONWS_TYPES) / total
        raise ValueError(metric)
    else:
        total = seq.get(f"H{horizon}_{target_type}_total", 0)
        prefix = f"H{horizon}_{target_type}"

    if total <= 0:
        return None
    if metric == "top1":
        return seq.get(f"{prefix}_top1", 0) / total
    if metric == "logprob":
        return seq.get(f"{prefix}_logprob_sum", 0.0) / total
    if metric == "rank":
        return seq.get(f"{prefix}_rank_sum", 0.0) / total
    if metric == "margin":
        return seq.get(f"{prefix}_margin_sum", 0.0) / total
    raise ValueError(metric)


def _domain_triplets(ctrl: List[Dict], early: List[Dict], late: List[Dict], horizon: int, metric: str, target_type: Optional[str]):
    c_vals, e_vals, l_vals = [], [], []
    for c, e, l in zip(ctrl, early, late):
        cv = _seq_metric(c, horizon, metric, target_type)
        ev = _seq_metric(e, horizon, metric, target_type)
        lv = _seq_metric(l, horizon, metric, target_type)
        if cv is None or ev is None or lv is None:
            continue
        c_vals.append(cv)
        e_vals.append(ev)
        l_vals.append(lv)
    return np.array(c_vals), np.array(e_vals), np.array(l_vals)


def _cai_with_ci(
    cr: np.ndarray,
    er: np.ndarray,
    lr: np.ndarray,
    cn: np.ndarray,
    en: np.ndarray,
    ln: np.ndarray,
    n_boot: int,
):
    if min(len(cr), len(cn)) < 10:
        return {"cai": None, "ci": None, "n_R": int(len(cr)), "n_N": int(len(cn)), "note": "insufficient target-type support"}

    cai = float((np.mean(cr - er) - np.mean(cn - en)) - (np.mean(cr - lr) - np.mean(cn - ln)))
    boot = []
    for _ in range(n_boot):
        ir = RNG.integers(0, len(cr), len(cr))
        inn = RNG.integers(0, len(cn), len(cn))
        b = (
            (np.mean(cr[ir] - er[ir]) - np.mean(cn[inn] - en[inn]))
            - (np.mean(cr[ir] - lr[ir]) - np.mean(cn[inn] - ln[inn]))
        )
        boot.append(b)
    boot = np.array(boot)
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return {
        "cai": cai,
        "ci": [lo, hi],
        "excl_zero": bool(lo > 0 or hi < 0),
        "p_boot_le_zero": float(np.mean(boot <= 0)),
        "n_R": int(len(cr)),
        "n_N": int(len(cn)),
        "raw_components": {
            "ctrl_R": float(np.mean(cr)),
            "ctrl_N": float(np.mean(cn)),
            "early_R": float(np.mean(er)),
            "early_N": float(np.mean(en)),
            "late_R": float(np.mean(lr)),
            "late_N": float(np.mean(ln)),
            "D_early_R": float(np.mean(cr - er)),
            "D_early_N": float(np.mean(cn - en)),
            "D_late_R": float(np.mean(cr - lr)),
            "D_late_N": float(np.mean(cn - ln)),
        },
    }


def _target_type_weights(seqs: List[Dict], horizon: int):
    counts = {t: 0 for t in TYPE_ORDER}
    for seq in seqs:
        for t in TYPE_ORDER:
            counts[t] += int(seq.get(f"H{horizon}_{t}_total", 0))
    total = sum(counts.values())
    if total <= 0:
        return {t: 0.0 for t in TYPE_ORDER}
    return {t: counts[t] / total for t in TYPE_ORDER}


def _mixture_accounting(by_type: Dict[str, Dict], r_weights: Dict[str, float], n_weights: Dict[str, float]):
    type_cais = {t: by_type.get(t, {}).get("cai") for t in TYPE_ORDER}
    available = {t: v for t, v in type_cais.items() if v is not None}
    if not available:
        return {}
    r_weighted = sum(r_weights[t] * available.get(t, 0.0) for t in TYPE_ORDER)
    n_weighted = sum(n_weights[t] * available.get(t, 0.0) for t in TYPE_ORDER)
    nonws_total = sum(r_weights[t] for t in NONWS_TYPES)
    nonws = None
    if nonws_total > 0:
        nonws = sum((r_weights[t] / nonws_total) * available.get(t, 0.0) for t in NONWS_TYPES)
    return {
        "reasoning_distribution_weighted": float(r_weighted),
        "reference_distribution_weighted": float(n_weighted),
        "whitespace_component": float(r_weights["ws"] * available.get("ws", 0.0)),
        "nonwhitespace_component": float(sum(r_weights[t] * available.get(t, 0.0) for t in NONWS_TYPES)),
        "whitespace_excluded_reweighted": None if nonws is None else float(nonws),
        "target_type_weights": {"reasoning": r_weights, "nonreasoning": n_weights},
        "delta_ws_target_rate_R_minus_N": float(r_weights["ws"] - n_weights["ws"]),
    }


def _compute_b1(ctrl_r, ctrl_n, early_r, early_n, late_r, late_n, horizons: List[int], n_boot: int):
    out = {}
    target_types = ["pooled", "ws", "content", "num", "punct", "func", "nonws"]
    for horizon in horizons:
        h_key = f"H{horizon}"
        out[h_key] = {}
        for metric in ("top1", "logprob", "rank", "margin"):
            by_type = {}
            for target_type in target_types:
                cr, er, lr = _domain_triplets(ctrl_r, early_r, late_r, horizon, metric, target_type)
                cn, en, ln = _domain_triplets(ctrl_n, early_n, late_n, horizon, metric, target_type)
                by_type[target_type] = _cai_with_ci(cr, er, lr, cn, en, ln, n_boot)
            weights_r = _target_type_weights(ctrl_r, horizon)
            weights_n = _target_type_weights(ctrl_n, horizon)
            out[h_key][metric] = {
                "by_target_type": by_type,
                "mixture_accounting": _mixture_accounting(by_type, weights_r, weights_n),
            }
    return out


def _load_primary_texts(tokenizer, n_seqs: int):
    gsm8k_raw = load_gsm8k(tokenizer, n=n_seqs + 200)
    wiki_raw = load_wikitext(tokenizer, n=n_seqs + 200)
    gsm8k, wiki = length_match(gsm8k_raw, wiki_raw, target=n_seqs)
    return [s["text"] for s in gsm8k], [s["text"] for s in wiki]


def run_b1(model_id: str, n_seqs: int, horizons: List[int], n_boot: int, emit_events: bool):
    short = _short_model(model_id)
    print(f"\n{'=' * 72}\nB1 logprob CAI target-type split: {short}\n{'=' * 72}")
    loaded = load_model_and_tokenizer(model_id)
    model, tokenizer, device = loaded.model, loaded.tokenizer, loaded.device
    model.eval()
    adapter = resolve_adapter(model)
    n_layers = len(adapter.get_layers(adapter.get_base_model(model)))
    bands = get_bands(n_layers)
    token_type_map = _build_token_type_map(tokenizer)
    r_texts, n_texts = _load_primary_texts(tokenizer, n_seqs)
    print(f"  matched sequences: R={len(r_texts)} N={len(n_texts)}; layers={n_layers}")

    print("  control pass R")
    r_means, ctrl_r = _collect_control_pass(model, tokenizer, adapter, r_texts, device, token_type_map, horizons, emit_events, model_id, "R")
    _clear_mem(device)
    print("  control pass N")
    n_means, ctrl_n = _collect_control_pass(model, tokenizer, adapter, n_texts, device, token_type_map, horizons, emit_events, model_id, "N")
    _clear_mem(device)

    print("  early mean-blend R")
    early_r = _collect_ablation_pass(model, tokenizer, adapter, r_texts, device, token_type_map, horizons, bands["early"], r_means, "early", emit_events, model_id, "R")
    _clear_mem(device)
    print("  early mean-blend N")
    early_n = _collect_ablation_pass(model, tokenizer, adapter, n_texts, device, token_type_map, horizons, bands["early"], n_means, "early", emit_events, model_id, "N")
    _clear_mem(device)
    print("  late mean-blend R")
    late_r = _collect_ablation_pass(model, tokenizer, adapter, r_texts, device, token_type_map, horizons, bands["late"], r_means, "late", emit_events, model_id, "R")
    _clear_mem(device)
    print("  late mean-blend N")
    late_n = _collect_ablation_pass(model, tokenizer, adapter, n_texts, device, token_type_map, horizons, bands["late"], n_means, "late", emit_events, model_id, "N")
    _clear_mem(device)

    print("  computing B1 CAI tables")
    result = {
        "task": "B1_logprob_cai_target_type",
        "model": model_id,
        "short_model": short,
        "domain_pair": "GSM8K_vs_Wikitext",
        "operator": "mean_blend",
        "alpha": ALPHA,
        "n_layers": n_layers,
        "bands": bands,
        "n_R": len(r_texts),
        "n_N": len(n_texts),
        "horizons": horizons,
        "bootstrap_resamples": n_boot,
        "results": _compute_b1(ctrl_r, ctrl_n, early_r, early_n, late_r, late_n, horizons, n_boot),
    }

    out_path = OUTPUT_DIR / f"{short}_b1_logprob_target_type.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"  saved {out_path}")
    _print_b1_summary(result)

    del model, tokenizer, loaded
    _clear_mem(device)
    return result


def _print_b1_summary(result: Dict):
    h3 = result["results"].get("H3", {})
    for metric in ("top1", "logprob"):
        if metric not in h3:
            continue
        by_type = h3[metric]["by_target_type"]
        pieces = []
        for t in ("pooled", "ws", "content", "nonws"):
            d = by_type.get(t, {})
            val = d.get("cai")
            if val is None:
                pieces.append(f"{t}=NA")
            else:
                pieces.append(f"{t}={val:+.4f}")
        print(f"    H3 {metric}: " + ", ".join(pieces))


def _get_lm_head_and_norm(model):
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and hasattr(model, "embed_out"):
        lm_head = model.embed_out
    final_norm = None
    for attr in ("model.norm", "transformer.ln_f", "gpt_neox.final_layer_norm", "model.final_layernorm", "norm"):
        try:
            obj = model
            for part in attr.split("."):
                obj = getattr(obj, part)
            final_norm = obj
            break
        except AttributeError:
            continue
    if lm_head is None:
        raise RuntimeError("Could not locate lm_head for logit-lens readout.")
    return lm_head, final_norm


def _append_lens_score(bucket: Dict, layer: int, horizon: int, target_type: str, metric: str, value: Optional[float]):
    if value is None:
        return
    bucket[str(layer)][f"H{horizon}_{target_type}_{metric}"].append(float(value))


def _score_type_from_position_metrics(
    targets_cpu: torch.Tensor,
    token_type_map: Dict[int, str],
    top1_cpu: torch.Tensor,
    target_lp_cpu: torch.Tensor,
    rank_cpu: torch.Tensor,
    margin_cpu: torch.Tensor,
    target_type: str,
    metric: str,
):
    if target_type == "pooled":
        mask = torch.ones(targets_cpu.numel(), dtype=torch.bool)
    elif target_type == "nonws":
        type_ids = [_target_type_short(token_type_map, int(t)) for t in targets_cpu]
        mask = torch.tensor([t != "ws" for t in type_ids], dtype=torch.bool)
    else:
        type_ids = [_target_type_short(token_type_map, int(t)) for t in targets_cpu]
        mask = torch.tensor([t == target_type for t in type_ids], dtype=torch.bool)
    total = int(mask.sum().item())
    if total <= 0:
        return None
    if metric == "top1":
        return float(top1_cpu[mask].float().mean().item())
    if metric == "logprob":
        return float(target_lp_cpu[mask].float().mean().item())
    if metric == "rank":
        return float(rank_cpu[mask].float().mean().item())
    if metric == "margin":
        return float(margin_cpu[mask].float().mean().item())
    raise ValueError(metric)


def _lens_domain_pass(
    model,
    tokenizer,
    adapter,
    texts: List[str],
    device,
    token_type_map: Dict[int, str],
    horizons: List[int],
    domain_label: str,
):
    base = adapter.get_base_model(model)
    n_layers = len(adapter.get_layers(base))
    lm_head, final_norm = _get_lm_head_and_norm(model)
    collector = HiddenStateCollector(model, adapter)
    collector.register()
    bucket = defaultdict(lambda: defaultdict(list))
    type_counts = {f"H{k}": {t: 0 for t in TYPE_ORDER} for k in horizons}

    try:
        for seq_idx, text in enumerate(texts):
            collector.clear()
            input_ids = _tokenize(tokenizer, text, device)
            T = int(input_ids.shape[1])
            if T <= min(horizons):
                continue
            ids_cpu = input_ids[0].detach().cpu()
            with torch.inference_mode():
                model(input_ids)

            for k in horizons:
                targets_cpu = ids_cpu[k:T]
                for tid in targets_cpu.tolist():
                    type_counts[f"H{k}"][_target_type_short(token_type_map, int(tid))] += 1

            for layer_idx in range(n_layers):
                h = collector.hidden_states.get(layer_idx)
                if h is None:
                    continue
                max_valid = T - min(horizons)
                h_seq = h[0][:max_valid]
                with torch.inference_mode():
                    h_readout = final_norm(h_seq) if final_norm is not None else h_seq
                    logits = lm_head(h_readout)

                for k in horizons:
                    n_valid = T - k
                    if n_valid <= 0:
                        continue
                    targets_device = input_ids[0, k:k + n_valid]
                    targets_cpu = ids_cpu[k:k + n_valid]
                    top1, target_lp, rank, margin = _position_metrics(logits[:n_valid], targets_device)
                    for target_type in ("pooled", *TYPE_ORDER, "nonws"):
                        for metric in ("top1", "logprob", "rank", "margin"):
                            val = _score_type_from_position_metrics(
                                targets_cpu, token_type_map, top1, target_lp, rank, margin, target_type, metric
                            )
                            _append_lens_score(bucket, layer_idx, k, target_type, metric, val)
                del logits, h_seq

            del input_ids
            collector.clear()
            if (seq_idx + 1) % 20 == 0:
                print(f"    lens {domain_label}: {seq_idx + 1}/{len(texts)}", file=sys.stderr)
                _clear_mem(device)
    finally:
        collector.remove()
    return bucket, type_counts


def _domain_diff_with_ci(r_vals: List[float], n_vals: List[float], n_boot: int):
    if min(len(r_vals), len(n_vals)) < 10:
        return {"diff": None, "ci": None, "n_R": len(r_vals), "n_N": len(n_vals), "note": "insufficient target-type support"}
    r = np.array(r_vals)
    n = np.array(n_vals)
    diff = float(np.mean(r) - np.mean(n))
    boot = []
    for _ in range(n_boot):
        ir = RNG.integers(0, len(r), len(r))
        inn = RNG.integers(0, len(n), len(n))
        boot.append(float(np.mean(r[ir]) - np.mean(n[inn])))
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return {"diff": diff, "ci": [lo, hi], "excl_zero": bool(lo > 0 or hi < 0), "n_R": len(r_vals), "n_N": len(n_vals)}


def _type_weights_from_counts(counts: Dict[str, Dict[str, int]], horizon: int):
    raw = counts.get(f"H{horizon}", {})
    total = sum(raw.get(t, 0) for t in TYPE_ORDER)
    if total <= 0:
        return {t: 0.0 for t in TYPE_ORDER}
    return {t: raw.get(t, 0) / total for t in TYPE_ORDER}


def _compute_b2(r_bucket: Dict, n_bucket: Dict, r_counts: Dict, n_counts: Dict, n_layers: int, horizons: List[int], n_boot: int):
    out = {"layers": {}, "band_summary": {}}
    for layer in range(n_layers):
        layer_key = str(layer)
        out["layers"][layer_key] = {}
        for k in horizons:
            h_key = f"H{k}"
            out["layers"][layer_key][h_key] = {}
            for metric in ("top1", "logprob", "rank", "margin"):
                metric_out = {}
                for target_type in ("pooled", *TYPE_ORDER, "nonws"):
                    key = f"H{k}_{target_type}_{metric}"
                    metric_out[target_type] = _domain_diff_with_ci(
                        r_bucket[layer_key].get(key, []),
                        n_bucket[layer_key].get(key, []),
                        n_boot,
                    )
                out["layers"][layer_key][h_key][metric] = metric_out

    third = n_layers // 3
    bands = {
        "early": range(0, third),
        "mid": range(third, 2 * third),
        "late": range(2 * third, n_layers),
    }
    for k in horizons:
        h_key = f"H{k}"
        out["band_summary"][h_key] = {}
        r_w = _type_weights_from_counts(r_counts, k)
        n_w = _type_weights_from_counts(n_counts, k)
        for metric in ("top1", "logprob", "rank", "margin"):
            out["band_summary"][h_key][metric] = {}
            for band_name, layer_range in bands.items():
                band_out = {}
                for target_type in ("pooled", *TYPE_ORDER, "nonws"):
                    vals = [
                        out["layers"][str(l)][h_key][metric][target_type]["diff"]
                        for l in layer_range
                        if out["layers"][str(l)][h_key][metric][target_type]["diff"] is not None
                    ]
                    band_out[target_type] = None if not vals else float(np.mean(vals))
                typed_vals = {}
                for t in TYPE_ORDER:
                    source_type = t
                    vals = [
                        out["layers"][str(l)][h_key][metric][source_type]["diff"]
                        for l in layer_range
                        if out["layers"][str(l)][h_key][metric][source_type]["diff"] is not None
                    ]
                    typed_vals[t] = None if not vals else float(np.mean(vals))
                if all(typed_vals.get(t) is not None for t in TYPE_ORDER):
                    band_out["reference_reweighted"] = float(sum(n_w[t] * typed_vals[t] for t in TYPE_ORDER))
                    nonws_total = sum(r_w[t] for t in NONWS_TYPES)
                    band_out["nonws_reweighted"] = (
                        None if nonws_total <= 0 else float(sum((r_w[t] / nonws_total) * typed_vals[t] for t in NONWS_TYPES))
                    )
                out["band_summary"][h_key][metric][band_name] = band_out
        out["band_summary"][h_key]["target_type_weights"] = {"reasoning": r_w, "nonreasoning": n_w}
    return out


def run_b2(model_id: str, n_seqs: int, horizons: List[int], n_boot: int):
    short = _short_model(model_id)
    print(f"\n{'=' * 72}\nB2 non-CAI logit-lens target-type audit: {short}\n{'=' * 72}")
    loaded = load_model_and_tokenizer(model_id)
    model, tokenizer, device = loaded.model, loaded.tokenizer, loaded.device
    model.eval()
    adapter = resolve_adapter(model)
    n_layers = len(adapter.get_layers(adapter.get_base_model(model)))
    token_type_map = _build_token_type_map(tokenizer)
    r_texts, n_texts = _load_primary_texts(tokenizer, n_seqs)
    print(f"  matched sequences: R={len(r_texts)} N={len(n_texts)}; layers={n_layers}")

    print("  logit-lens pass R")
    r_bucket, r_counts = _lens_domain_pass(model, tokenizer, adapter, r_texts, device, token_type_map, horizons, "R")
    _clear_mem(device)
    print("  logit-lens pass N")
    n_bucket, n_counts = _lens_domain_pass(model, tokenizer, adapter, n_texts, device, token_type_map, horizons, "N")
    _clear_mem(device)

    result = {
        "task": "B2_non_cai_logit_lens_target_type",
        "model": model_id,
        "short_model": short,
        "domain_pair": "GSM8K_vs_Wikitext",
        "readout": "residual_stream_logit_lens",
        "n_layers": n_layers,
        "n_R": len(r_texts),
        "n_N": len(n_texts),
        "horizons": horizons,
        "bootstrap_resamples": n_boot,
        "results": _compute_b2(r_bucket, n_bucket, r_counts, n_counts, n_layers, horizons, n_boot),
    }
    out_path = OUTPUT_DIR / f"{short}_b2_logit_lens_target_type.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"  saved {out_path}")
    _print_b2_summary(result)

    del model, tokenizer, loaded
    _clear_mem(device)
    return result


def _print_b2_summary(result: Dict):
    for h_key in ("H1", "H3"):
        if h_key not in result["results"]["band_summary"]:
            continue
        top1 = result["results"]["band_summary"][h_key]["top1"]
        late = top1.get("late", {})
        print(
            f"    {h_key} top1 late diff: "
            f"pooled={late.get('pooled')}, ws={late.get('ws')}, "
            f"content={late.get('content')}, nonws={late.get('nonws')}"
        )


def _sample_derangement(n: int, rng: np.random.RandomState):
    order = np.arange(n)
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == order):
            return perm.tolist()


def _score_texts_h1(model, tokenizer, texts: List[str], device, token_type_map: Dict[int, str], label: str):
    print(f"    {label}")
    out = []
    for seq_idx, text in enumerate(texts):
        input_ids = _tokenize(tokenizer, text, device)
        with torch.inference_mode():
            logits = model(input_ids).logits[0]
        ids_cpu = input_ids[0].detach().cpu()
        seq_result = {"seq_idx": seq_idx, "n_tokens": int(input_ids.shape[1])}
        _init_seq_fields(seq_result, 1)
        n_valid = input_ids.shape[1] - 1
        if n_valid > 0:
            targets_device = input_ids[0, 1:1 + n_valid]
            targets_cpu = ids_cpu[1:1 + n_valid]
            top1, target_lp, rank, margin = _position_metrics(logits[:n_valid], targets_device)
            _add_metric_fields(seq_result, 1, targets_cpu, token_type_map, top1, target_lp, rank, margin)
        out.append(seq_result)
        del logits, input_ids
        if (seq_idx + 1) % 25 == 0:
            print(f"      {seq_idx + 1}/{len(texts)}", file=sys.stderr)
            _clear_mem(device)
    return out


def _patch_texts_h1(
    model,
    tokenizer,
    adapter,
    texts: List[str],
    replacement_texts: List[str],
    replacement_indices: List[int],
    device,
    token_type_map: Dict[int, str],
    target_layers: List[int],
    label: str,
):
    print(f"    {label}")
    out = []
    for seq_idx, text in enumerate(texts):
        repl_text = replacement_texts[replacement_indices[seq_idx]]
        repl_states = _collect_layer_hidden(model, tokenizer, adapter, repl_text, device, target_layers)
        ablator = ActivationPatchAblator(model, adapter, target_layers, repl_states, alpha=ALPHA)
        ablator.register()
        try:
            input_ids = _tokenize(tokenizer, text, device)
            with torch.inference_mode():
                logits = model(input_ids).logits[0]
            ids_cpu = input_ids[0].detach().cpu()
            seq_result = {"seq_idx": seq_idx, "n_tokens": int(input_ids.shape[1])}
            _init_seq_fields(seq_result, 1)
            n_valid = input_ids.shape[1] - 1
            if n_valid > 0:
                targets_device = input_ids[0, 1:1 + n_valid]
                targets_cpu = ids_cpu[1:1 + n_valid]
                top1, target_lp, rank, margin = _position_metrics(logits[:n_valid], targets_device)
                _add_metric_fields(seq_result, 1, targets_cpu, token_type_map, top1, target_lp, rank, margin)
            out.append(seq_result)
            del logits, input_ids, repl_states
        finally:
            ablator.remove()
        if (seq_idx + 1) % 25 == 0:
            print(f"      {seq_idx + 1}/{len(texts)}", file=sys.stderr)
            _clear_mem(device)
    return out


def _patch_effect(ctrl_r, ctrl_n, patch_r, patch_n, metric: str, target_type: str, n_boot: int):
    r_ctrl, r_patch, _ = _domain_triplets(ctrl_r, patch_r, patch_r, 1, metric, target_type)
    n_ctrl, n_patch, _ = _domain_triplets(ctrl_n, patch_n, patch_n, 1, metric, target_type)
    if min(len(r_ctrl), len(n_ctrl)) < 10:
        return {"effect": None, "ci": None, "n_R": int(len(r_ctrl)), "n_N": int(len(n_ctrl)), "note": "insufficient target-type support"}
    effect = float(np.mean(r_ctrl - r_patch) - np.mean(n_ctrl - n_patch))
    boot = []
    for _ in range(n_boot):
        ir = RNG.integers(0, len(r_ctrl), len(r_ctrl))
        inn = RNG.integers(0, len(n_ctrl), len(n_ctrl))
        boot.append(float(np.mean(r_ctrl[ir] - r_patch[ir]) - np.mean(n_ctrl[inn] - n_patch[inn])))
    boot = np.array(boot)
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return {
        "effect": effect,
        "ci": [lo, hi],
        "pass_positive": bool(lo > 0),
        "pass_negative": bool(hi < 0),
        "n_R": int(len(r_ctrl)),
        "n_N": int(len(n_ctrl)),
        "raw_components": {
            "ctrl_R": float(np.mean(r_ctrl)),
            "ctrl_N": float(np.mean(n_ctrl)),
            "patch_R": float(np.mean(r_patch)),
            "patch_N": float(np.mean(n_patch)),
            "damage_R": float(np.mean(r_ctrl - r_patch)),
            "damage_N": float(np.mean(n_ctrl - n_patch)),
        },
    }


def run_b4(model_id: str, n_seqs: int, n_boot: int):
    short = _short_model(model_id)
    print(f"\n{'=' * 72}\nB4 activation patching target-type uncertainty: {short}\n{'=' * 72}")
    loaded = load_model_and_tokenizer(model_id)
    model, tokenizer, device = loaded.model, loaded.tokenizer, loaded.device
    model.eval()
    adapter = resolve_adapter(model)
    n_layers = len(adapter.get_layers(adapter.get_base_model(model)))
    bands = get_bands(n_layers)
    early_layers = bands["early"]
    token_type_map = _build_token_type_map(tokenizer)
    r_texts, n_texts = _load_primary_texts(tokenizer, n_seqs)
    n_use = min(len(r_texts), len(n_texts))
    r_texts, n_texts = r_texts[:n_use], n_texts[:n_use]
    print(f"  matched sequences: R={len(r_texts)} N={len(n_texts)}; early_layers={early_layers[0]}-{early_layers[-1]}")

    rng_rs = np.random.RandomState(42)
    same_derange = _sample_derangement(n_use, rng_rs)
    cross_idx = list(range(n_use))

    ctrl_r = _score_texts_h1(model, tokenizer, r_texts, device, token_type_map, "control R")
    ctrl_n = _score_texts_h1(model, tokenizer, n_texts, device, token_type_map, "control N")
    same_r = _patch_texts_h1(model, tokenizer, adapter, r_texts, r_texts, same_derange, device, token_type_map, early_layers, "same-domain R<-R")
    same_n = _patch_texts_h1(model, tokenizer, adapter, n_texts, n_texts, same_derange, device, token_type_map, early_layers, "same-domain N<-N")
    cross_r = _patch_texts_h1(model, tokenizer, adapter, r_texts, n_texts, cross_idx, device, token_type_map, early_layers, "cross-domain R<-N")
    cross_n = _patch_texts_h1(model, tokenizer, adapter, n_texts, r_texts, cross_idx, device, token_type_map, early_layers, "cross-domain N<-R")

    results = {}
    for metric in ("top1", "logprob", "rank", "margin"):
        results[metric] = {}
        for target_type in ("pooled", *TYPE_ORDER, "nonws"):
            same = _patch_effect(ctrl_r, ctrl_n, same_r, same_n, metric, target_type, n_boot)
            cross = _patch_effect(ctrl_r, ctrl_n, cross_r, cross_n, metric, target_type, n_boot)
            results[metric][target_type] = {
                "same_domain": same,
                "cross_domain": cross,
                "cross_minus_same": (
                    None if same.get("effect") is None or cross.get("effect") is None
                    else float(cross["effect"] - same["effect"])
                ),
            }

    result = {
        "task": "B4_patching_target_type_uncertainty",
        "model": model_id,
        "short_model": short,
        "domain_pair": "GSM8K_vs_Wikitext",
        "operator": "activation_patching_alpha_blend",
        "alpha": ALPHA,
        "n_layers": n_layers,
        "early_band": early_layers,
        "n_R": len(r_texts),
        "n_N": len(n_texts),
        "bootstrap_resamples": n_boot,
        "results": results,
    }
    out_path = OUTPUT_DIR / f"{short}_b4_patching_target_type_ci.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"  saved {out_path}")
    for metric in ("top1", "logprob"):
        pieces = []
        for target_type in ("pooled", "ws", "content", "nonws"):
            same = results[metric][target_type]["same_domain"].get("effect")
            cross = results[metric][target_type]["cross_domain"].get("effect")
            pieces.append(f"{target_type}: same={None if same is None else round(same, 4)}, cross={None if cross is None else round(cross, 4)}")
        print(f"    H1 {metric}: " + "; ".join(pieces))

    del model, tokenizer, loaded
    _clear_mem(device)
    return result


def _refresh_paper_core():
    b1 = []
    b2 = []
    b4 = []
    b3_path = PAPER_CORE_DIR / "beyond_cai_b3_operator_horizon_grid.json"
    b5_path = PAPER_CORE_DIR / "beyond_cai_b5_domain_pair_validation.json"
    for path in sorted(OUTPUT_DIR.glob("*_b1_logprob_target_type.json")):
        b1.append(json.loads(path.read_text()))
    for path in sorted(OUTPUT_DIR.glob("*_b2_logit_lens_target_type.json")):
        b2.append(json.loads(path.read_text()))
    for path in sorted(OUTPUT_DIR.glob("*_b4_patching_target_type_ci.json")):
        b4.append(json.loads(path.read_text()))

    if b1:
        (PAPER_CORE_DIR / "beyond_cai_b1_logprob_target_type.json").write_text(json.dumps({
            "description": "B1 logprob/top-1 CAI split by target type for beyond-CAI validation.",
            "rows": b1,
        }, indent=2))
    if b2:
        (PAPER_CORE_DIR / "beyond_cai_b2_logit_lens_target_type.json").write_text(json.dumps({
            "description": "B2 non-CAI logit-lens target-type audit.",
            "rows": b2,
        }, indent=2))
    if b4:
        (PAPER_CORE_DIR / "beyond_cai_b4_patching_target_type_ci.json").write_text(json.dumps({
            "description": "B4 activation patching with target-type uncertainty.",
            "rows": b4,
        }, indent=2))

    summary = {
        "b1_models": [r["short_model"] for r in b1],
        "b2_models": [r["short_model"] for r in b2],
        "b4_models": [r["short_model"] for r in b4],
        "b3_available": b3_path.exists(),
        "b5_available": b5_path.exists(),
        "gate_status": {
            "G1_logprob_cai_target_type_3_primary": len([r for r in b1 if r["short_model"] in [_short_model(m) for m in PRIMARY_MODELS]]) >= 3,
            "G2_non_cai_lens_3_primary": len([r for r in b2 if r["short_model"] in [_short_model(m) for m in PRIMARY_MODELS]]) >= 3,
            "G3_independent_intervention_target_type_uncertainty": len(b4) >= 1,
            "G4_extra_domain_pair_boundary_or_prediction": b5_path.exists(),
        },
    }
    (PAPER_CORE_DIR / "beyond_cai_summary.json").write_text(json.dumps(summary, indent=2))


def _select_models(model_filter: Optional[str]):
    if not model_filter:
        return PRIMARY_MODELS
    return [m for m in PRIMARY_MODELS if model_filter.lower() in m.lower()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", default="B1", help="Comma-separated subset: B1,B2,B4")
    parser.add_argument("--model", default=None, help="Substring filter over primary model ids.")
    parser.add_argument("--n-seqs", type=int, default=200)
    parser.add_argument("--horizons", default="1,3,5")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--emit-events", action="store_true")
    args = parser.parse_args()

    experiments = {x.strip().upper() for x in args.experiments.split(",") if x.strip()}
    horizons = [int(x) for x in args.horizons.split(",") if x.strip()]
    models = _select_models(args.model)
    if not models:
        raise SystemExit(f"No primary models matched --model={args.model!r}")

    print(f"Experiments: {sorted(experiments)}")
    print(f"Models: {models}")
    print(f"n_seqs={args.n_seqs}, horizons={horizons}, n_boot={args.n_boot}")

    for model_id in models:
        if "B1" in experiments:
            run_b1(model_id, args.n_seqs, horizons, args.n_boot, args.emit_events)
        if "B2" in experiments:
            run_b2(model_id, args.n_seqs, horizons, args.n_boot)
        if "B4" in experiments:
            run_b4(model_id, args.n_seqs, args.n_boot)
        _refresh_paper_core()

    _refresh_paper_core()
    print("Done. Paper-core outputs refreshed.")


if __name__ == "__main__":
    main()
