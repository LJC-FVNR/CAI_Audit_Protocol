"""Run the held-out domain-pair audit selected from tokenizer-only risk scans.

The script evaluates the frozen domain pairs with the anchor model and writes the public held-out audit summary.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "paper_core"
OUT_DIR = ROOT / "results/raw" / "run_heldout_domain_pair_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from scan_domain_pair_risk import LOADERS, length_match  # noqa: E402
from run_h1_content_effect import (  # noqa: E402
    ALPHA,
    _build_token_type_map,
    _clear_mem,
    _compute_cai_suite,
    _extended_ablation_pass,
    _extended_control_pass,
    _interaction_test,
    _metric_from_results,
    _run_mild_resampling_pass,
    get_bands,
    load_model_and_tokenizer,
    resolve_adapter,
)

TARGET_METRICS = (
    "top1",
    "logprob",
    "content_top1",
    "ws_top1",
    "num_top1",
    "punct_top1",
    "func_top1",
    "nonws_top1",
)

TARGET_TYPE_TO_METRIC = {
    "whitespace": "ws_top1",
    "content_word": "content_top1",
    "number": "num_top1",
    "punctuation": "punct_top1",
    "function_word": "func_top1",
}


def short_model_name(model_id: str) -> str:
    return model_id.split("/")[-1]


def load_pair_texts(tokenizer, r_domain: str, n_domain: str, target: int) -> Tuple[List[str], List[str]]:
    r_raw = LOADERS[r_domain](tokenizer, n=target + 250, seed=42)
    n_raw = LOADERS[n_domain](tokenizer, n=target + 250, seed=42)
    r_matched, n_matched = length_match(r_raw, n_raw, target=target)
    n_use = min(len(r_matched), len(n_matched), target)
    return [s["text"] for s in r_matched[:n_use]], [s["text"] for s in n_matched[:n_use]]


def component_arrays(ctrl_r, ctrl_n, early_r, early_n, late_r, late_n,
                     horizon: int, metric: str):
    cr = _metric_from_results(ctrl_r, horizon, metric)
    cn = _metric_from_results(ctrl_n, horizon, metric)
    er = _metric_from_results(early_r, horizon, metric)
    en = _metric_from_results(early_n, horizon, metric)
    lr = _metric_from_results(late_r, horizon, metric)
    ln = _metric_from_results(late_n, horizon, metric)
    valid = [
        i for i in range(len(cr))
        if cr[i] is not None and er[i] is not None and lr[i] is not None
    ]
    valid_n = [
        i for i in range(len(cn))
        if cn[i] is not None and en[i] is not None and ln[i] is not None
    ]
    return (
        np.array([cr[i] for i in valid], dtype=float),
        np.array([cn[i] for i in valid_n], dtype=float),
        np.array([er[i] for i in valid], dtype=float),
        np.array([en[i] for i in valid_n], dtype=float),
        np.array([lr[i] for i in valid], dtype=float),
        np.array([ln[i] for i in valid_n], dtype=float),
    )


def cai_from_arrays(arrays) -> Optional[float]:
    cr, cn, er, en, lr, ln = arrays
    if min(len(cr), len(cn), len(er), len(en), len(lr), len(ln)) < 10:
        return None
    return float((np.mean(cr - er) - np.mean(cn - en))
                 - (np.mean(cr - lr) - np.mean(cn - ln)))


def bootstrap_interaction(mb, rs, n_boot: int = 2000) -> Dict:
    comps = {
        "mb_h3_ws": component_arrays(
            mb["ctrl_r"], mb["ctrl_n"], mb["early_r"], mb["early_n"],
            mb["late_r"], mb["late_n"], 3, "ws_top1"),
        "mb_h3_content": component_arrays(
            mb["ctrl_r"], mb["ctrl_n"], mb["early_r"], mb["early_n"],
            mb["late_r"], mb["late_n"], 3, "content_top1"),
        "rs_h1_ws": component_arrays(
            rs["ctrl_r"], rs["ctrl_n"], rs["early_r"], rs["early_n"],
            rs["late_r"], rs["late_n"], 1, "ws_top1"),
        "rs_h1_content": component_arrays(
            rs["ctrl_r"], rs["ctrl_n"], rs["early_r"], rs["early_n"],
            rs["late_r"], rs["late_n"], 1, "content_top1"),
    }
    point = {k: cai_from_arrays(v) for k, v in comps.items()}
    if any(v is None for v in point.values()):
        return {"I": None, "ci": None, "p": None, "component_cai": point}

    obs = (
        point["mb_h3_ws"] - point["mb_h3_content"]
        - point["rs_h1_ws"] + point["rs_h1_content"]
    )
    rng = np.random.default_rng(42)

    def boot_cai(arrays) -> float:
        cr, cn, er, en, lr, ln = arrays
        ir = rng.integers(0, len(cr), len(cr))
        inn = rng.integers(0, len(cn), len(cn))
        return float((np.mean(cr[ir] - er[ir]) - np.mean(cn[inn] - en[inn]))
                     - (np.mean(cr[ir] - lr[ir]) - np.mean(cn[inn] - ln[inn])))

    draws = []
    for _ in range(n_boot):
        draws.append(
            boot_cai(comps["mb_h3_ws"]) - boot_cai(comps["mb_h3_content"])
            - boot_cai(comps["rs_h1_ws"]) + boot_cai(comps["rs_h1_content"])
        )
    draws = np.array(draws, dtype=float)
    return {
        "I": round(obs, 6),
        "ci": [round(float(np.percentile(draws, 2.5)), 6),
               round(float(np.percentile(draws, 97.5)), 6)],
        "p": round(float(np.mean(draws <= 0)), 6),
        "component_cai": {k: round(float(v), 6) for k, v in point.items()},
    }


def p_display(p: Optional[float], n_boot: int) -> Optional[str]:
    if p is None:
        return None
    if p == 0:
        return f"<{1 / n_boot:.0e}"
    return f"{p:.4f}"


def anchor_scan_entry(scan: Dict, pair_id: str, model_short: str) -> Optional[Dict]:
    for pair in scan.get("candidate_pairs", []):
        if pair.get("pair_id") == pair_id:
            return pair.get("by_tokenizer", {}).get(model_short)
    return None


def mixture_estimates(mean_blend_cai: Dict, scan_entry: Optional[Dict]) -> Dict:
    cells = {
        "whitespace": mean_blend_cai.get("H3_ws_top1", {}).get("cai"),
        "content_word": mean_blend_cai.get("H3_content_top1", {}).get("cai"),
        "number": mean_blend_cai.get("H3_num_top1", {}).get("cai"),
        "punctuation": mean_blend_cai.get("H3_punct_top1", {}).get("cai"),
        "function_word": mean_blend_cai.get("H3_func_top1", {}).get("cai"),
    }
    if scan_entry is None:
        return {
            "H3_mean_blend_by_target_type": cells,
            "whitespace_excluded": None,
            "reference_reweighted": None,
            "mixture_source": None,
        }
    r_dist = scan_entry["R"]["target_type_distribution"]
    n_dist = scan_entry["N"]["target_type_distribution"]
    valid_nonws = [k for k, v in cells.items() if k != "whitespace" and v is not None]
    denom = sum(float(r_dist.get(k, 0.0)) for k in valid_nonws)
    ws_excl = None
    if denom > 0:
        ws_excl = sum(float(r_dist.get(k, 0.0)) / denom * float(cells[k])
                      for k in valid_nonws)
    ref_keys = [k for k, v in cells.items() if v is not None]
    ref = sum(float(n_dist.get(k, 0.0)) * float(cells[k]) for k in ref_keys)
    return {
        "H3_mean_blend_by_target_type": cells,
        "whitespace_excluded": round(float(ws_excl), 6) if ws_excl is not None else None,
        "reference_reweighted": round(float(ref), 6),
        "mixture_source": "candidate-scan target-type distributions",
    }


def classify_observed(predicted: str, summary: Dict) -> Tuple[str, str, str]:
    I = summary.get("audit_I")
    pooled = summary.get("pooled_H3_mean_blend_CAI")
    ws_cell = summary.get("H3_mean_blend_by_target_type", {}).get("whitespace")
    content_cell = summary.get("H3_mean_blend_by_target_type", {}).get("content_word")
    ws_excl = summary.get("whitespace_excluded")
    if I is None:
        return "incomplete", "miss", "insufficient conditional cells"

    if predicted == "boundary":
        if abs(I) < 0.35 or (ws_excl is not None and abs(ws_excl) < abs(ws_cell or 0)):
            return "boundary", "not_scored_boundary", "structural pair produced mixed or attenuated audit outcome"
        return "high", "partial", "boundary pair produced high-risk-like audit outcome"

    if I >= 0.35 and (ws_cell or 0) > max(content_cell or -999, 0):
        observed = "high"
    elif abs(I) <= 0.20 and (pooled is None or abs(pooled) <= 0.08):
        observed = "low"
    else:
        observed = "medium"

    if observed == predicted:
        verdict = "match"
    elif predicted == "ambiguous":
        verdict = "not_scored_boundary"
    elif observed == "medium" and predicted in {"high", "low"}:
        verdict = "partial"
    else:
        verdict = "miss"
    return observed, verdict, f"observed={observed}, predicted={predicted}, I={I:+.4f}"


def run_pair(model, tokenizer, adapter, device, bands, token_type_map,
             selection_pair: Dict, scan: Dict, n_seqs: int, n_boot: int) -> Dict:
    pair_id = selection_pair["pair_id"]
    print(f"\n== Held-out audit {pair_id} ==", flush=True)
    r_texts, n_texts = load_pair_texts(
        tokenizer, selection_pair["R_domain"], selection_pair["N_domain"], n_seqs)
    n_use = min(len(r_texts), len(n_texts))
    r_texts, n_texts = r_texts[:n_use], n_texts[:n_use]
    print(f"  matched sequences: R={len(r_texts)} N={len(n_texts)}", flush=True)
    if n_use < 50:
        raise RuntimeError(f"insufficient matched sequences for {pair_id}: {n_use}")

    print("  control R", flush=True)
    r_means, _r_stds, ctrl_r = _extended_control_pass(
        model, tokenizer, adapter, r_texts, device, token_type_map, max_horizon=3)
    _clear_mem(device)
    print("  control N", flush=True)
    n_means, _n_stds, ctrl_n = _extended_control_pass(
        model, tokenizer, adapter, n_texts, device, token_type_map, max_horizon=3)
    _clear_mem(device)

    mb = {}
    for band_name in ("early", "late"):
        for dom, texts, means, lbl in (
            ("R", r_texts, r_means, "R"),
            ("N", n_texts, n_means, "N"),
        ):
            print(f"  mean-blend {band_name} {lbl}", flush=True)
            cfg = {"type": "mean_blend", "layers": bands[band_name],
                   "pos_means": means, "alpha": ALPHA}
            mb[f"{band_name}_{dom}"] = _extended_ablation_pass(
                model, tokenizer, adapter, texts, device, token_type_map, cfg,
                max_horizon=3)
            _clear_mem(device)

    rs = {}
    for band_name in ("early", "late"):
        for dom, texts, repl, lbl in (
            ("R", r_texts, r_texts, "R"),
            ("N", n_texts, n_texts, "N"),
        ):
            print(f"  mild-resample {band_name} {lbl}", flush=True)
            rs[f"{band_name}_{dom}"] = _run_mild_resampling_pass(
                model, tokenizer, adapter, device, texts, bands[band_name],
                repl, token_type_map, alpha=ALPHA, max_horizon=3)
            _clear_mem(device)

    mean_blend_cai = _compute_cai_suite(
        ctrl_r, ctrl_n, mb["early_R"], mb["early_N"], mb["late_R"], mb["late_N"],
        horizons=(1, 3), metrics=TARGET_METRICS)
    mild_resampling_cai = _compute_cai_suite(
        ctrl_r, ctrl_n, rs["early_R"], rs["early_N"], rs["late_R"], rs["late_N"],
        horizons=(1, 3), metrics=TARGET_METRICS)

    quick_interaction = _interaction_test(
        mean_blend_cai.get("H3_ws_top1", {}).get("cai", 0) or 0,
        mean_blend_cai.get("H3_content_top1", {}).get("cai", 0) or 0,
        mild_resampling_cai.get("H1_ws_top1", {}).get("cai", 0) or 0,
        mild_resampling_cai.get("H1_content_top1", {}).get("cai", 0) or 0)
    boot_I = bootstrap_interaction(
        {
            "ctrl_r": ctrl_r, "ctrl_n": ctrl_n,
            "early_r": mb["early_R"], "early_n": mb["early_N"],
            "late_r": mb["late_R"], "late_n": mb["late_N"],
        },
        {
            "ctrl_r": ctrl_r, "ctrl_n": ctrl_n,
            "early_r": rs["early_R"], "early_n": rs["early_N"],
            "late_r": rs["late_R"], "late_n": rs["late_N"],
        },
        n_boot=n_boot,
    )

    model_short = short_model_name(model.config.name_or_path)
    scan_entry = anchor_scan_entry(scan, pair_id, model_short)
    mixtures = mixture_estimates(mean_blend_cai, scan_entry)

    summary = {
        "pair_id": pair_id,
        "model": model.config.name_or_path,
        "predicted_region": selection_pair["predicted_region"],
        "pooled_H3_mean_blend_CAI": mean_blend_cai.get("H3_top1", {}).get("cai"),
        **mixtures,
        "audit_I": boot_I["I"],
        "audit_I_ci": boot_I["ci"],
        "audit_I_p_display": p_display(boot_I["p"], n_boot),
        "audit_I_components": boot_I["component_cai"],
        "quick_interaction_test": quick_interaction,
        "n_R": len(r_texts),
        "n_N": len(n_texts),
    }
    observed, verdict, interpretation = classify_observed(
        selection_pair["predicted_region"], summary)
    summary["observed_region"] = observed
    summary["prediction_result"] = verdict
    summary["interpretation"] = interpretation

    raw = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_pair": selection_pair,
        "n_layers": len(adapter.get_layers(adapter.get_base_model(model))),
        "bands": bands,
        "n_R": len(r_texts),
        "n_N": len(n_texts),
        "mean_blend_cai": mean_blend_cai,
        "mild_resampling_cai": mild_resampling_cai,
        "summary": summary,
    }
    return raw


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path,
                        default=CORE / "r2_domain_pair_preregistered_selection.json")
    parser.add_argument("--scan", type=Path,
                        default=CORE / "r2_domain_pair_candidate_scan.json")
    parser.add_argument("--out", type=Path,
                        default=CORE / "r2_heldout_domain_pair_audit.json")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--n-seqs", type=int, default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--pairs", type=str, default=None,
                        help="Comma-separated pair ids. Defaults to the frozen selection.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    selection = json.loads(args.selection.read_text())
    if not selection.get("selection_locked"):
        raise RuntimeError("Selection is not locked; refusing to run held-out audit.")
    scan = json.loads(args.scan.read_text())

    model_id = args.model or selection["anchor_model"]
    n_seqs = args.n_seqs or int(selection["target_sequences_per_side"])
    selected = selection["selected_pairs"]
    if args.pairs:
        keep = {p.strip() for p in args.pairs.split(",") if p.strip()}
        selected = [p for p in selected if p["pair_id"] in keep]
    if not selected:
        raise RuntimeError("No selected pairs to run.")

    print(f"Loading model {model_id}", flush=True)
    loaded = load_model_and_tokenizer(model_id)
    model, tokenizer, device = loaded.model, loaded.tokenizer, loaded.device
    model.eval()
    adapter = resolve_adapter(model)
    token_type_map = _build_token_type_map(tokenizer)
    n_layers = len(adapter.get_layers(adapter.get_base_model(model)))
    bands = get_bands(n_layers)
    print(f"Device={device}, layers={n_layers}, bands={bands}", flush=True)

    summaries = []
    raw_paths = []
    try:
        for sel_pair in selected:
            pair_id = sel_pair["pair_id"]
            raw_path = OUT_DIR / f"{pair_id}_{short_model_name(model_id)}.json"
            if raw_path.exists() and not args.force:
                print(f"Reusing existing {raw_path}", flush=True)
                raw = json.loads(raw_path.read_text())
            else:
                raw = run_pair(model, tokenizer, adapter, device, bands, token_type_map,
                               sel_pair, scan, n_seqs, args.n_boot)
                raw_path.write_text(json.dumps(raw, indent=2, default=str))
                print(f"  wrote {raw_path}", flush=True)
            summaries.append(raw["summary"])
            raw_paths.append(str(raw_path.relative_to(ROOT)))
    finally:
        del model, tokenizer
        _clear_mem(device)

    out = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_source": str(args.selection.relative_to(ROOT)),
        "candidate_scan_source": str(args.scan.relative_to(ROOT)),
        "model": model_id,
        "n_sequences_per_side_requested": n_seqs,
        "raw_output_paths": raw_paths,
        "heldout_pair_results": summaries,
        "domain_pair_level_note": (
            "These rows are held-out domain-pair outcomes selected from "
            "CPU-only tokenizer features before intervention runs."
        ),
    }
    args.out.write_text(json.dumps(out, indent=2, default=str))
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
