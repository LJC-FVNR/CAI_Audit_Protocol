"""Freeze the held-out domain-pair selection from the tokenizer-only risk scan.

The output records the selected pairs and selection rule used before intervention outcomes are inspected.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "paper_core"

DEFAULT_SELECTED = [
    "GSM8K_vs_TinyStories",
    "SQuAD_vs_AGNews",
    "AGNews_vs_Wikitext",
    "CodeSearchNetCode_vs_CodeSearchNetDocs",
    "TinyStories_vs_AGNews",
]

PAIR_RATIONALES = {
    "GSM8K_vs_TinyStories": (
        "Predicted high-risk prose pair. Keeps GSM8K answer-format pressure but "
        "uses a narrative reference rather than Wikitext, testing whether the "
        "high-risk pattern is Wikitext-specific."
    ),
    "SQuAD_vs_AGNews": (
        "Predicted low-risk QA/news pair using a new QA loader independent of "
        "HotpotQA. Tests whether low target-mixture asymmetry yields weak audit risk."
    ),
    "AGNews_vs_Wikitext": (
        "Predicted low-risk non-reasoning prose/prose baseline. This is a cheap "
        "sanity pair where a large whitespace artifact would be surprising."
    ),
    "CodeSearchNetCode_vs_CodeSearchNetDocs": (
        "Predicted structural boundary pair from the same source family. Tests "
        "whether code whitespace remains boundary-like when compared to code documentation."
    ),
    "TinyStories_vs_AGNews": (
        "Predicted ambiguous natural-language pair. Included as a stress test "
        "rather than a binary success case."
    ),
}


def means(pair: Dict) -> Dict:
    vals = [v for v in pair["by_tokenizer"].values()
            if "delta_ws_target_rate" in v]

    def avg(key: str):
        xs = [v[key] for v in vals if v.get(key) is not None]
        return round(sum(xs) / len(xs), 6) if xs else None

    return {
        "n_usable_tokenizers": len(vals),
        "mean_delta_ws_target_rate": avg("delta_ws_target_rate"),
        "mean_delta_chars_per_token": avg("delta_chars_per_token"),
        "mean_target_type_js_divergence": avg("target_type_js_divergence"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan", type=Path,
                        default=CORE / "r2_domain_pair_candidate_scan.json")
    parser.add_argument("--out", type=Path,
                        default=CORE / "r2_domain_pair_preregistered_selection.json")
    parser.add_argument("--selected", type=str, default=",".join(DEFAULT_SELECTED),
                        help="Comma-separated pair ids to freeze.")
    parser.add_argument("--anchor-model", type=str,
                        default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--fallback-model", type=str,
                        default="google/gemma-2-2b-it")
    args = parser.parse_args()

    scan = json.loads(args.scan.read_text())
    by_id = {p["pair_id"]: p for p in scan["candidate_pairs"]}
    selected_ids = [p.strip() for p in args.selected.split(",") if p.strip()]

    missing = [p for p in selected_ids if p not in by_id]
    if missing:
        raise KeyError(f"Selected pairs missing from scan: {missing}")

    selected_pairs: List[Dict] = []
    for pair_id in selected_ids:
        pair = by_id[pair_id]
        selected_pairs.append({
            "pair_id": pair_id,
            "R_domain": pair["R_domain"],
            "N_domain": pair["N_domain"],
            "predicted_region": pair["risk_region_pre_audit"],
            "structural_whitespace_flag": pair["structural_whitespace_flag"],
            "selection_rationale": PAIR_RATIONALES.get(pair_id, pair["selection_notes"]),
            "scan_summary": means(pair),
            "tokenizer_side_reason": pair["selection_notes"],
        })

    region_counts: Dict[str, int] = {}
    for p in selected_pairs:
        region_counts[p["predicted_region"]] = region_counts.get(p["predicted_region"], 0) + 1

    out = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_locked": True,
        "source_scan": str(args.scan.relative_to(ROOT)),
        "selection_rule": (
            "Selection frozen after CPU-only tokenizer scan and before any "
            "held-out intervention outcomes. The set covers high, low, boundary, "
            "and ambiguous risk regions and includes new SQuAD/TinyStories/"
            "CodeSearchNet documentation clusters."
        ),
        "anchor_model": args.anchor_model,
        "fallback_model_if_anchor_unavailable_before_intervention": args.fallback_model,
        "target_sequences_per_side": scan["target_sequences_per_side"],
        "horizon": scan["horizon"],
        "operator_cells_to_run": [
            "H3 mean-blend pooled CAI",
            "H3 mean-blend conditional CAI by target type",
            "H3 whitespace-excluded and reference-reweighted estimates",
            "H1 mild-resample whitespace and content cells for audit I",
        ],
        "selected_pairs": selected_pairs,
        "region_counts": region_counts,
        "success_criteria": [
            "At least four selected pairs produce complete H3 mean-blend decomposition and H1 mild-resample audit cells.",
            "At least one high-risk prose pair, one low-risk prose pair, and one structural boundary pair are reported.",
            "All selected pairs are reported, including ambiguous or failed outcomes.",
            "Domain-pair-level prediction table is primary; row-level correlations are secondary if used at all.",
        ],
        "anti_p_hacking_notes": [
            "Do not inspect intervention outcomes before this file exists.",
            "Do not move pairs between risk regions after seeing audit I.",
            "Do not replace an anchor-model miss with second-model replication as selection repair.",
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
