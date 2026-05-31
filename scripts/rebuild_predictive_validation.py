"""Rebuild the calibration-screen predictive validation artifact.

The script recomputes correlations and leave-one sensitivity summaries from released paper-core inputs.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "paper_core"


def _rank(values):
    """Average ranks for Spearman correlation, using 0-based ranks."""
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][1] == ordered[i][1]:
            j += 1
        avg_rank = (i + j - 1) / 2.0
        for k in range(i, j):
            ranks[ordered[k][0]] = avg_rank
        i = j
    return ranks


def spearman(x, y):
    return pearson(_rank([float(v) for v in x]), _rank([float(v) for v in y]))


def pearson(x, y):
    x = [float(v) for v in x]
    y = [float(v) for v in y]
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("pearson requires paired vectors with length >= 2")
    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)
    num = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    den_x = sum((a - mean_x) ** 2 for a in x)
    den_y = sum((b - mean_y) ** 2 for b in y)
    if den_x == 0 or den_y == 0:
        raise ValueError("pearson is undefined for a constant vector")
    return num / (den_x * den_y) ** 0.5


def main():
    ext = json.loads((CORE / "r2_predictive_extensions.json").read_text())
    u4 = json.loads((CORE / "r1_target_type_decomposition.json").read_text())

    def ws_from_ext(pair, short):
        return ext["by_pair"][pair][short]["delta_ws_target_rate"]

    def chars_from_ext(pair, short):
        return ext["by_pair"][pair][short]["delta_chars_per_token"]

    # target_type_decomposition has direct delta_ws_target_rate for the three primary GSM8K/Wiki rows
    u4_ws = {
        "Qwen2.5-7B-Instruct": u4["mixture_accounting"]["Qwen2.5-7B-Instruct"][
            "delta_ws_target_rate_R_minus_N"],
        "Llama-3.2-3B-Instruct": u4["mixture_accounting"]["Llama-3.2-3B-Instruct"][
            "delta_ws_target_rate_R_minus_N"],
        "gemma-2-2b-it": u4["mixture_accounting"]["gemma-2-2b-it"][
            "delta_ws_target_rate_R_minus_N"],
    }

    rows = [
        # GSM8K / Wikitext — cached target-type for the first three
        {"pair": "GSM8K_vs_Wikitext", "model": "Qwen/Qwen2.5-7B-Instruct",
         "family": "Qwen", "chars": 1.196,
         "ws": u4_ws["Qwen2.5-7B-Instruct"], "ws_source": "target_type_decomposition",
         "DD": 0.5193, "ci": [0.4705, 0.5621], "p": "<1e-4"},
        {"pair": "GSM8K_vs_Wikitext", "model": "meta-llama/Llama-3.2-3B-Instruct",
         "family": "Llama", "chars": 0.889,
         "ws": u4_ws["Llama-3.2-3B-Instruct"], "ws_source": "target_type_decomposition",
         "DD": 0.8133, "ci": [0.7811, 0.8436], "p": "<1e-4"},
        {"pair": "GSM8K_vs_Wikitext", "model": "google/gemma-2-2b-it",
         "family": "Gemma", "chars": 1.312,
         "ws": u4_ws["gemma-2-2b-it"], "ws_source": "target_type_decomposition",
         "DD": 0.685, "ci": [0.6534, 0.7192], "p": "<1e-4"},
        # GSM8K / Wikitext — filled from CPU extension
        {"pair": "GSM8K_vs_Wikitext", "model": "google/gemma-2-9b-it",
         "family": "Gemma",
         "chars": chars_from_ext("GSM8K_vs_Wikitext", "gemma-2-9b-it"),
         "ws": ws_from_ext("GSM8K_vs_Wikitext", "gemma-2-9b-it"),
         "ws_source": "CPU_tokenizer_pass",
         "DD": 0.6034, "ci": [0.5729, 0.6325], "p": "<1e-4"},
        {"pair": "GSM8K_vs_Wikitext", "model": "NousResearch/Hermes-3-Llama-3.1-8B",
         "family": "Llama",
         "chars": chars_from_ext("GSM8K_vs_Wikitext", "Hermes-3-Llama-3.1-8B"),
         "ws": ws_from_ext("GSM8K_vs_Wikitext", "Hermes-3-Llama-3.1-8B"),
         "ws_source": "CPU_tokenizer_pass",
         "DD": 0.7968, "ci": [0.7597, 0.8312], "p": "<1e-4"},
        # code vs Wikitext — filled from CPU extension
        {"pair": "code_vs_Wikitext", "model": "Qwen/Qwen2.5-7B-Instruct",
         "family": "Qwen",
         "chars": chars_from_ext("code_vs_Wikitext", "Qwen2.5-7B-Instruct"),
         "ws": ws_from_ext("code_vs_Wikitext", "Qwen2.5-7B-Instruct"),
         "ws_source": "CPU_tokenizer_pass",
         "DD": -0.0272, "ci": None, "p": "1.0"},
        {"pair": "code_vs_Wikitext", "model": "meta-llama/Llama-3.2-3B-Instruct",
         "family": "Llama",
         "chars": chars_from_ext("code_vs_Wikitext", "Llama-3.2-3B-Instruct"),
         "ws": ws_from_ext("code_vs_Wikitext", "Llama-3.2-3B-Instruct"),
         "ws_source": "CPU_tokenizer_pass",
         "DD": 0.0684, "ci": None, "p": "<0.001"},
        {"pair": "code_vs_Wikitext", "model": "google/gemma-2-2b-it",
         "family": "Gemma",
         "chars": chars_from_ext("code_vs_Wikitext", "gemma-2-2b-it"),
         "ws": ws_from_ext("code_vs_Wikitext", "gemma-2-2b-it"),
         "ws_source": "CPU_tokenizer_pass",
         "DD": 0.2846, "ci": None, "p": "<0.001"},
        # HotpotQA / AGNews — filled from CPU extension
        {"pair": "HotpotQA_vs_AGNews", "model": "Qwen/Qwen2.5-7B-Instruct",
         "family": "Qwen",
         "chars": chars_from_ext("HotpotQA_vs_AGNews", "Qwen2.5-7B-Instruct"),
         "ws": ws_from_ext("HotpotQA_vs_AGNews", "Qwen2.5-7B-Instruct"),
         "ws_source": "CPU_tokenizer_pass",
         "DD": -0.1909, "ci": None, "p": "1.0"},
        {"pair": "HotpotQA_vs_AGNews", "model": "meta-llama/Llama-3.2-3B-Instruct",
         "family": "Llama",
         "chars": chars_from_ext("HotpotQA_vs_AGNews", "Llama-3.2-3B-Instruct"),
         "ws": ws_from_ext("HotpotQA_vs_AGNews", "Llama-3.2-3B-Instruct"),
         "ws_source": "CPU_tokenizer_pass",
         "DD": -0.0079, "ci": None, "p": "1.0"},
        {"pair": "HotpotQA_vs_AGNews", "model": "google/gemma-2-2b-it",
         "family": "Gemma",
         "chars": chars_from_ext("HotpotQA_vs_AGNews", "gemma-2-2b-it"),
         "ws": ws_from_ext("HotpotQA_vs_AGNews", "gemma-2-2b-it"),
         "ws_source": "CPU_tokenizer_pass",
         "DD": 0.1464, "ci": None, "p": "<0.001"},
    ]

    # Correlations over all 11 rows using direct target-rate as primary predictor
    ws_vec = [r["ws"] for r in rows]
    chars_vec = [r["chars"] for r in rows]
    dd_vec = [r["DD"] for r in rows]

    pearson_ws = pearson(ws_vec, dd_vec)
    spearman_ws = spearman(ws_vec, dd_vec)
    pearson_chars = pearson(chars_vec, dd_vec)
    spearman_chars = spearman(chars_vec, dd_vec)

    # Leave-one-family sensitivity (drop each family's rows, recompute)
    families = sorted({r["family"] for r in rows})
    loo_family = {}
    for fam in families:
        sub = [r for r in rows if r["family"] != fam]
        loo_family[f"drop_{fam}"] = {
            "n": len(sub),
            "pearson_ws": round(pearson(
                [r["ws"] for r in sub], [r["DD"] for r in sub]), 3),
            "spearman_ws": round(spearman(
                [r["ws"] for r in sub], [r["DD"] for r in sub]), 3),
            "pearson_chars": round(pearson(
                [r["chars"] for r in sub], [r["DD"] for r in sub]), 3),
            "spearman_chars": round(spearman(
                [r["chars"] for r in sub], [r["DD"] for r in sub]), 3),
        }

    # Leave-one-pair sensitivity (drop each domain pair, recompute)
    pairs = sorted({r["pair"] for r in rows})
    loo_pair = {}
    for p in pairs:
        sub = [r for r in rows if r["pair"] != p]
        loo_pair[f"drop_{p}"] = {
            "n": len(sub),
            "pearson_ws": round(pearson(
                [r["ws"] for r in sub], [r["DD"] for r in sub]), 3),
            "spearman_ws": round(spearman(
                [r["ws"] for r in sub], [r["DD"] for r in sub]), 3),
            "pearson_chars": round(pearson(
                [r["chars"] for r in sub], [r["DD"] for r in sub]), 3),
            "spearman_chars": round(spearman(
                [r["chars"] for r in sub], [r["DD"] for r in sub]), 3),
        }

    # Domain-pair aggregation. These summaries make the clustered structure
    # explicit: the 11 rows are model rows nested in three domain-pair regions.
    def summary_stats(values):
        vals = [float(v) for v in values]
        return {
            "mean": round(sum(vals) / len(vals), 4),
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
        }

    pair_summary = {}
    for p in pairs:
        sub = [r for r in rows if r["pair"] == p]
        pair_summary[p] = {
            "n_model_rows": len(sub),
            "delta_chars_per_token": summary_stats(r["chars"] for r in sub),
            "delta_ws_target_rate": summary_stats(r["ws"] for r in sub),
            "DD_I": summary_stats(r["DD"] for r in sub),
        }

    out = {
        "source": "HotpotQA/AGNews DD rows + code/Wikitext DD rows + GSM8K/Wikitext target-type anchor + per-sequence interaction test + CPU tokenizer extension (r2_predictive_extensions.json, 2026-04-27) for delta_ws_target_rate and delta_chars_per_token on rows not covered by the anchor artifact.",
        "description": "Predictive validation as a risk gradient. All 11 model x domain-pair rows carry a direct target whitespace-rate gap (delta_ws_target_rate) and a chars-per-token proxy (delta_chars_per_token). The rows are clustered into three domain pairs, so correlations are exploratory screening evidence rather than domain-general significance tests. On the full row set, delta_chars_per_token is the more robust cross-pair predictor; delta_ws_target_rate behaves as expected within the question-answer and prose-vs-prose comparisons but saturates on code, where whitespace tokens are semantically necessary and the DD does not collapse the way it does for prose pairs. We therefore report chars-per-token as the pre-run screening proxy and delta_ws_target_rate as the direct explanatory variable for non-code pairs.",
        "predictors": {
            "direct_explanatory_variable_non_code_pairs": "delta_ws_target_rate = P_R(target is whitespace) - P_N(target is whitespace) at horizon H3 with the same released target-type token classifier. Within GSM8K/Wikitext and HotpotQA/AGNews, target whitespace-rate tracks DD magnitude; on code vs Wikitext the target rate is high but DD is small or negative because code whitespace is syntactically load-bearing.",
            "cheap_pre_run_screening_proxy": "delta_chars_per_token = mean_chars_per_token(N) - mean_chars_per_token(R). This is the most robust single predictor across the 11 rows (Pearson r ~ 0.78, Spearman rho ~ 0.72).",
            "source_convention": "GSM8K/Wikitext primary rows use cached GSM8K/Wikitext target-type counts; the remaining rows were filled on CPU via compute_target_rate_extensions.py using the canonical HotpotQA/AGNews loader (question+answer only, 30-80 tokens) and CodeSearchNet/Wikitext loader (30-250 tokens) to match the DD evaluation sequences."
        },
        "model_pair_rows": [
            {
                "domain_pair": r["pair"],
                "model": r["model"],
                "tokenizer_family": r["family"],
                "delta_chars_per_token": round(r["chars"], 4),
                "delta_ws_target_rate": round(r["ws"], 5),
                "delta_ws_target_rate_source": r["ws_source"],
                "DD_I": r["DD"],
                "ci": r["ci"],
                "p_display": r["p"],
            }
            for r in rows
        ],
        "domain_pair_summary": pair_summary,
        "correlations_full_rows": {
            "n": len(rows),
            "pearson_r_ws_target_rate": round(pearson_ws, 3),
            "spearman_rho_ws_target_rate": round(spearman_ws, 3),
            "pearson_r_chars_per_token": round(pearson_chars, 3),
            "spearman_rho_chars_per_token": round(spearman_chars, 3),
            "note": "All 11 model x domain-pair rows now carry a direct target-rate predictor. Because the rows are clustered into three domain pairs, these correlations are used as exploratory screening summaries rather than formal significance tests. delta_ws_target_rate is the primary explanatory predictor for non-code pairs; delta_chars_per_token is reported for comparability with the pre-run screening proxy."
        },
        "cluster_analysis_note": "The row count has only three domain-pair clusters. We therefore do not fit a mixed-effects or cluster-robust regression in the manuscript; domain-pair aggregation and leave-one-domain-pair sensitivity are the appropriate descriptive checks for this stage.",
        "leave_one_family_sensitivity": loo_family,
        "leave_one_pair_sensitivity": loo_pair,
        "risk_gradient_summary": {
            "large_risk_region": "GSM8K/Wikitext: delta_ws_target_rate in [+0.053, +0.066], chars gap [+0.83, +1.31]; DD I in [+0.52, +0.81], 5/5 p<1e-4. Both predictors agree.",
            "boundary_region": "code_vs_Wikitext: delta_ws_target_rate in [+0.103, +0.150] (nominally high) but delta_chars_per_token in [-0.06, +0.92]; DD I -0.03 to +0.28, 2/3 significant. This cell is the predictive test's informative boundary: target whitespace rate overstates risk for code because code whitespace is load-bearing and does not behave like prose whitespace under ablation. The chars-per-token proxy, which already accounts for token length divergence, better tracks the observed DD outcome.",
            "low_risk_region": "HotpotQA/AGNews: delta_ws_target_rate in [+0.011, +0.039], chars gap [+0.22, +0.49]; DD I -0.19 to +0.15, 2/3 null/reversal, one small positive Gemma cell. Both predictors agree that this is a low-risk region."
        },
        "observed_predictor_behavior": {
            "take_home": "Target whitespace-rate is a clean explanatory variable for prose-vs-prose contrasts (GSM8K/Wikitext, HotpotQA/AGNews) but loses its monotonic relationship with DD on code because code whitespace is syntactically necessary. Chars-per-token, which aggregates both whitespace-rate and token-length checks, is the more cross-pair-robust predictor at the current row count.",
            "when_to_use_which": "Before running a DD audit, use chars-per-token as a cheap pre-run screening proxy. When writing up, decompose the effect using target whitespace-rate for pairs where whitespace is not syntactically load-bearing; use chars-per-token as the main predictor whenever one side is a code-like corpus."
        }
    }

    out_path = CORE / "r2_predictive_validation.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path.relative_to(ROOT)}")
    print(json.dumps({
        "n": out["correlations_full_rows"]["n"],
        "pearson_r_ws": out["correlations_full_rows"]["pearson_r_ws_target_rate"],
        "spearman_rho_ws": out["correlations_full_rows"]["spearman_rho_ws_target_rate"],
        "pearson_r_chars": out["correlations_full_rows"]["pearson_r_chars_per_token"],
        "spearman_rho_chars": out["correlations_full_rows"]["spearman_rho_chars_per_token"],
        "loo_family": loo_family,
        "loo_pair": loo_pair,
    }, indent=2))


if __name__ == "__main__":
    main()
