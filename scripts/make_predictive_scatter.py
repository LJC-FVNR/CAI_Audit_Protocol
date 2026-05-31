"""Generate the calibration-screen scatter figure from released paper-core data.
"""
from __future__ import annotations

import json
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402
    import numpy as np  # noqa: E402
except ModuleNotFoundError:  # pragma: no cover - environment-dependent fallback
    plt = None
    np = None

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "paper_core"
FIG = CORE / "figures"
FIG.mkdir(exist_ok=True)

PAIR_MARKER = {
    "GSM8K_vs_Wikitext": "o",
    "code_vs_Wikitext": "s",
    "HotpotQA_vs_AGNews": "^",
}
PAIR_COLOR = {
    "GSM8K_vs_Wikitext": "tab:red",
    "code_vs_Wikitext": "tab:orange",
    "HotpotQA_vs_AGNews": "tab:blue",
}
FAMILY_STYLE = {
    "Qwen": "tab:red",
    "Llama": "tab:green",
    "Gemma": "tab:purple",
}


def _pearson(x, y):
    x = [float(v) for v in x]
    y = [float(v) for v in y]
    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)
    num = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    den_x = sum((a - mean_x) ** 2 for a in x)
    den_y = sum((b - mean_y) ** 2 for b in y)
    return num / (den_x * den_y) ** 0.5


def _spearman(x, y):
    def rank(values):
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
    return _pearson(rank([float(v) for v in x]), rank([float(v) for v in y]))


def main():
    data = json.loads((CORE / "r2_predictive_validation.json").read_text())
    rows = data["model_pair_rows"]

    if plt is None or np is None:
        png = FIG / "predictive_scatter.png"
        pdf = FIG / "predictive_scatter.pdf"
        if png.exists() and pdf.exists():
            print(
                "matplotlib/numpy unavailable; kept existing "
                f"{png.relative_to(ROOT)} and {pdf.relative_to(ROOT)}"
            )
            return
        raise SystemExit(
            "matplotlib/numpy unavailable and predictive_scatter.png/pdf do "
            "not already exist"
        )

    chars = np.array([r["delta_chars_per_token"] for r in rows])
    ws = np.array([r["delta_ws_target_rate"] for r in rows])
    dd = np.array([r["DD_I"] for r in rows])
    pair = [r["domain_pair"] for r in rows]
    family = [r["tokenizer_family"] for r in rows]
    model_short = [r["model"].split("/")[-1] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    for ax, x, xlabel, title_corr in [
        (axes[0], chars, r"$\Delta$ chars/token (N-R)",
         f"Pearson r={_pearson(chars, dd):.2f}  Spearman $\\rho$={_spearman(chars, dd):.2f}"),
        (axes[1], ws, r"$\Delta$ target whitespace-rate (R-N)",
         f"Pearson r={_pearson(ws, dd):.2f}  Spearman $\\rho$={_spearman(ws, dd):.2f}"),
    ]:
        for i in range(len(rows)):
            ax.scatter(x[i], dd[i],
                       marker=PAIR_MARKER[pair[i]],
                       color=PAIR_COLOR[pair[i]],
                       edgecolor="black", linewidth=0.6, s=90,
                       alpha=0.85, zorder=3)
        ax.axhline(0, color="grey", linewidth=0.8, linestyle=":")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("audit interaction I (DD)", fontsize=10)
        ax.set_title(title_corr, fontsize=10)
        ax.grid(True, alpha=0.25, linestyle="--")

    # Legend combining pair markers and note on code boundary
    handles = []
    labels = []
    for p, mk in PAIR_MARKER.items():
        handles.append(plt.Line2D([0], [0], marker=mk, color="white",
                                   markerfacecolor=PAIR_COLOR[p],
                                   markeredgecolor="black", markersize=10))
        labels.append(p)
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=10)

    fig.suptitle(
        "Predictive validation: tokenization asymmetry tracks DD audit magnitude across 11 model x domain-pair cells.\n"
        "Chars-per-token is the robust cross-pair predictor; target whitespace-rate is clean on prose pairs but saturates on code (whitespace there is load-bearing).",
        fontsize=10, y=1.06,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    out = FIG / "predictive_scatter.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    fig.savefig(FIG / "predictive_scatter.pdf", bbox_inches="tight")
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
