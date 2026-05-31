"""Build prompt-level target-token vignettes for the release artifacts.

The examples are selected for readability and target-token type, not by per-example intervention magnitude.
"""
from __future__ import annotations

import json
import random
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from datasets import load_dataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper_core" / "case_studies"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
SEED = 42
H3 = 3
H1 = 1
N_LOAD = 500
TOP_K = 5

FUNCTION_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "must", "to", "of", "in",
    "for", "on", "with", "at", "by", "from", "as", "into", "through",
    "during", "before", "after", "above", "below", "between", "out",
    "and", "but", "or", "nor", "not", "so", "yet", "both", "either",
    "neither", "each", "every", "all", "any", "few", "more", "most",
    "other", "some", "such", "no", "only", "same", "than", "too", "very",
    "just", "that", "this", "these", "those", "it", "its", "he", "she",
    "they", "them", "their", "we", "us", "our", "you", "your", "i", "me",
    "my", "if", "then", "else", "when", "while", "where", "who", "which",
    "what", "how", "there", "here", "also", "about", "up", "over",
})


@dataclass
class Candidate:
    case_id: str
    domain: str
    dataset: str
    horizon: int
    sequence_index: int
    source_position_t: int
    target_position: int
    target_token_id: int
    target_token_rendered: str
    target_token_decoded_repr: str
    target_type: str
    selection_score: int
    selection_notes: List[str]
    rendered_window: str
    text_snippet: str


def classify_token(text: str) -> str:
    stripped = text.strip()
    if stripped == "" or all(c in " \t\n\r\x0b\x0c" for c in text):
        return "whitespace"
    if all(c.isdigit() or c in ".,+" for c in stripped) and any(c.isdigit() for c in stripped):
        return "number"
    if stripped and all(unicodedata.category(c).startswith("P") or c in " \t" for c in stripped):
        return "punctuation"
    if stripped.lower() in FUNCTION_WORDS:
        return "function_word"
    return "content_word"


def render_token(text: str) -> str:
    if text == "":
        return "[EMPTY]"
    out = text
    out = out.replace("\\", "\\\\")
    out = out.replace("\r", "\\r")
    out = out.replace("\t", "\\t")
    out = out.replace("\n", "\\n")
    if out and out.strip() == "":
        out = out.replace(" ", "[SPACE]")
    return out


def clean_inline(text: str, max_len: int = 900) -> str:
    text = text.replace("\r", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) > max_len:
        return text[:max_len].rstrip() + "..."
    return text


def render_window(tokenizer, ids: List[int], target_idx: int, before: int = 22, after: int = 22) -> str:
    start = max(0, target_idx - before)
    end = min(len(ids), target_idx + after + 1)
    prefix = tokenizer.decode(ids[start:target_idx])
    target = tokenizer.decode([ids[target_idx]])
    suffix = tokenizer.decode(ids[target_idx + 1:end])
    rendered = prefix + "[[" + render_token(target) + "]]" + suffix
    return clean_inline(rendered)


def percentile(values: List[int], q: float) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    idx = (len(vals) - 1) * q / 100.0
    lo = int(idx)
    hi = min(lo + 1, len(vals) - 1)
    frac = idx - lo
    return vals[lo] * (1 - frac) + vals[hi] * frac


def length_match(a: List[dict], b: List[dict], target: int = 200) -> tuple[List[dict], List[dict]]:
    a_lens = [s["n_tokens"] for s in a]
    b_lens = [s["n_tokens"] for s in b]
    lo = max(percentile(a_lens, 5), percentile(b_lens, 5))
    hi = min(percentile(a_lens, 95), percentile(b_lens, 95))
    a_filt = [s for s in a if lo <= s["n_tokens"] <= hi]
    b_filt = [s for s in b if lo <= s["n_tokens"] <= hi]
    n = min(len(a_filt), len(b_filt), target)
    return a_filt[:n], b_filt[:n]


def load_gsm8k(tokenizer, n: int = N_LOAD, seed: int = SEED) -> List[dict]:
    ds = load_dataset("openai/gsm8k", "main", split="train")
    seqs = []
    for item in ds:
        raw_answer = item["answer"]
        text = item["question"] + "\n" + re.sub(r"<<.*?>>", "", raw_answer)
        text = re.sub(r"####\s*", "The answer is ", text)
        text = re.sub(r"\s+", " ", text).strip()
        ids = tokenizer.encode(text, add_special_tokens=False)
        if 30 <= len(ids) <= 250:
            seqs.append({
                "text": text,
                "n_tokens": len(ids),
                "dataset": "GSM8K",
                "domain": "R",
            })
    rng = random.Random(seed)
    rng.shuffle(seqs)
    return seqs[:n]


def load_wikitext(tokenizer, n: int = N_LOAD, seed: int = SEED) -> List[dict]:
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
    rows = list(ds)
    rng = random.Random(seed)
    rng.shuffle(rows)
    seqs = []
    for item in rows:
        text = item["text"].strip()
        if len(text) < 80 or text.startswith("=") or " @-@ " in text or "@.@" in text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if 30 <= len(ids) <= 250:
            seqs.append({
                "text": text,
                "n_tokens": len(ids),
                "dataset": "Wikitext-103",
                "domain": "N",
            })
        if len(seqs) >= n:
            break
    return seqs


def load_code(tokenizer, n: int = N_LOAD, seed: int = SEED) -> List[dict]:
    try:
        ds = load_dataset("code_search_net", "python", split="train", trust_remote_code=True)
    except Exception:
        ds = load_dataset("code_search_net", "python", split="train")
    rows = list(ds)
    rng = random.Random(seed)
    rng.shuffle(rows)
    seqs = []
    for item in rows:
        code = item.get("func_code_string", item.get("whole_func_string", ""))
        if not code or len(code.strip()) < 80:
            continue
        ids = tokenizer.encode(code.strip(), add_special_tokens=False)
        if 30 <= len(ids) <= 250:
            seqs.append({
                "text": code.strip(),
                "n_tokens": len(ids),
                "dataset": "CodeSearchNet-python",
                "domain": "code",
            })
        if len(seqs) >= n:
            break
    return seqs


def score_candidate(kind: str, text: str, token_text: str, target_type: str, window: str) -> tuple[int, List[str]]:
    score = 0
    reasons = []

    def add(reason: str):
        nonlocal score
        score += 1
        reasons.append(reason)

    if token_text != "":
        add("target token visible")
    if 80 <= len(window) <= 700:
        add("context window has usable length")
    if not re.search(r"={2,}|<unk>|@-@|@\\.@|@\\.@", window):
        add("boilerplate and markup filtered")
    if len(re.findall(r"[A-Za-z0-9]", window)) >= 40:
        add("local context retained")
    if kind.startswith("gsm8k") and re.search(r"\d", window):
        add("arithmetic context retained")
    if kind == "wikitext_h3_nonwhitespace" and target_type == "content_word":
        add("reference target is a content word")
    if kind == "code_h3_whitespace" and ("\n" in text or "def " in text or "return " in text):
        add("code syntax context retained")
    if kind == "code_h3_whitespace" and ("\n" in token_text or "\t" in token_text or token_text == "    "):
        add("target whitespace is structural")
    if kind == "gsm8k_h1_content" and target_type == "content_word" and re.match(r"^\s+[A-Za-z]{3,}$", token_text):
        add("target is a whole-word content token")
    return score, reasons


def collect_candidates(
    tokenizer,
    seqs: Iterable[dict],
    kind: str,
    horizon: int,
    wanted_types: set[str],
    max_candidates: int = TOP_K,
) -> List[Candidate]:
    candidates: List[Candidate] = []
    for seq_i, seq in enumerate(seqs):
        text = seq["text"]
        ids = tokenizer.encode(text, add_special_tokens=False)
        for target_idx in range(horizon, len(ids)):
            token_text = tokenizer.decode([ids[target_idx]])
            ttype = classify_token(token_text)
            if ttype not in wanted_types:
                continue
            if kind == "wikitext_h3_nonwhitespace" and not re.match(r"^\s+[A-Za-z]{3,}$", token_text):
                continue
            if kind == "gsm8k_h1_content" and not re.match(r"^\s+[A-Za-z]{3,}$", token_text):
                continue
            if kind == "code_h3_whitespace":
                local = tokenizer.decode(ids[max(0, target_idx - 18): min(len(ids), target_idx + 18)])
                if "\n" not in token_text and "\n" not in local:
                    continue
            if kind == "gsm8k_h3_whitespace" and token_text not in {" ", "\n", "\n\n"} and token_text.strip() != "":
                continue
            window = render_window(tokenizer, ids, target_idx)
            score, reasons = score_candidate(kind, text, token_text, ttype, window)
            candidates.append(Candidate(
                case_id=kind,
                domain=seq["domain"],
                dataset=seq["dataset"],
                horizon=horizon,
                sequence_index=seq_i,
                source_position_t=target_idx - horizon,
                target_position=target_idx,
                target_token_id=int(ids[target_idx]),
                target_token_rendered=render_token(token_text),
                target_token_decoded_repr=repr(token_text),
                target_type=ttype,
                selection_score=score,
                selection_notes=reasons,
                rendered_window=window,
                text_snippet=clean_inline(text, 500),
            ))
    candidates.sort(key=lambda c: (-c.selection_score, len(c.rendered_window), c.sequence_index, c.target_position))
    return candidates[:max_candidates]


def markdown_case(title: str, candidate: Candidate) -> str:
    return f"""### {title}

- Dataset/domain: {candidate.dataset} / {candidate.domain}
- Horizon: H{candidate.horizon}
- Source position t: {candidate.source_position_t}
- Target position: {candidate.target_position}
- Target token: `{candidate.target_token_rendered}` ({candidate.target_type})

```text
{candidate.rendered_window}
```
"""


def mixture_panel() -> str:
    data = json.loads((ROOT / "paper_core" / "r1_target_type_decomposition.json").read_text())
    rows = []
    for model in ["Qwen2.5-7B-Instruct", "Llama-3.2-3B-Instruct", "gemma-2-2b-it"]:
        m = data["mixture_accounting"][model]
        rows.append(
            f"| {model} | {m['overall_H3_CAI']:+.3f} | "
            f"{m['delta_ws_target_rate_R_minus_N']:+.3f} | "
            f"{m['whitespace_component']:+.3f} | "
            f"{m['nonwhitespace_component']:+.3f} | "
            f"{m['whitespace_excluded_reweighted_H3_CAI']:+.3f} | "
            f"{m['reference_distribution_reweighted_H3_CAI']:+.3f} |"
        )
    return "\n".join([
        "### Mixture-Accounting Mini-Panel",
        "",
        "| Model | pooled CAI | Delta target-ws | ws component | non-ws component | ws-excluded | ref-reweighted |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "This panel connects the prompt-level target-type vignette to the aggregate evidence: "
        "the positive pooled H3 estimate is accounted for by the whitespace component, while "
        "whitespace-excluded and reference-reweighted views shrink or reverse.",
        "",
    ])


def main() -> None:
    random.seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    gsm = load_gsm8k(tokenizer)
    wiki = load_wikitext(tokenizer)
    code = load_code(tokenizer)
    gsm_m, wiki_m = length_match(gsm, wiki, target=200)

    pools = {
        "gsm8k_h3_whitespace": collect_candidates(
            tokenizer, gsm_m, "gsm8k_h3_whitespace", H3, {"whitespace"}),
        "wikitext_h3_nonwhitespace": collect_candidates(
            tokenizer, wiki_m, "wikitext_h3_nonwhitespace", H3,
            {"content_word"}),
        "code_h3_whitespace": collect_candidates(
            tokenizer, code, "code_h3_whitespace", H3, {"whitespace"}),
        "gsm8k_h1_content": collect_candidates(
            tokenizer, gsm_m, "gsm8k_h1_content", H1, {"content_word"}),
    }

    selected = {k: (v[0] if v else None) for k, v in pools.items()}
    out = {
        "status": "qualitative_examples",
        "selection_rule": (
            "Examples are selected by target-token type, readability, visible rendering, "
            "and dataset-loader provenance. Per-example ablation outcomes are not used "
            "for selection."
        ),
        "model_tokenizer": MODEL_ID,
        "seed": SEED,
        "selected": {k: asdict(v) if v else None for k, v in selected.items()},
        "candidate_pools": {k: [asdict(c) for c in v] for k, v in pools.items()},
    }
    (OUT_DIR / "prompt_vignettes.json").write_text(json.dumps(out, indent=2))

    md_parts = [
        "# Prompt-Level Vignettes",
        "",
        "These examples use the same dataset conventions as the quantitative audits. "
        "They are selected by target-token type, readability, and visible rendering, "
        "not by per-example ablation magnitude.",
        "",
        "## Case A: GSM8K-vs-Wikitext H3 Target-Type Contrast",
        "",
    ]
    if selected["gsm8k_h3_whitespace"]:
        md_parts.append(markdown_case("GSM8K H3 whitespace target", selected["gsm8k_h3_whitespace"]))
    if selected["wikitext_h3_nonwhitespace"]:
        md_parts.append(markdown_case("Wikitext H3 non-whitespace target", selected["wikitext_h3_nonwhitespace"]))
    md_parts.extend([
        mixture_panel(),
        "## Case C: Code Boundary",
        "",
    ])
    if selected["code_h3_whitespace"]:
        md_parts.append(markdown_case("Code H3 load-bearing whitespace target", selected["code_h3_whitespace"]))
    md_parts.extend([
        "## Case D: Positive Content-Token Residual",
        "",
    ])
    if selected["gsm8k_h1_content"]:
        md_parts.append(markdown_case("GSM8K H1 content target", selected["gsm8k_h1_content"]))
    md_parts.extend([
        "## Notes",
        "",
        "The qualitative cases illustrate the token patterns. The quantitative results "
        "are in the decomposition, mixture-accounting, predictive-validation, and "
        "bootstrap tables.",
        "",
    ])
    (OUT_DIR / "prompt_vignettes.md").write_text("\n".join(md_parts))
    print(f"Wrote {OUT_DIR / 'prompt_vignettes.json'}")
    print(f"Wrote {OUT_DIR / 'prompt_vignettes.md'}")


if __name__ == "__main__":
    main()
