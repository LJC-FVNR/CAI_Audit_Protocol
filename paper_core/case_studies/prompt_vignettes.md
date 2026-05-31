# Prompt-Level Vignettes

These examples use the same dataset conventions as the quantitative audits. They are selected by target-token type, readability, and visible rendering, not by per-example ablation magnitude.

## Case A: GSM8K-vs-Wikitext H3 Target-Type Contrast

### GSM8K H3 whitespace target

- Dataset/domain: GSM8K / R
- Horizon: H3
- Source position t: 78
- Target position: 81
- Target token: `[SPACE]` (whitespace)

```text
. That means the price for her ticket was 15 - 6 = $9. The answer is[[[SPACE]]]9
```

### Wikitext H3 non-whitespace target

- Dataset/domain: Wikitext-103 / N
- Horizon: H3
- Source position t: 112
- Target position: 115
- Target token: ` Issue` (content_word)

```text
12 Olympics . In July 2014 , she was featured in the ESPN 's The Body[[ Issue]] .
```

### Mixture-Accounting Mini-Panel

| Model | pooled CAI | Delta target-ws | ws component | non-ws component | ws-excluded | ref-reweighted |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | +0.025 | +0.056 | +0.027 | -0.023 | -0.025 | -0.012 |
| Llama-3.2-3B-Instruct | +0.043 | +0.066 | +0.049 | -0.031 | -0.033 | -0.012 |
| gemma-2-2b-it | +0.042 | +0.055 | +0.038 | -0.012 | -0.013 | +0.007 |

This panel connects the prompt-level target-type vignette to the aggregate evidence: the positive pooled H3 estimate is accounted for by the whitespace component, while whitespace-excluded and reference-reweighted views shrink or reverse.

## Case C: Code Boundary

### Code H3 load-bearing whitespace target

- Dataset/domain: CodeSearchNet-python / code
- Horizon: H3
- Source position t: 51
- Target position: 54
- Target token: `\n` (whitespace)

```text
.X = vec1.X * vec2.X
        new_vec.Y = vec1.Y * vec2.Y[[\n]]        return new_vec
```

## Case D: Positive Content-Token Residual

### GSM8K H1 content target

- Dataset/domain: GSM8K / R
- Horizon: H1
- Source position t: 188
- Target position: 189
- Target token: ` answer` (content_word)

```text
 supplies remaining in the ship is now 240-144 = 96 pounds. The[[ answer]] is 96
```

## Notes

The qualitative cases illustrate the token patterns. The quantitative results are in the decomposition, mixture-accounting, predictive-validation, and bootstrap tables.
