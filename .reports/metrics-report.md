# Synthetic Drift — Metrics Guide

This guide explains what we score, how we score it, and how to read the drift curve in plain language.

For each checkpoint, we run **validation-set** questions (never used for training admits) through RAG with top-**k** from `config.toml` (`top_k`, default 8) over a mixed index:
- **seed** passages (human-authored)
- **synthetic** admitted Q+A

Our main metric is mean **token F1** versus `synthetic_count`.

## Per question

At evaluation time, this is the flow:

1. Embed the question and retrieve top-**k** chunks.
2. Generate a prediction **p** and compare it to the gold short answer **g**.
3. Log answer quality scores plus retrieval-mix counters (`seed_in_top_k`, `synthetic_in_top_k`).

## Answer quality

**Token F1** is the primary drift signal. We lowercase, drop *a/an/the*, tokenize **P** and **G**, then bag-match tokens:

$$
\mathrm{F1}=\frac{2PR}{P+R}, \quad
P=\frac{|P \cap G|}{|P|}, \quad
R=\frac{|P \cap G|}{|G|}
$$

If **P** or **G** is empty, F1 is 0.  
We report the mean over 100 val questions as `mean_token_f1`.

| F1 | Read as |
|:---|:--------|
| 1.0 | Same words as gold |
| 0.3–0.6 | Partial overlap |
| 0 | Wrong or abstention |

We also track secondary answer metrics:

- **Exact match (EM):** $\mathrm{EM}=1$ only when normalized prediction exactly equals gold.
- **Gold in pred:** whether the gold text appears as a substring in the prediction.
- **Cosine:** embedding similarity between prediction and gold (useful when wording differs; high cosine + low F1 often means paraphrase or near-miss wording).

## Retrieval

**Gold URL in top-k** is 1 when any retrieved chunk comes from the question’s gold NQ Wikipedia page, else 0.  
This tells us whether retrieval found the right source page (not whether generation extracted the right span).

**Seed / synthetic in top-k** are counts in $\{0,\ldots,k\}$.  
At baseline, synthetic count is 0 by definition; it rises as admits accumulate.

## Drift CSV & charts

| Column | Meaning |
|:-------|:--------|
| `mean_token_f1` | Mean F1 (**primary**) |
| `mean_gold_url_in_top_k` | Fraction with gold page in top-k |
| `mean_cosine`, `mean_exact_match`, `mean_gold_in_pred` | Secondary means |
| `synthetic_count` | Admits before this val pass |

**How to read the plot:** x = `synthetic_count`, y = `mean_token_f1`.

- high URL@k + low F1: retrieval likely found the page, generation still missed
- low URL@k: retrieval miss
- synthetic hits increasing: index composition is shifting toward synthetic evidence in retrieved context

**Working hypothesis:** val F1 falls as unfiltered synthetic accumulates (`synthetic_count`).  
Admit quality and `synthetic_in_top_k` help explain *why* the curve moves.

Code reference: `src/synthetic_drift/metrics.py`.
