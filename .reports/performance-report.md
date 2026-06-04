# Synthetic Drift Pilot — Performance

This note answers a practical question: how long does this experiment actually take to run end to end?

The research question is whether **validation F1 (val F1)** drops as **unfiltered** synthetic Q+A accumulates in the index.

Pilot setup (measured 1 Jun 2026):
- 500 training steps
- **100** validation questions per checkpoint
- re-validation every **10** synthetic admissions

## How long?

| Stage | What | Time |
|:------|:-----|-----:|
| Phase 1 | Baseline (seed index only) | **~15 min** |
| Phase 2 | 500 train steps + up to 50 full re-validations | **~12–14 h** |
| Phase 3 | Drift chart from saved scores | **under 1 s** |
| **Total** | Phase 1 + 2 | **~12½–14½ h** |

Most time is spent in re-validation, not training:
- about **92%** of runtime is scoring validation checkpoints (~14 minutes each)
- about **8%** is train-step generation/admission (~8 seconds each)

## Measured on the live server

| Measurement | Result |
|:------------|-------:|
| One validation question (cached embeddings; 2 in parallel) | **~8.5 s** |
| One training step (retrieve, generate, admit) | **~8 s** |

**Back-of-the-envelope scaling for this pilot:**

$$
T_{\text{pass}} \approx 8.5\,\text{s} \times 100 \approx 14\,\text{min}, \quad
50\ \text{passes} \Rightarrow T_{\text{val}} \approx 12\,\text{h},\ T_{\text{train}} \approx 1.2\,\text{h}
$$

## Milestones

| Milestone | Elapsed (approx.) |
|:----------|------------------:|
| Phase 1 complete | ~15 min |
| ~100 synthetic documents admitted | ~4 h |
| 500 training steps complete | ~12½–14½ h |

In plain terms: this is an overnight-scale run, mostly because repeated validation is expensive.

**Environment:** Remote A4000 GPU · Ollama · **llama3.1:8b** · **nomic-embed-text** · top-4 retrieval · `generate_v2.txt`.

*Wall-clock estimates above were first measured 1 Jun 2026 with **gemma4:e4b** and top-5; rerun `make timing-eval-30` after changing model or `top_k`.*
