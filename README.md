# Synthetic drift experiment

Minimal Python track: does **validation F1 (val F1)** fall as **unfiltered** synthetic Q+A accumulates in a RAG index (seed-only → joint index)? Primary plot vs **`synthetic_count`**; admit quality and retrieval mix explain *why*.

**Stack:** Natural Questions subsample → Ollama (`gemma` + `nomic-embed-text`) → FAISS retrieval → synthetic Q+A admits → val checkpoints with token F1, retrieval-mix counters, and drift plots.

**Reports:** [Performance & timing](.reports/performance-report.md) · [Metrics guide](.reports/metrics-report.md) ([PDFs](.reports/))

**Not in git:** `data/`, `results/`, `experiments/<run>/` artifacts (FAISS, jsonl, drift CSV). Clone then `make subsample`, `make ingest`, `make experiment-init EXP=default`.

---

## Setup

```bash
cd synthetic-drift
uv sync
cp config.example.toml config.toml
```

---

## Primitives (Makefile)

| Target | What |
|--------|------|
| `make subsample` | 500 train / 100 val pools |
| `make ingest` | Build canonical `data/index/seed.faiss` |
| `make cache-val` | Precompute val embeddings |
| `make experiment-init EXP=name` | Create `experiments/name/` + **`run.py`** |

**Experiment phases are not make targets** — use each experiment’s `run.py`.

---

## Run an experiment

**Command cheat sheet:** [`experiments/default/README.md`](experiments/default/README.md)

```bash
make cache-val
uv run python experiments/default/run.py phase1
uv run python experiments/default/run.py loop --steps 500
uv run python experiments/default/run.py plot
uv run python experiments/default/run.py status
```

Open **`experiments/pilot-v1/run.py`** — full CLI and dispatch live there (logic imports from `synthetic_drift.run_experiment`).

### `experiments/<name>/` layout

```text
experiment.toml       # protocol: val_every, train_limit, val_limit
config.snapshot.toml
run.py                # <-- main entrypoint for this experiment
manifest.json
drift.csv
drift_progress.jsonl
seed.faiss / synth.faiss / synthetic.jsonl
val/
```

Canonical `data/index/seed.faiss` is never modified; copied into the experiment on first drift step.

---

## Smoke

```bash
make smoke-ingest
make smoke-eval
make smoke-drift
```
