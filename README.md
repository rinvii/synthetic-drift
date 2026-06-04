# Synthetic drift experiment

This repo tests one question: if you keep adding AI-generated Q&A into a search index, does the system get worse at answering real validation questions?

You start with a normal RAG setup (seed documents only). Then each training step adds another synthetic question and answer into the index. After every few admits, you re-run the validation set and record token F1. The main chart plots validation F1 against how much synthetic data is in the index. If the score drops, you can also look at admit quality and whether retrieval is pulling more synthetic chunks than seed chunks.

**What it uses:** a Natural Questions subsample, Ollama for generation and embeddings (`llama3.1:8b` and `nomic-embed-text` in `config.toml`), and FAISS for retrieval.

**Longer write-ups:** [performance and timing](.reports/performance-report.md) · [how metrics work](.reports/metrics-report.md) · [PDFs](.reports/)

**Not in this repo:** downloaded data, FAISS indexes, and finished experiment folders. After you clone, you build those locally with the commands below.

---

## Get started

```bash
cd synthetic-drift
uv sync
cp config.example.toml config.toml
```

Edit `config.toml` if your Ollama URL or model names differ.

---

## Prep commands

| Command | What it does |
|--------|----------------|
| `make subsample` | Build 500 train and 100 val question pools |
| `make ingest` | Embed seed passages and build `data/index/seed.faiss` |
| `make cache-val` | Pre-embed validation questions (saves time later) |
| `make experiment-init EXP=name` | Create a new folder under `experiments/` with its own `run.py` |

Phase 1 and the drift loop are not Make targets. Run them through each experiment’s `run.py`.

---

## Run an experiment

More detail for the default setup: [`experiments/default/README.md`](experiments/default/README.md)

```bash
make cache-val
uv run python experiments/default/run.py phase1
uv run python experiments/default/run.py loop --steps 500
uv run python experiments/default/run.py plot
uv run python experiments/default/run.py status
```

**Phase 1** scores the val set on the seed-only index (your baseline).

**loop** walks the train pool: retrieve, generate a synthetic Q+A, admit it, and re-validate on a schedule.

**plot** writes drift charts from `drift.csv`.

**status** prints where the run left off if you need to resume.

Each experiment folder keeps its own copies of indexes, logs, and val outputs. The canonical seed index under `data/index/` is never edited; the experiment copies it on the first drift step.

Typical layout:

```text
experiments/<name>/
  experiment.toml    # limits, val frequency, etc.
  run.py             # phase1, loop, plot, status
  manifest.json      # resume state
  drift.csv          # scores over time
  seed.faiss / synth.faiss / synthetic.jsonl
  val/
```

---

## Quick smoke test

```bash
make smoke-ingest
make smoke-eval
make smoke-drift
```

These run tiny versions of ingest, eval, and a short drift loop so you can confirm Ollama and paths work before a long job.
