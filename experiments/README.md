# Experiments

Each subdirectory is one self-contained run (`experiment.toml` + `run.py` + artifacts).

**Full command cheat sheet for the default pilot:** [`default/README.md`](default/README.md)

---

## Create a new experiment

```bash
make experiment-init EXP=my-run
```

Then edit `experiments/my-run/experiment.toml` and run:

```bash
make cache-val
uv run python experiments/my-run/run.py phase1
uv run python experiments/my-run/run.py loop --steps 500
```

---

## Commands (replace `default` with your experiment name)

| Step | Command |
|------|---------|
| Prep | `make cache-val` (skip if file exists) · `make cache-val-force` to rebuild |
| Phase 1 | `uv run python experiments/default/run.py phase1` |
| Phase 2 | `uv run python experiments/default/run.py loop --steps 500` |
| Plot | `uv run python experiments/default/run.py plot` |
| Status | `uv run python experiments/default/run.py status` |
| Reset | add `--reset` to `drift` or `loop` |

Makefile primitives only: `ingest`, `cache-val`, `experiment-init` — **not** phase targets.

**Performance / timing:** [`.reports/performance-report.pdf`](../.reports/performance-report.pdf)
