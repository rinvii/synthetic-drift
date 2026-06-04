.PHONY: sync sync-all download check ty test ingest smoke cache-val experiment-init \
	timing timing-help timing-embed timing-eval-3 timing-eval-30 timing-eval-30-parallel \
	report-pdf metrics-pdf

REPORT_MD := .reports/performance-report.md
REPORT_PDF := .reports/performance-report.pdf
METRICS_MD := .reports/metrics-report.md
METRICS_PDF := .reports/metrics-report.pdf
REPORT_PDFS := $(REPORT_PDF) $(METRICS_PDF)

sync:
	uv sync

sync-all:
	uv sync --all-extras

download:
	uv run synthetic-download-nq --out-dir data/nq --train-limit 8000 --val-limit 3000

augment-seed:
	uv run synthetic-download-nq --out-dir data/nq --augment-seed-only

TRAIN_N ?= 500
VAL_N ?= 100

subsample:
	uv run synthetic-subsample-nq --train-n $(TRAIN_N) --val-n $(VAL_N) --seed 42

test-ollama:
	uv run synthetic-test-ollama

# --- Timing probes (GPU Ollama on 11435 should be warm; see timing-help) ---
TIMING_N ?= 24

timing-help:
	@echo "Timing targets (run from synthetic-drift/):"
	@echo "  make timing-embed              # embed throughput (N=$(TIMING_N), override: make TIMING_N=48 timing-embed)"
	@echo "  make timing-eval-3             # 3 val Q, workers=1 (~smoke)"
	@echo "  make timing-eval-30            # 30 val Q, workers=1 + /usr/bin/time"
	@echo "  make timing-eval-30-parallel   # 30 val Q, workers=2 + /usr/bin/time"
	@echo "  make timing                    # embed + 3-Q sanity only"
	@echo ""
	@echo "Full baseline: make cache-val && uv run python experiments/default/run.py phase1"
	@echo "Extrapolate: full_300h ≈ (real_seconds from timing-eval-30 / 30) * 300 / 3600"

timing: timing-embed timing-eval-3
	@echo ""
	@echo "Sanity done. For main probe: make timing-eval-30 && make timing-eval-30-parallel"

timing-embed:
	PYTHONUNBUFFERED=1 uv run synthetic-test-ollama --n $(TIMING_N)

timing-eval-3:
	PYTHONUNBUFFERED=1 uv run synthetic-eval-val --seed-only --limit 3 --eval-workers 1 --run-name timing_3

timing-eval-30:
	@echo "=== 30 val questions, eval_workers=1 ==="
	/usr/bin/time -p env PYTHONUNBUFFERED=1 uv run synthetic-eval-val --seed-only --limit 30 --eval-workers 1 --run-name timing_30_w1
	@echo "Results: results/val_timing_30_w1.jsonl"

timing-eval-30-parallel:
	@echo "=== 30 val questions, eval_workers=2 ==="
	/usr/bin/time -p env PYTHONUNBUFFERED=1 uv run synthetic-eval-val --seed-only --limit 30 --eval-workers 2 --run-name timing_30_w2
	@echo "Results: results/val_timing_30_w2.jsonl"

ingest:
	PYTHONUNBUFFERED=1 uv run synthetic-ingest-seed --force

estimate-ingest:
	uv run synthetic-ingest-seed --estimate

cache-val:
	PYTHONUNBUFFERED=1 uv run synthetic-cache-val

cache-val-force:
	PYTHONUNBUFFERED=1 uv run synthetic-cache-val --force

EXP ?= default

experiment-init:
	uv run synthetic-init-experiment --name $(EXP) $(if $(TEMPLATE),--template $(TEMPLATE),) $(if $(FORCE),--force,)

smoke-ingest:
	uv run synthetic-ingest-seed --limit-passages 5 --force

smoke-eval:
	uv run synthetic-eval-val --seed-only --limit 3 --run-name smoke

smoke-drift:
	PYTHONUNBUFFERED=1 uv run synthetic-init-experiment --name smoke --force
	PYTHONUNBUFFERED=1 uv run python experiments/smoke/run.py loop --steps 5 --reset

ty:
	uv run ty check src

test:
	uv run pytest -q

check: ty test
	uv run ruff check src
	uv run ruff format --check src

report-pdf: $(REPORT_PDFS)

metrics-pdf: $(METRICS_PDF)

REPORT_TYPST := .reports/pandoc-pdf.typ

$(REPORT_PDF): $(REPORT_MD) $(REPORT_TYPST)
	pandoc '$<' -o '$@' --pdf-engine=typst --include-in-header='$(REPORT_TYPST)'
	@echo "Wrote $@"

$(METRICS_PDF): $(METRICS_MD) $(REPORT_TYPST)
	pandoc '$<' -o '$@' --pdf-engine=typst --include-in-header='$(REPORT_TYPST)'
	@echo "Wrote $@"
