#!/usr/bin/env bash
# Phase 0 + phase1 for closed-loop-1k-snapshots. Does NOT run phase2 loop.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
LOG_DIR="${ROOT}/logs"
mkdir -p "$LOG_DIR"
LOG="${LOG_DIR}/phase0-phase1-$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$LOG") 2>&1

echo "=== synthetic-drift Phase 0 + phase1 ==="
echo "root=$ROOT log=$LOG"
date -u

echo "=== Ollama probe ==="
uv run synthetic-test-ollama --n 8

echo "=== subsample val -> 50 (train 500 interim; prepare replaces train with 1000) ==="
uv run synthetic-subsample-nq --train-n 500 --val-n 50 --seed 42

echo "=== prepare-phase0-1k (train pool) ==="
uv sync --extra download
if [[ ! -f data/nq/train_pool.jsonl ]] || [[ "$(wc -l < data/nq/train_pool.jsonl)" -lt 1000 ]]; then
  uv run synthetic-prepare-phase0-1k
else
  echo "train_pool.jsonl already has 1000 rows — skipping train build"
fi

echo "=== augment seed passages for pool URLs ==="
uv run synthetic-download-nq --out-dir data/nq --augment-seed-only

echo "=== filter seed passages to pool URLs ==="
uv run synthetic-prepare-phase0-1k --skip-train-pool

echo "=== ingest seed (force) ==="
uv run synthetic-ingest-seed --force

echo "=== val embed cache ==="
uv run synthetic-cache-val --force

echo "=== phase1 baseline (seed-only @0) ==="
uv run python experiments/closed-loop-1k-snapshots/run.py phase1

echo "=== done Phase 0 + phase1 (no loop) ==="
wc -l data/nq/train_pool.jsonl data/nq/val_pool.jsonl
ls -la experiments/closed-loop-1k-snapshots/drift.csv experiments/closed-loop-1k-snapshots/val/val_baseline.jsonl 2>/dev/null || true
