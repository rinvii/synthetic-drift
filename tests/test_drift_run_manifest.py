"""Tests for manifest helpers used in val checkpoint idempotency."""

from __future__ import annotations

import json
from pathlib import Path

from synthetic_drift.drift_run import (
    find_val_checkpoint,
    record_val_checkpoint,
    save_manifest,
    val_checkpoint_recorded,
)


def test_val_checkpoint_recorded_and_find():
    manifest = {"val_checkpoints": []}
    summary = {
        "run_name": "checkpoint_0010",
        "synthetic_count": 10,
        "n_val": 100,
        "mean_token_f1": 0.33,
        "detail_path": "/tmp/val.jsonl",
        "timestamp": "2026-06-01",
    }
    record_val_checkpoint(manifest, summary)

    assert val_checkpoint_recorded(manifest, "checkpoint_0010")
    assert not val_checkpoint_recorded(manifest, "baseline")
    found = find_val_checkpoint(manifest, "checkpoint_0010")
    assert found is not None
    assert found["mean_token_f1"] == 0.33


def test_save_manifest_atomic(tmp_path):
    path = tmp_path / "manifest.json"
    save_manifest(path, {"train_cursor": 3, "val_checkpoints": []})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["train_cursor"] == 3
    assert "last_updated" in data
    assert not path.with_suffix(".json.tmp").exists()
