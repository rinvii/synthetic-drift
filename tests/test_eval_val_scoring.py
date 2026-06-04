"""Tests for score_val_row and eval_val helpers (mocked Ollama)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from synthetic_drift.eval_val import (
    ValEvalContext,
    append_drift_row,
    eval_val,
    load_partial_val_results,
    partial_val_path,
    score_val_row,
    _append_partial_row,
)
from synthetic_drift.index_store import VectorIndex


def _ctx(settings, seed_index, records, *, seed_only=True, cache=None):
    return ValEvalContext(
        settings=settings,
        records=records,
        record_urls={rid: str(rec.metadata.get("document_url", "")) for rid, rec in records.items()},
        seed_index=seed_index,
        synth_index=None,
        seed_only=seed_only,
        embedding_cache=cache or {},
        chunk_index={},
    )


def test_score_val_row_perfect_answer(monkeypatch, settings, seed_index, sample_records):
    monkeypatch.setattr(
        "synthetic_drift.eval_val.answer_question",
        lambda *_a, **_k: {
            "answer": "159",
            "hits": [{"record_id": "seed_1", "distance": 1.0, "kind": "seed"}],
            "seed_in_top_k": 1,
            "synthetic_in_top_k": 0,
        },
    )
    embed_calls: list[str] = []

    def fake_embed(_url, _model, text, **kwargs):
        embed_calls.append(text)
        return [1.0, 0.0, 0.0, 0.0]

    monkeypatch.setattr("synthetic_drift.eval_val.embed_text", fake_embed)

    row = {
        "qid": "val_1",
        "question": "how many counties in georgia",
        "gold": "159",
        "document_url": "http://wiki/georgia",
    }
    out = score_val_row(_ctx(settings, seed_index, sample_records), row)

    assert out["token_f1"] == 1.0
    assert out["exact_match"] == 1.0
    assert out["gold_in_pred"] == 1.0
    assert out["gold_url_in_top_k"] == 1.0
    assert out["seed_in_top_k"] == 1
    assert out["synthetic_in_top_k"] == 0
    assert out["cosine"] == pytest.approx(1.0, abs=1e-6)
    assert embed_calls == ["159", "159"]  # embed pred + gold when uncached


def test_score_val_row_wrong_answer_and_url_miss(monkeypatch, settings, seed_index, sample_records):
    monkeypatch.setattr(
        "synthetic_drift.eval_val.answer_question",
        lambda *_a, **_k: {
            "answer": "context does not mention the answer",
            "hits": [{"record_id": "seed_2", "distance": 2.0, "kind": "seed"}],
            "seed_in_top_k": 1,
            "synthetic_in_top_k": 0,
        },
    )
    monkeypatch.setattr(
        "synthetic_drift.eval_val.embed_text",
        lambda *_a, **_k: [0.0, 1.0, 0.0, 0.0],
    )

    row = {
        "qid": "val_2",
        "question": "how many counties in georgia",
        "gold": "159",
        "document_url": "http://wiki/georgia",
    }
    out = score_val_row(_ctx(settings, seed_index, sample_records), row)

    assert out["token_f1"] == 0.0
    assert out["exact_match"] == 0.0
    assert out["gold_url_in_top_k"] == 0.0


def test_score_val_row_uses_embedding_cache_for_gold(monkeypatch, settings, seed_index, sample_records):
    monkeypatch.setattr(
        "synthetic_drift.eval_val.answer_question",
        lambda *_a, **_k: {
            "answer": "159",
            "hits": [],
            "seed_in_top_k": 0,
            "synthetic_in_top_k": 0,
        },
    )
    embed_calls: list[str] = []

    def fake_embed(_url, _model, text, **kwargs):
        embed_calls.append(text)
        return [1.0, 0.0, 0.0, 0.0]

    monkeypatch.setattr("synthetic_drift.eval_val.embed_text", fake_embed)

    cache = {
        "val_1": {
            "query_embedding": [0.1, 0.2, 0.3, 0.4],
            "gold_embedding": [1.0, 0.0, 0.0, 0.0],
        }
    }
    row = {
        "qid": "val_1",
        "question": "q",
        "gold": "159",
        "document_url": "",
    }
    score_val_row(_ctx(settings, seed_index, sample_records, cache=cache), row)

    assert embed_calls == ["159"]


def test_partial_val_roundtrip(tmp_path):
    partial = tmp_path / "val_baseline.jsonl.partial"
    row = {"qid": "q1", "token_f1": 0.5, "pred": "a", "gold": "b"}
    import threading

    lock = threading.Lock()
    _append_partial_row(partial, row, lock=lock)
    loaded = load_partial_val_results(partial)
    assert loaded["q1"]["token_f1"] == 0.5
    assert partial_val_path(tmp_path / "val_baseline.jsonl") == partial


def test_append_drift_row_header_and_append(settings, tmp_path):
    csv_path = tmp_path / "drift.csv"
    append_drift_row(
        settings,
        {
            "timestamp": "t1",
            "run_name": "baseline",
            "synthetic_count": 0,
            "seed_only": True,
            "n_val": 2,
            "eval_workers": 1,
            "mean_token_f1": 0.5,
            "mean_exact_match": 0.25,
            "mean_cosine": 0.6,
            "mean_gold_in_pred": 0.5,
            "mean_gold_url_in_top_k": 1.0,
        },
        csv_path=csv_path,
    )
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert "mean_token_f1" in lines[0]
    assert "baseline" in lines[1]
    assert len(lines) == 2
    append_drift_row(
        settings,
        {
            "timestamp": "t2",
            "run_name": "checkpoint_0010",
            "synthetic_count": 10,
            "seed_only": False,
            "n_val": 2,
            "eval_workers": 1,
            "mean_token_f1": 0.4,
            "mean_exact_match": 0.0,
            "mean_cosine": 0.5,
            "mean_gold_in_pred": 0.4,
            "mean_gold_url_in_top_k": 0.9,
        },
        csv_path=csv_path,
    )
    assert len(csv_path.read_text(encoding="utf-8").strip().splitlines()) == 3


def test_eval_val_skips_recorded_checkpoint(monkeypatch, settings, tmp_path):
    out_dir = tmp_path / "exp"
    val_dir = out_dir / "val"
    val_dir.mkdir(parents=True)
    detail = val_dir / "val_baseline.jsonl"
    detail.write_text("{}\n", encoding="utf-8")

    manifest = {
        "val_checkpoints": [
            {
                "run_name": "baseline",
                "synthetic_count": 0,
                "n_val": 10,
                "mean_token_f1": 0.42,
                "detail_path": str(detail),
                "timestamp": "2026-01-01",
            }
        ]
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.setattr(
        "synthetic_drift.eval_val.load_pool",
        lambda _p: [{"qid": "q1", "question": "q", "gold": "g"}],
    )
    monkeypatch.setattr(
        "synthetic_drift.eval_val.load_records",
        lambda _p: {},
    )
    monkeypatch.setattr(
        "synthetic_drift.eval_val.load_indexes",
        lambda *a, **k: (VectorIndex.empty(4), None),
    )
    called = {"n": 0}

    def boom(*a, **k):
        called["n"] += 1
        raise AssertionError("should not score")

    monkeypatch.setattr("synthetic_drift.eval_val.embed_text", boom)

    noop_synth = tmp_path / "nosynth.jsonl"
    drift_run = SimpleNamespace(
        run_dir=out_dir,
        val_dir=val_dir,
        manifest_path=manifest_path,
        val_limit=10,
        seed_records=tmp_path / "noseed.jsonl",
        synthetic_records=noop_synth,
    )

    summary = eval_val(
        settings,
        run_name="baseline",
        seed_only=True,
        limit=1,
        drift_run=drift_run,
        manifest=manifest,
        manifest_path=manifest_path,
    )

    assert called["n"] == 0
    assert summary.get("skipped") is True
    assert summary["mean_token_f1"] == 0.42
