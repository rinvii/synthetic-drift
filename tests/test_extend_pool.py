from __future__ import annotations

import json
from pathlib import Path

import pytest

from synthetic_drift.extend_run import extend_run_manifest
from synthetic_drift.extend_train_pool import extend_train_pool


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_extend_train_pool_local_block_b(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    base = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    out = tmp_path / "out.jsonl"
    base_rows = [
        {"qid": "train_a", "question": "q1", "gold": "a", "document_url": "u1"},
        {"qid": "train_b", "question": "q2", "gold": "b", "document_url": "u2"},
    ]
    _write_jsonl(base, base_rows)
    _write_jsonl(val, [{"qid": "val_x", "question": "vx", "gold": "x", "document_url": "uv"}])

    streamed = [
        {"qid": "train_c", "question": "q3", "gold": "c", "document_url": "u3"},
        {"qid": "train_d", "question": "q4", "gold": "d", "document_url": "u4"},
    ]

    def fake_stream(**kwargs: object) -> list[dict]:
        assert kwargs["target_n"] == 2
        exclude = kwargs["exclude_qids"]
        assert "train_a" in exclude and "val_x" in exclude
        return list(streamed)

    monkeypatch.setattr(
        "synthetic_drift.extend_train_pool.stream_disjoint_rows",
        fake_stream,
    )

    plan = extend_train_pool(base, val, out, add_n=2, scan_limit=100, block_shuffle_seed=7)
    written = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    assert [r["qid"] for r in written[:2]] == ["train_a", "train_b"]
    assert set(r["qid"] for r in written[2:]) == {"train_c", "train_d"}
    assert len(plan["block_b_qids"]) == 2


def test_extend_run_manifest_dry_run(tmp_path: Path) -> None:
    base = tmp_path / "base.jsonl"
    out = tmp_path / "out.jsonl"
    manifest_path = tmp_path / "manifest.json"
    rows_a = [
        {"qid": "train_a", "question": "q1", "gold": "a", "document_url": "u1"},
        {"qid": "train_b", "question": "q2", "gold": "b", "document_url": "u2"},
    ]
    rows_b = [
        {"qid": "train_c", "question": "q3", "gold": "c", "document_url": "u3"},
    ]
    _write_jsonl(base, rows_a)
    _write_jsonl(out, rows_a + rows_b)

    manifest = {
        "train_qids": ["train_b", "train_a"],
        "train_cursor": 2,
        "steps_total": 2,
        "finished": True,
        "synthetic_count": 2,
        "protocol": {"train_limit": 2},
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    plan = {
        "base_path": str(base),
        "out_path": str(out),
        "block_a_n": 2,
        "block_b_qids": ["train_c"],
        "block_b_shuffle_seed": 43,
    }

    report = extend_run_manifest(manifest_path, plan, install_pool=False, dry_run=True)
    assert report["new_steps_total"] == 3
    assert json.loads(manifest_path.read_text())["steps_total"] == 2

    extend_run_manifest(manifest_path, plan, install_pool=False, dry_run=False)
    updated = json.loads(manifest_path.read_text())
    assert updated["steps_total"] == 3
    assert updated["train_qids"] == ["train_b", "train_a", "train_c"]
    assert updated["finished"] is False
