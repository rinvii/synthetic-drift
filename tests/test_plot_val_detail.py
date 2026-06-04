"""Val detail diagnostic plots."""

from __future__ import annotations

import json
from pathlib import Path

from synthetic_drift.plot_val_detail import (
    classify_row,
    outcome_counts,
    plot_val_detail_jsonl,
    plot_val_dir,
)


def _row(**kwargs: object) -> dict:
    base = {
        "qid": "q1",
        "question": "q?",
        "gold": "answer",
        "pred": "answer",
        "token_f1": 1.0,
        "exact_match": 1.0,
        "cosine": 0.9,
        "gold_in_pred": 1.0,
        "gold_url_in_top_k": 1.0,
        "seed_in_top_k": 5,
        "synthetic_in_top_k": 0,
    }
    base.update(kwargs)
    return base


def test_classify_row_buckets() -> None:
    assert classify_row(_row(pred="The context does not mention that.")) == "abstain"
    assert classify_row(_row(gold_url_in_top_k=0, token_f1=0)) == "retrieve_miss"
    assert classify_row(_row(token_f1=0, pred="wrong")) == "retrieve_ok_gen_fail"
    assert classify_row(_row(token_f1=0.95)) == "strong_hit"
    assert classify_row(_row(token_f1=0.4)) == "partial_hit"


def test_plot_val_detail_jsonl(tmp_path: Path) -> None:
    detail = tmp_path / "val_baseline.jsonl"
    rows = [
        _row(qid="a", token_f1=1.0),
        _row(qid="b", token_f1=0.0, pred="The context does not mention it."),
        _row(qid="c", token_f1=0.0, gold_url_in_top_k=0),
        _row(qid="d", token_f1=0.2),
    ]
    detail.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out = plot_val_detail_jsonl(detail, out_dir=tmp_path / "figures")
    assert out.exists()
    assert out.name == "val_detail_baseline.png"
    assert out.stat().st_size > 8000

    counts = outcome_counts(rows)
    assert counts["strong_hit"] == 1
    assert counts["abstain"] == 1
    assert counts["retrieve_miss"] == 1
    assert counts["partial_hit"] == 1


def test_plot_val_dir_skips_partial(tmp_path: Path) -> None:
    val_dir = tmp_path / "val"
    val_dir.mkdir()
    (val_dir / "val_baseline.jsonl").write_text(
        json.dumps(_row()) + "\n",
        encoding="utf-8",
    )
    (val_dir / "val_baseline.jsonl.partial").write_text("{}\n", encoding="utf-8")

    written = plot_val_dir(val_dir, figures_dir=tmp_path / "figures")
    assert len(written) == 1
