"""Seed vs synthetic plot helpers."""

from __future__ import annotations

import json
from pathlib import Path

from synthetic_drift.plot_seed_synthetic import (
    plot_seed_synthetic_dashboard,
    plot_train_admit_retrieval,
    synthetic_count_from_val_name,
)


def test_synthetic_count_from_val_name() -> None:
    assert synthetic_count_from_val_name("baseline") == 0
    assert synthetic_count_from_val_name("checkpoint_0010") == 10


def test_plot_seed_synthetic_dashboard(tmp_path: Path) -> None:
    val_dir = tmp_path / "val"
    val_dir.mkdir()
    row = {
        "qid": "v1",
        "token_f1": 0.5,
        "seed_in_top_k": 5,
        "synthetic_in_top_k": 0,
    }
    (val_dir / "val_baseline.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    synth = tmp_path / "synthetic.jsonl"
    synth.write_text(
        json.dumps(
            {
                "record_id": "synth_1",
                "metadata": {
                    "retrieved_ids": ["seed_1", "seed_2"],
                    "train_f1": 0.4,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    written = plot_seed_synthetic_dashboard(
        val_dir=val_dir,
        synthetic_path=synth,
        out_dir=tmp_path / "figures",
        top_k=5,
    )
    names = {p.name for p in written}
    assert "retrieval_mix_vs_synthetic.png" in names
    assert "retrieval_mix_baseline.png" in names
    assert "train_admit_quality.png" in names
    assert "train_admit_retrieval.png" in names


def test_plot_train_admit_empty(tmp_path: Path) -> None:
    assert plot_train_admit_retrieval(tmp_path / "missing.jsonl", out_dir=tmp_path) is None
