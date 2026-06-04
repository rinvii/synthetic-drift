"""Simple experiment figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from synthetic_drift.plot_figures import plot_experiment_figures


def _write_drift_csv(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "timestamp",
                "run_name",
                "synthetic_count",
                "seed_only",
                "n_val",
                "eval_workers",
                "mean_token_f1",
                "mean_exact_match",
                "mean_cosine",
                "mean_gold_in_pred",
                "mean_gold_url_in_top_k",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "timestamp": "t",
                "run_name": "baseline",
                "synthetic_count": "0",
                "seed_only": "True",
                "n_val": "100",
                "eval_workers": "2",
                "mean_token_f1": "0.3",
                "mean_exact_match": "0.1",
                "mean_cosine": "0.7",
                "mean_gold_in_pred": "0.2",
                "mean_gold_url_in_top_k": "0.75",
            }
        )


def test_plot_experiment_figures_default_two_pngs(tmp_path: Path) -> None:
    drift_csv = tmp_path / "drift.csv"
    _write_drift_csv(drift_csv)
    val_dir = tmp_path / "val"
    val_dir.mkdir()
    (val_dir / "val_baseline.jsonl").write_text(
        json.dumps(
            {
                "qid": "v1",
                "token_f1": 0.5,
                "seed_in_top_k": 5,
                "synthetic_in_top_k": 0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    synth = tmp_path / "synthetic.jsonl"
    synth.write_text(
        json.dumps(
            {
                "text": "Question: q\nAnswer: a",
                "metadata": {"train_f1": 0.5, "retrieved_ids": ["seed_1"]},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    written = plot_experiment_figures(
        drift_csv=drift_csv,
        synthetic_path=synth,
        val_dir=val_dir,
    )
    names = {p.name for p in written}
    assert names == {"drift.png", "ingest.png"}
    assert all(p.stat().st_size > 3000 for p in written)
