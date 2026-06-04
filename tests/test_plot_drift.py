"""Plot drift CSV -> PNG (style smoke test)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from synthetic_drift.plot_drift import drift_summary_table, plot_drift_csv


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_plot_drift_csv_writes_figures(tmp_path: Path) -> None:
    csv_path = tmp_path / "drift.csv"
    base = {
        "timestamp": "2026-01-01T00:00:00+00:00",
        "run_name": "baseline",
        "seed_only": "True",
        "n_val": "100",
        "eval_workers": "2",
        "mean_token_f1": "0.30",
        "mean_exact_match": "0.10",
        "mean_cosine": "0.70",
        "mean_gold_in_pred": "0.20",
        "mean_gold_url_in_top_k": "0.75",
    }
    rows = [
        {**base, "synthetic_count": "0", "mean_token_f1": "0.30"},
        {
            **base,
            "run_name": "step10",
            "synthetic_count": "10",
            "mean_token_f1": "0.35",
            "mean_exact_match": "0.12",
            "mean_cosine": "0.72",
            "mean_gold_url_in_top_k": "0.78",
        },
    ]
    _write_csv(csv_path, rows)

    main = plot_drift_csv(csv_path)

    assert main.exists()
    assert main.name == "drift.png"
    assert main.stat().st_size > 5000

    summary = drift_summary_table(rows)
    assert summary["delta_f1"] == pytest.approx(0.05)
