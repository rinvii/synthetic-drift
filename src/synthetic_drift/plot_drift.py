"""Drift curve from drift.csv (simple default figure)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from .config import load_settings, project_root
from .drift_run import load_run_file
from .plot_figures import plot_drift_figure


def _load_drift_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows in {csv_path}")
    return rows


def plot_drift_csv(csv_path: Path) -> Path:
    """Write figures/drift.png (+ legacy val_f1_vs_synthetic_count.png alias)."""
    return plot_drift_figure(csv_path)


def drift_summary_table(rows: list[dict[str, str]]) -> dict[str, Any]:
    xs = [int(r["synthetic_count"]) for r in rows]
    f1 = [float(r["mean_token_f1"]) for r in rows]
    return {
        "n_checkpoints": len(rows),
        "synthetic_max": max(xs),
        "mean_token_f1_first": f1[0],
        "mean_token_f1_last": f1[-1],
        "delta_f1": f1[-1] - f1[0],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot val F1 vs synthetic_count.")
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()

    settings = load_settings()
    if args.csv is not None:
        csv_path = args.csv
    elif args.run is not None:
        csv_path = load_run_file(args.run, settings).drift_csv
    else:
        csv_path = settings.results_dir / "drift.csv"
    try:
        out_path = plot_drift_csv(csv_path)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"wrote {out_path}")
    print(f"project_root={project_root()}")


if __name__ == "__main__":
    main()
