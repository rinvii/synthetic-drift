from __future__ import annotations

import argparse
import json
from pathlib import Path

from synthetic_drift.config import load_settings
from synthetic_drift.eval_val import eval_val
from synthetic_drift.experiment import load_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run final 10k counterfactual val evals.")
    parser.add_argument(
        "--experiment",
        type=Path,
        default=Path("experiments/closed-loop-10k-snapshots"),
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--eval-workers", type=int, default=1)
    parser.add_argument(
        "--mode",
        choices=["seed-only", "synthetic-only", "both"],
        default="both",
    )
    args = parser.parse_args()

    settings = load_settings()
    run = load_experiment(args.experiment, settings)
    summaries: list[dict] = []

    modes: list[tuple[str, bool, bool]] = []
    if args.mode in ("seed-only", "both"):
        modes.append(("counterfactual_seed_only_10000", True, False))
    if args.mode in ("synthetic-only", "both"):
        modes.append(("counterfactual_synthetic_only_10000", False, True))

    for run_name, seed_only, synthetic_only in modes:
        print(f"counterfactual: starting {run_name}", flush=True)
        summary = eval_val(
            settings,
            run_name=run_name,
            seed_only=seed_only,
            synthetic_only=synthetic_only,
            synthetic_count=10000,
            drift_run=run,
            limit=args.limit,
            eval_workers=args.eval_workers,
            force=True,
        )
        summaries.append(summary)
        print(json.dumps(summary, indent=2), flush=True)

    out = run.run_dir / "counterfactual_summaries.json"
    out.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"counterfactual: wrote {out}", flush=True)


if __name__ == "__main__":
    main()
