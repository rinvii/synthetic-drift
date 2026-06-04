"""One directory per experiment: config, scripts, FAISS copies, val, drift metrics."""

from __future__ import annotations

import shutil
from pathlib import Path

from .config import Settings, load_settings, project_root
from .drift_run import DriftRun, load_run_file


def experiments_root() -> Path:
    return project_root() / "experiments"


def experiment_dir(name: str) -> Path:
    return experiments_root() / name


def experiment_toml_path(name: str) -> Path:
    return experiment_dir(name) / "experiment.toml"


def resolve_experiment_arg(arg: str) -> Path:
    """Accept experiments/foo, experiments/foo/experiment.toml, or absolute path."""
    path = Path(arg)
    if not path.is_absolute():
        path = project_root() / path
    if path.is_dir():
        return path / "experiment.toml"
    return path


def load_experiment(path: Path, settings: Settings | None = None) -> DriftRun:
    return load_run_file(resolve_experiment_arg(str(path)), settings)


def render_run_py(name: str) -> str:
    """Full experiment runner script (no subprocess indirection)."""
    return f'''#!/usr/bin/env python3
"""
Experiment runner: {name}

All artifacts for this run live in this directory (see experiment.toml).
Run from repo root:  uv run python experiments/{name}/run.py <command>

Commands:
  phase1          Baseline val (seed-only) -> val/val_baseline.jsonl, drift.csv
  drift [--reset] One train admit step (copies seed.faiss on first run)
  loop [--steps N] [--reset]   N train steps, then plot
  all [--steps N] [--reset]    phase1 then loop
  plot            val F1 vs synthetic_count from drift.csv
  status          Print manifest.json

Resume: re-run the same command after interrupt or error. Progress is stored in
manifest.json (train cursor), synthetic.jsonl / synth.faiss (admits), and
val/*.partial (in-progress val checkpoints). Ollama calls retry automatically.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# --- This experiment (edit experiment.toml for protocol, not this file) ---
EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]

from synthetic_drift.config import load_settings
from synthetic_drift.run_experiment import (
    ExperimentRunnerError,
    print_status,
    run_all,
    run_drift,
    run_phase1,
    run_phase2_loop,
    run_plot,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=f"Drift experiment \\"{name}\\" — directory {{EXP_DIR}}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("phase1", help="Baseline val, seed-only index")

    p_drift = sub.add_parser("drift", help="Single train-pool step (one qid)")
    p_drift.add_argument("--reset", action="store_true", help="Wipe run dir and re-copy seed.faiss")

    p_loop = sub.add_parser("loop", help="Run many drift steps, then plot")
    p_loop.add_argument("--steps", type=int, default=None, help="Train rows (default: train_limit in experiment.toml)")
    p_loop.add_argument("--reset", action="store_true")

    p_all = sub.add_parser("all", help="phase1 then loop")
    p_all.add_argument("--steps", type=int, default=None)
    p_all.add_argument("--reset", action="store_true")
    p_all.add_argument("--skip-phase1", action="store_true")

    sub.add_parser("plot", help="Write figures/val_f1_vs_synthetic_count.png")
    sub.add_parser("status", help="Show manifest.json (cursor, val checkpoints)")

    args = parser.parse_args(argv)
    settings = load_settings()

    try:
        if args.command == "phase1":
            summary = run_phase1(EXP_DIR, settings)
            print(json.dumps(summary, indent=2))
        elif args.command == "drift":
            report = run_drift(EXP_DIR, settings, reset=args.reset)
            print(json.dumps(report, indent=2))
        elif args.command == "loop":
            report = run_phase2_loop(
                EXP_DIR, settings, steps=args.steps, reset=args.reset
            )
            print(json.dumps(report, indent=2))
        elif args.command == "all":
            report = run_all(
                EXP_DIR,
                settings,
                steps=args.steps,
                reset=args.reset,
                skip_phase1=args.skip_phase1,
            )
            print(json.dumps(report, indent=2))
        elif args.command == "plot":
            out = run_plot(EXP_DIR, settings)
            print(json.dumps({{"figure": str(out)}}, indent=2))
        elif args.command == "status":
            print_status(EXP_DIR, settings)
    except ExperimentRunnerError as exc:
        raise SystemExit(str(exc)) from exc
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
'''


def _write_run_py(exp_dir: Path, *, name: str) -> None:
    run_py = exp_dir / "run.py"
    run_py.write_text(render_run_py(name), encoding="utf-8")
    run_py.chmod(0o755)


def init_experiment(
    name: str,
    settings: Settings | None = None,
    *,
    template: str | None = None,
) -> Path:
    """Create experiments/<name>/ with experiment.toml, config snapshot, and run scripts."""
    settings = settings or load_settings()
    root = project_root()
    exp_dir = experiment_dir(name)
    if exp_dir.exists() and any(exp_dir.iterdir()):
        raise FileExistsError(f"{exp_dir} already exists and is not empty")

    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "val").mkdir(exist_ok=True)

    config_src = root / "config.toml"
    if config_src.exists():
        shutil.copy2(config_src, exp_dir / "config.snapshot.toml")

    toml_path = experiment_toml_path(name)
    if template:
        template_path = Path(template)
        if not template_path.is_absolute():
            template_path = root / template_path
        text = template_path.read_text(encoding="utf-8").replace("REPLACE_NAME", name)
        toml_path.write_text(text, encoding="utf-8")
    else:
        toml_body = f'''# Experiment: {name}
# All artifacts for this run live in this directory.

run_name = "{name}"
run_dir = "experiments/{name}"
steps_per_invoke = 1

[seed]
faiss = "data/index/seed.faiss"
id_map = "data/index/seed_id_map.json"
records = "data/records/seed.jsonl"

[protocol]
train_pool = "data/nq/train_pool.jsonl"
train_limit = {settings.train_limit or 500}
val_limit = {settings.val_limit or 100}
val_every_n_admits = {settings.val_every_n_admits}
shuffle_seed = 42
skip_initial_val = true
'''
        toml_path.write_text(toml_body, encoding="utf-8")

    _write_run_py(exp_dir, name=name)

    readme = f"""# Experiment `{name}`

Self-contained run directory. Canonical seed index (`data/index/seed.faiss`) is **never modified**;
a copy is created on the first drift step (`experiment-drift` / `run.py drift`).

## Layout

```text
experiments/{name}/
  experiment.toml      # protocol (val_every, limits, paths)
  config.snapshot.toml # config.toml at experiment creation
  run.py               # Python orchestrator (phase1 / drift / loop / plot)
  manifest.json        # cursor, pending step, val resume (after drift starts)
  drift.csv            # metrics curve
  drift_progress.jsonl # per-step log
  seed.faiss / synth.faiss / synthetic.jsonl
  val/                 # val_baseline.jsonl, checkpoint_*.jsonl
```

## Run (from repo root)

```bash
uv run python experiments/{name}/run.py phase1
uv run python experiments/{name}/run.py loop --steps 500
uv run python experiments/{name}/run.py status
```

Interrupted or failed mid-run? Re-run the same command — progress resumes from
`manifest.json`, `synthetic.jsonl`, and `val/*.partial` (no `--reset` unless
starting over).

Or `cd` here and `uv run python run.py phase1`.
"""
    (exp_dir / "README.md").write_text(readme, encoding="utf-8")

    return exp_dir
