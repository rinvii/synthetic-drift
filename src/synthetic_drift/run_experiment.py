"""Orchestrate phase 1 / 2 / plot for an experiment directory (Python, not shell)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

from .config import Settings, load_settings
from .drift_loop import run_drift_step
from .drift_run import (
    clear_val_checkpoint_artifacts,
    ensure_run_ready,
    load_manifest,
    record_val_checkpoint,
    save_manifest,
)
from .eval_val import append_drift_row, eval_val
from .snapshots import snapshot_dir, write_snapshot
from .experiment import load_experiment, resolve_experiment_arg
from .ollama import OllamaError
from .plot_figures import plot_experiment_from_run
from .val_cache import cache_path as val_cache_path


class ExperimentRunnerError(RuntimeError):
    """User-facing experiment workflow error."""


def _preflight(settings: Settings, experiment: Path, *, require_cache: bool = False) -> None:
    if not (settings.data_dir / "nq" / "val_pool.jsonl").exists():
        raise ExperimentRunnerError(f"Missing val pool: {settings.data_dir / 'nq' / 'val_pool.jsonl'}")
    if not (settings.index_dir / "seed.faiss").exists():
        raise ExperimentRunnerError(
            f"Missing canonical seed index: {settings.index_dir / 'seed.faiss'} — run ingest first"
        )
    toml = resolve_experiment_arg(str(experiment))
    if not toml.exists():
        raise ExperimentRunnerError(f"Missing experiment manifest: {toml}")
    if require_cache:
        cache = val_cache_path(settings)
        if not cache.exists():
            raise ExperimentRunnerError(
                f"Missing val embed cache: {cache}\nRun: make cache-val  (or uv run synthetic-cache-val)"
            )


def _clear_baseline_drift_row(drift_csv: Path) -> None:
    if not drift_csv.exists():
        return
    with drift_csv.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        kept = [row for row in reader if row.get("run_name") != "baseline"]
    if fieldnames is None:
        drift_csv.unlink(missing_ok=True)
        return
    if not kept:
        drift_csv.unlink(missing_ok=True)
        return
    with drift_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(kept)


def run_phase1(
    experiment: Path,
    settings: Settings | None = None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    settings = settings or load_settings()
    _preflight(settings, experiment, require_cache=True)
    run = load_experiment(experiment, settings)
    manifest = ensure_run_ready(settings, run)
    if force:
        print("phase1: clearing prior baseline (drift row + val_baseline)", flush=True)
        clear_val_checkpoint_artifacts(run, manifest, "baseline")
        _clear_baseline_drift_row(run.drift_csv)
        save_manifest(run.manifest_path, manifest)
    print(f"phase1: baseline eval -> {run.run_dir}", flush=True)
    try:
        write_snapshot(run, 0)
        summary = eval_val(
            settings,
            run_name="baseline",
            seed_only=True,
            limit=run.val_limit,
            synthetic_count=0,
            drift_run=run,
            manifest=manifest,
            manifest_path=run.manifest_path,
            snapshot_dir=snapshot_dir(run, 0),
        )
        if not summary.get("skipped"):
            append_drift_row(settings, summary, csv_path=run.drift_csv)
            record_val_checkpoint(manifest, summary)
            save_manifest(run.manifest_path, manifest)
    except OllamaError as exc:
        raise ExperimentRunnerError(f"Ollama failed during baseline eval: {exc}") from exc
    print(json.dumps(summary, indent=2))
    return summary


def run_drift(
    experiment: Path,
    settings: Settings | None = None,
    *,
    reset: bool = False,
) -> dict[str, Any]:
    settings = settings or load_settings()
    _preflight(settings, experiment)
    toml = resolve_experiment_arg(str(experiment))
    try:
        return run_drift_step(toml, reset=reset)
    except OllamaError as exc:
        raise ExperimentRunnerError(f"Ollama failed during drift step: {exc}") from exc


def run_phase2_loop(
    experiment: Path,
    settings: Settings | None = None,
    *,
    steps: int | None = None,
    reset: bool = False,
) -> dict[str, Any]:
    settings = settings or load_settings()
    _preflight(settings, experiment)
    run = load_experiment(experiment, settings)
    target_steps = steps if steps is not None else (run.train_limit or 500)

    if reset:
        run_drift(experiment, settings, reset=True)

    print(
        f"phase2 loop: experiment={run.run_name} target_steps={target_steps} "
        f"val_every={run.val_every_n_admits}",
        flush=True,
    )
    started = time.perf_counter()
    last_report: dict[str, Any] = {}
    failures = 0
    max_failures = settings.loop_max_consecutive_failures
    base_backoff = settings.loop_failure_backoff_seconds

    try:
        for i in range(1, target_steps + 1):
            try:
                last_report = run_drift(experiment, settings)
                if last_report.get("status") == "halted":
                    print(
                        f"phase2 loop: halted at {last_report.get('halt_checkpoint')}: "
                        f"{last_report.get('halt_reason')}",
                        file=sys.stderr,
                        flush=True,
                    )
                    break
            except ExperimentRunnerError as exc:
                failures += 1
                print(f"step {i}/{target_steps} ERROR: {exc}", file=sys.stderr, flush=True)
                if failures >= max_failures:
                    raise ExperimentRunnerError(
                        f"Aborting after {failures} consecutive failures at step {i}"
                    ) from exc
                wait = base_backoff * (2 ** (failures - 1))
                print(
                    f"phase2 loop: backing off {wait:.0f}s before retry "
                    f"({failures}/{max_failures})",
                    flush=True,
                )
                time.sleep(wait)
                continue
            failures = 0
            status = last_report.get("status", "")
            if status in ("finished", "already_finished"):
                print(f"phase2 loop: stopping at step {i} ({status})", flush=True)
                break
            if i % 10 == 0 or i == target_steps:
                cursor = last_report.get("train_cursor", "?")
                synth = last_report.get("synthetic_count", "?")
                print(f"progress {i}/{target_steps} cursor={cursor} synthetic_count={synth}", flush=True)
    except KeyboardInterrupt:
        elapsed = time.perf_counter() - started
        manifest = load_manifest(run.manifest_path)
        cursor = manifest.get("train_cursor", "?") if manifest else "?"
        synth = manifest.get("synthetic_count", "?") if manifest else "?"
        print(
            f"\nphase2 loop: interrupted after {elapsed:.0f}s "
            f"(cursor={cursor} synthetic_count={synth}) — resume with same command",
            flush=True,
        )
        raise SystemExit(130) from None

    elapsed = time.perf_counter() - started
    print(f"phase2 loop: done in {elapsed:.0f}s", flush=True)
    run_plot(experiment, settings)
    return {"steps_requested": target_steps, "last_report": last_report, "elapsed_seconds": round(elapsed, 1)}


def run_plot(experiment: Path, settings: Settings | None = None) -> Path:
    settings = settings or load_settings()
    run = load_experiment(experiment, settings)
    if not run.drift_csv.exists():
        raise ExperimentRunnerError(f"Missing {run.drift_csv} — run phase1/phase2 first")
    written = plot_experiment_from_run(run.run_dir, settings)
    for path in written:
        print(f"plot: wrote {path}", flush=True)
    return written[0]


def print_status(experiment: Path, settings: Settings | None = None) -> dict[str, Any] | None:
    settings = settings or load_settings()
    run = load_experiment(experiment, settings)
    manifest = load_manifest(run.manifest_path)
    if manifest is None:
        print(f"No manifest at {run.manifest_path}", flush=True)
        return None
    print(json.dumps(manifest, indent=2))
    return manifest


def run_all(
    experiment: Path,
    settings: Settings | None = None,
    *,
    steps: int | None = None,
    reset: bool = False,
    skip_phase1: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not skip_phase1:
        out["phase1"] = run_phase1(experiment, settings)
    out["phase2"] = run_phase2_loop(experiment, settings, steps=steps, reset=reset)
    return out


def _experiment_from_cwd() -> Path | None:
    cwd = Path.cwd().resolve()
    if (cwd / "experiment.toml").exists():
        return cwd
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run experiment phases with Python error handling.")
    parser.add_argument(
        "--experiment",
        type=Path,
        default=None,
        help="Experiment dir or experiment.toml (default: cwd if experiment.toml present)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_phase1 = sub.add_parser("phase1", help="Baseline val (seed-only) into experiment dir")
    p_phase1.add_argument(
        "--force",
        action="store_true",
        help="Replace existing baseline row and val_baseline.jsonl",
    )
    p_drift = sub.add_parser("drift", help="One drift train step")
    p_drift.add_argument("--reset", action="store_true")
    p_loop = sub.add_parser("loop", help="Run N drift steps then plot")
    p_loop.add_argument("--steps", type=int, default=None)
    p_loop.add_argument("--reset", action="store_true")
    p_all = sub.add_parser("all", help="phase1 then loop")
    p_all.add_argument("--steps", type=int, default=None)
    p_all.add_argument("--reset", action="store_true")
    p_all.add_argument("--skip-phase1", action="store_true")
    sub.add_parser("plot", help="Write figures/drift.png and figures/ingest.png")
    sub.add_parser("status", help="Print manifest.json")

    args = parser.parse_args(argv)
    experiment = args.experiment or _experiment_from_cwd()
    if experiment is None:
        raise SystemExit("Provide --experiment or run from an experiments/<name>/ directory")

    settings = load_settings()
    try:
        if args.command == "phase1":
            run_phase1(experiment, settings, force=args.force)
        elif args.command == "drift":
            report = run_drift(experiment, settings, reset=args.reset)
            print(json.dumps(report, indent=2))
        elif args.command == "loop":
            report = run_phase2_loop(
                experiment, settings, steps=args.steps, reset=args.reset
            )
            print(json.dumps(report, indent=2))
        elif args.command == "all":
            report = run_all(
                experiment,
                settings,
                steps=args.steps,
                reset=args.reset,
                skip_phase1=args.skip_phase1,
            )
            print(json.dumps(report, indent=2))
        elif args.command == "plot":
            run_plot(experiment, settings)
        elif args.command == "status":
            print_status(experiment, settings)
    except ExperimentRunnerError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
