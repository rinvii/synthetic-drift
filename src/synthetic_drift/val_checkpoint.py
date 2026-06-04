"""Val checkpoint with retries, halt policy, and post-success snapshots."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from .config import Settings
from .drift_run import (
    DriftRun,
    clear_val_in_progress,
    find_val_checkpoint,
    record_val_checkpoint,
    save_manifest,
    val_checkpoint_recorded,
)
from .eval_val import append_drift_row, eval_val
from .ollama import OllamaError
from .snapshots import (
    eval_snapshot_dir,
    maybe_write_faiss_snapshot,
    snapshot_dir,
)


class ValCheckpointHalted(Exception):
    """Raised when a checkpoint exhausts val_max_attempts_per_checkpoint."""

    def __init__(self, *, checkpoint: str, attempts: int, last_error: str) -> None:
        self.checkpoint = checkpoint
        self.attempts = attempts
        self.last_error = last_error
        super().__init__(f"val halted at {checkpoint} after {attempts} attempts: {last_error}")


def _protocol_int(manifest: dict[str, Any], key: str, default: int) -> int:
    return int(manifest.get("protocol", {}).get(key, default))


def set_run_status(
    manifest: dict[str, Any],
    status: str,
    *,
    halt_checkpoint: str | None = None,
    halt_reason: str | None = None,
) -> None:
    manifest["run_status"] = status
    if halt_checkpoint is not None:
        manifest["halt_checkpoint"] = halt_checkpoint
    if halt_reason is not None:
        manifest["halt_reason"] = halt_reason


def get_val_attempts(manifest: dict[str, Any], checkpoint: str) -> int:
    counts = manifest.setdefault("val_attempt_counts", {})
    return int(counts.get(checkpoint, 0))


def bump_val_attempts(manifest: dict[str, Any], checkpoint: str) -> int:
    counts = manifest.setdefault("val_attempt_counts", {})
    counts[checkpoint] = int(counts.get(checkpoint, 0)) + 1
    return int(counts[checkpoint])


def clear_pending_val_checkpoint(manifest: dict[str, Any]) -> None:
    manifest.pop("pending_val_checkpoint", None)


def set_pending_val_checkpoint(
    manifest: dict[str, Any],
    *,
    name: str,
    synthetic_count: int,
) -> None:
    manifest["pending_val_checkpoint"] = {
        "run_name": name,
        "synthetic_count": synthetic_count,
    }


def pending_val_checkpoint(manifest: dict[str, Any]) -> dict[str, Any] | None:
    raw = manifest.get("pending_val_checkpoint")
    return raw if isinstance(raw, dict) else None


def run_val_checkpoint_with_policy(
    settings: Settings,
    run: DriftRun,
    manifest: dict[str, Any],
    *,
    name: str,
    synthetic_count: int,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """
    Run val at synthetic_count.

    FAISS is copied to snapshots/ only on snapshot_every_n_admits (default: same as val).
    Val @N uses that frozen index when a snapshot exists at N; otherwise the live run index.

    Retries until success or val_max_attempts_per_checkpoint; on exhaustion sets
    run_status=halted and raises ValCheckpointHalted.
    """
    manifest_path = manifest_path or run.manifest_path
    max_attempts = _protocol_int(manifest, "val_max_attempts_per_checkpoint", 3)

    if val_checkpoint_recorded(manifest, name):
        existing = find_val_checkpoint(manifest, name) or {}
        detail_path = existing.get("detail_path")
        if detail_path and Path(str(detail_path)).exists():
            snap = eval_snapshot_dir(run, manifest, synthetic_count)
            clear_pending_val_checkpoint(manifest)
            clear_val_in_progress(manifest)
            out = {
                "run_name": name,
                "synthetic_count": synthetic_count,
                "mean_token_f1": existing.get("mean_token_f1", 0.0),
                "detail_path": detail_path,
                "skipped": True,
            }
            if snap is not None:
                out["snapshot_dir"] = str(snap)
            return out

    set_pending_val_checkpoint(manifest, name=name, synthetic_count=synthetic_count)
    save_manifest(manifest_path, manifest)

    maybe_write_faiss_snapshot(run, manifest, synthetic_count)
    snap = eval_snapshot_dir(run, manifest, synthetic_count)
    last_error = ""
    for attempt in range(1, max_attempts + 1):
        total_attempt = bump_val_attempts(manifest, name)
        save_manifest(manifest_path, manifest)
        print(
            f"val checkpoint {name}: attempt {attempt}/{max_attempts} "
            f"(total attempts logged={total_attempt})",
            flush=True,
        )
        try:
            summary = eval_val(
                settings,
                run_name=name,
                seed_only=False,
                limit=run.val_limit,
                synthetic_count=synthetic_count,
                drift_run=run,
                results_dir=run.run_dir,
                manifest=manifest,
                manifest_path=manifest_path,
                snapshot_dir=snap,
            )
        except OllamaError as exc:
            last_error = str(exc)
            print(f"val checkpoint {name} failed: {last_error}", file=sys.stderr)
            if total_attempt >= max_attempts:
                break
            backoff = settings.ollama_retry_backoff_seconds * (2 ** (attempt - 1))
            time.sleep(backoff)
            continue

        if summary.get("skipped"):
            clear_pending_val_checkpoint(manifest)
            clear_val_in_progress(manifest)
            save_manifest(manifest_path, manifest)
            return summary

        append_drift_row(settings, summary, csv_path=run.drift_csv)
        record_val_checkpoint(manifest, summary)
        if snap is not None:
            summary["snapshot_dir"] = str(snap)
        clear_pending_val_checkpoint(manifest)
        clear_val_in_progress(manifest)
        set_run_status(manifest, "running", halt_checkpoint=None, halt_reason=None)
        save_manifest(manifest_path, manifest)
        print(json.dumps(summary, indent=2))
        return summary

    set_run_status(
        manifest,
        "halted",
        halt_checkpoint=name,
        halt_reason=last_error or "val failed",
    )
    save_manifest(manifest_path, manifest)
    raise ValCheckpointHalted(
        checkpoint=name,
        attempts=get_val_attempts(manifest, name),
        last_error=last_error or "unknown",
    )


def try_resume_halted_val(
    settings: Settings,
    run: DriftRun,
    manifest: dict[str, Any],
) -> dict[str, Any] | None:
    """If run is halted, retry pending val only. Returns summary or None if not halted."""
    if manifest.get("run_status") != "halted":
        return None
    pending = pending_val_checkpoint(manifest)
    if not pending:
        return None
    name = str(pending["run_name"])
    synthetic_count = int(pending["synthetic_count"])
    return run_val_checkpoint_with_policy(
        settings,
        run,
        manifest,
        name=name,
        synthetic_count=synthetic_count,
    )
