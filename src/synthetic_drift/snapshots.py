"""Per-checkpoint FAISS snapshots (frozen retrieval state at N synthetic admits)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .drift_run import DriftRun


def checkpoint_name(synthetic_count: int) -> str:
    return f"checkpoint_{synthetic_count:04d}"


def snapshot_dir(run: DriftRun, synthetic_count: int) -> Path:
    return run.run_dir / "snapshots" / checkpoint_name(synthetic_count)


def write_snapshot(run: DriftRun, synthetic_count: int) -> Path:
    """Copy live run seed + synth FAISS into snapshots/checkpoint_NNNN/."""
    dest = snapshot_dir(run, synthetic_count)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    for src_name in ("seed.faiss", "seed_id_map.json", "synth.faiss", "synth_id_map.json"):
        src = run.run_dir / src_name
        if src.exists():
            shutil.copy2(src, dest / src_name)
    return dest


def snapshot_ready(run: DriftRun, synthetic_count: int) -> bool:
    dest = snapshot_dir(run, synthetic_count)
    return (dest / "seed.faiss").exists() and (dest / "seed_id_map.json").exists()


def protocol_val_every(manifest: dict[str, Any]) -> int:
    return int(manifest.get("protocol", {}).get("val_every_n_admits", 10))


def protocol_snapshot_every(manifest: dict[str, Any]) -> int:
    """FAISS copy cadence; defaults to val_every when omitted (legacy runs)."""
    protocol = manifest.get("protocol", {})
    raw = protocol.get("snapshot_every_n_admits")
    if raw is not None:
        return int(raw)
    return protocol_val_every(manifest)


def is_faiss_snapshot_step(synthetic_count: int, manifest: dict[str, Any]) -> bool:
    if synthetic_count == 0:
        return True
    snap_every = protocol_snapshot_every(manifest)
    return synthetic_count % snap_every == 0


def maybe_write_faiss_snapshot(
    run: DriftRun,
    manifest: dict[str, Any],
    synthetic_count: int,
) -> Path | None:
    """Write seed+synth FAISS under snapshots/ when at snapshot_every (or @0)."""
    if not manifest.get("protocol", {}).get("snapshot_after_val", True):
        return None
    if not is_faiss_snapshot_step(synthetic_count, manifest):
        return None
    if snapshot_ready(run, synthetic_count):
        return snapshot_dir(run, synthetic_count)
    return write_snapshot(run, synthetic_count)


def eval_snapshot_dir(
    run: DriftRun,
    manifest: dict[str, Any],
    synthetic_count: int,
) -> Path | None:
    """Val uses frozen snapshot only on FAISS snapshot steps; else live run index."""
    if is_faiss_snapshot_step(synthetic_count, manifest) and snapshot_ready(
        run, synthetic_count
    ):
        return snapshot_dir(run, synthetic_count)
    return None
