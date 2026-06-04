"""Drift run manifest: protocol, paths, progress, and read-only seed index copy."""

from __future__ import annotations

import json
import random
import shutil
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import Settings, load_settings, project_root
from .index_store import VectorIndex
from .records import load_pool


MANIFEST_VERSION = 4


@dataclass(frozen=True)
class DriftRun:
    run_name: str
    run_dir: Path
    seed_faiss_src: Path
    seed_id_map_src: Path
    seed_faiss: Path
    seed_id_map: Path
    synth_faiss: Path
    synth_id_map: Path
    synthetic_records: Path
    seed_records: Path
    drift_csv: Path
    drift_state: Path
    drift_progress: Path
    manifest_path: Path
    train_pool: Path
    train_limit: int | None
    val_limit: int | None
    val_every_n_admits: int
    snapshot_every_n_admits: int | None
    shuffle_seed: int
    skip_initial_val: bool
    steps_per_invoke: int
    train_spot_check_n: int | None = None
    bootstrap_samples: int | None = None

    def load_seed_index(self) -> VectorIndex:
        return VectorIndex.load(self.seed_faiss, self.seed_id_map)

    @property
    def val_dir(self) -> Path:
        return self.run_dir / "val"

    def load_synth_index(self) -> VectorIndex:
        if self.synth_faiss.exists() and self.synth_id_map.exists():
            idx = VectorIndex.load(self.synth_faiss, self.synth_id_map)
            if idx.size > 0:
                return idx
        dim = self.load_seed_index().dim
        empty = VectorIndex.empty(dim)
        empty.save(self.synth_faiss, self.synth_id_map)
        return empty


def _resolve(root: Path, raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    return (root / path).resolve()


def load_run_file(path: Path, settings: Settings | None = None) -> DriftRun:
    settings = settings or load_settings()
    root = project_root()
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    block = raw.get("run", raw)

    run_name = str(block.get("run_name", path.parent.name if path.name == "experiment.toml" else path.stem))
    run_dir = _resolve(root, str(block.get("run_dir", f"experiments/{run_name}")))

    seed_block = block.get("seed", {})
    seed_faiss_src = _resolve(
        root, str(seed_block.get("faiss", "data/index/seed.faiss"))
    )
    seed_id_map_src = _resolve(
        root, str(seed_block.get("id_map", "data/index/seed_id_map.json"))
    )
    seed_records = _resolve(
        root, str(seed_block.get("records", "data/records/seed.jsonl"))
    )

    protocol = block.get("protocol", {})
    train_pool = _resolve(
        root,
        str(protocol.get("train_pool", "data/nq/train_pool.jsonl")),
    )
    val_every = protocol.get("val_every_n_admits", protocol.get("val_every"))
    if val_every is None:
        val_every = settings.val_every_n_admits
    val_every = int(val_every)
    snapshot_every = protocol.get("snapshot_every_n_admits")
    if snapshot_every is not None:
        snapshot_every = int(snapshot_every)

    train_limit = protocol.get("train_limit", settings.train_limit)
    val_limit = protocol.get("val_limit", settings.val_limit)
    train_limit = int(train_limit) if train_limit is not None else None
    val_limit = int(val_limit) if val_limit is not None else None
    train_spot_check_n = protocol.get("train_spot_check_n")
    bootstrap_samples = protocol.get("bootstrap_samples")

    return DriftRun(
        run_name=run_name,
        run_dir=run_dir,
        seed_faiss_src=seed_faiss_src,
        seed_id_map_src=seed_id_map_src,
        seed_faiss=run_dir / "seed.faiss",
        seed_id_map=run_dir / "seed_id_map.json",
        synth_faiss=run_dir / "synth.faiss",
        synth_id_map=run_dir / "synth_id_map.json",
        synthetic_records=run_dir / "synthetic.jsonl",
        seed_records=seed_records,
        drift_csv=run_dir / "drift.csv",
        drift_state=run_dir / "drift_state.json",
        drift_progress=run_dir / "drift_progress.jsonl",
        manifest_path=run_dir / "manifest.json",
        train_pool=train_pool,
        train_limit=train_limit,
        val_limit=val_limit,
        val_every_n_admits=val_every,
        snapshot_every_n_admits=snapshot_every,
        shuffle_seed=int(protocol.get("shuffle_seed", 42)),
        skip_initial_val=bool(protocol.get("skip_initial_val", True)),
        steps_per_invoke=int(block.get("steps_per_invoke", 1)),
        train_spot_check_n=(
            int(train_spot_check_n) if train_spot_check_n is not None else None
        ),
        bootstrap_samples=(
            int(bootstrap_samples) if bootstrap_samples is not None else None
        ),
    )


def load_manifest(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Atomically write manifest (crash-safe on POSIX)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest["last_updated"] = datetime.now(UTC).isoformat()
    payload = json.dumps(manifest, indent=2, ensure_ascii=True) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def val_checkpoint_recorded(manifest: dict[str, Any], run_name: str) -> bool:
    return any(c.get("run_name") == run_name for c in manifest.get("val_checkpoints", []))


def find_val_checkpoint(manifest: dict[str, Any], run_name: str) -> dict[str, Any] | None:
    for entry in manifest.get("val_checkpoints", []):
        if entry.get("run_name") == run_name:
            return entry
    return None


def clear_val_checkpoint_artifacts(
    run: DriftRun,
    manifest: dict[str, Any],
    run_name: str,
) -> None:
    """Remove a val checkpoint from manifest + detail jsonl so eval can re-run."""
    manifest["val_checkpoints"] = [
        c for c in manifest.get("val_checkpoints", []) if c.get("run_name") != run_name
    ]
    for suffix in ("", ".partial"):
        path = run.val_dir / f"val_{run_name}.jsonl{suffix}"
        if path.exists():
            path.unlink()


def clear_pending_train_step(manifest: dict[str, Any]) -> None:
    manifest.pop("pending_train_step", None)


def set_pending_train_step(
    manifest: dict[str, Any],
    *,
    qid: str,
    train_step: int,
) -> None:
    manifest["pending_train_step"] = {
        "qid": qid,
        "train_step": train_step,
        "started_at": datetime.now(UTC).isoformat(),
    }


def set_val_in_progress(
    manifest: dict[str, Any],
    *,
    run_name: str,
    partial_path: Path,
    completed: int,
    total: int,
) -> None:
    manifest["val_in_progress"] = {
        "run_name": run_name,
        "partial_path": str(partial_path),
        "completed": completed,
        "total": total,
        "started_at": datetime.now(UTC).isoformat(),
    }


def clear_val_in_progress(manifest: dict[str, Any]) -> None:
    manifest.pop("val_in_progress", None)


def _build_train_qids(settings: Settings, run: DriftRun) -> list[str]:
    train_rows = load_pool(run.train_pool)
    rng = random.Random(run.shuffle_seed)
    rng.shuffle(train_rows)
    if run.train_limit is not None:
        train_rows = train_rows[: run.train_limit]
    return [row["qid"] for row in train_rows]


def _copy_seed_snapshot(run: DriftRun) -> None:
    if not run.seed_faiss_src.exists() or not run.seed_id_map_src.exists():
        raise FileNotFoundError(
            f"Canonical seed index missing: {run.seed_faiss_src} / {run.seed_id_map_src}"
        )
    run.run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run.seed_faiss_src, run.seed_faiss)
    shutil.copy2(run.seed_id_map_src, run.seed_id_map)


def _fresh_synth_index(run: DriftRun) -> None:
    dim = VectorIndex.load(run.seed_faiss, run.seed_id_map).dim
    empty = VectorIndex.empty(dim)
    empty.save(run.synth_faiss, run.synth_id_map)
    if run.synthetic_records.exists():
        run.synthetic_records.unlink()


def init_run(settings: Settings, run: DriftRun, *, reset: bool = False) -> dict[str, Any]:
    if reset and run.run_dir.exists():
        shutil.rmtree(run.run_dir)

    run.run_dir.mkdir(parents=True, exist_ok=True)
    _copy_seed_snapshot(run)
    _fresh_synth_index(run)

    train_qids = _build_train_qids(settings, run)
    manifest: dict[str, Any] = {
        "version": MANIFEST_VERSION,
        "run_name": run.run_name,
        "created_at": datetime.now(UTC).isoformat(),
        "protocol": {
            "train_limit": run.train_limit,
            "val_limit": run.val_limit,
            "val_every_n_admits": run.val_every_n_admits,
            "snapshot_every_n_admits": (
                run.snapshot_every_n_admits
                if run.snapshot_every_n_admits is not None
                else run.val_every_n_admits
            ),
            "shuffle_seed": run.shuffle_seed,
            "skip_initial_val": run.skip_initial_val,
            "steps_per_invoke": run.steps_per_invoke,
            "val_max_attempts_per_checkpoint": 3,
            "require_val_success_before_train": True,
            "snapshot_after_val": True,
            **(
                {"train_spot_check_n": run.train_spot_check_n}
                if run.train_spot_check_n is not None
                else {}
            ),
            **(
                {"bootstrap_samples": run.bootstrap_samples}
                if run.bootstrap_samples is not None
                else {}
            ),
        },
        "run_status": "running",
        "val_attempt_counts": {},
        "paths": {
            "run_dir": str(run.run_dir),
            "seed_faiss_src": str(run.seed_faiss_src),
            "seed_faiss": str(run.seed_faiss),
            "synth_faiss": str(run.synth_faiss),
            "synthetic_records": str(run.synthetic_records),
            "drift_csv": str(run.drift_csv),
            "drift_progress": str(run.drift_progress),
            "seed_records": str(run.seed_records),
            "train_pool": str(run.train_pool),
        },
        "train_qids": train_qids,
        "train_cursor": 0,
        "steps_total": len(train_qids),
        "synthetic_count": 0,
        "finished": False,
        "val_checkpoints": [],
        "pending_train_step": None,
        "val_in_progress": None,
        "pending_val_checkpoint": None,
        "halt_checkpoint": None,
        "halt_reason": None,
    }
    (run.run_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    save_manifest(run.manifest_path, manifest)
    if run.drift_state.exists():
        run.drift_state.unlink()
    if run.drift_progress.exists():
        run.drift_progress.unlink()
    return manifest


def ensure_run_ready(
    settings: Settings,
    run: DriftRun,
    *,
    reset: bool = False,
) -> dict[str, Any]:
    """Auto-init on first use; re-init when reset requested. Never mutates canonical seed."""
    manifest = load_manifest(run.manifest_path)
    if reset or manifest is None:
        print(f"drift run init: {run.run_name} -> {run.run_dir}", flush=True)
        return init_run(settings, run, reset=reset)

    if not run.seed_faiss.exists():
        print(f"drift run repair: copying seed snapshot into {run.run_dir}", flush=True)
        _copy_seed_snapshot(run)

    protocol = manifest.setdefault("protocol", {})
    if protocol.get("snapshot_every_n_admits") is None:
        protocol["snapshot_every_n_admits"] = (
            run.snapshot_every_n_admits
            if run.snapshot_every_n_admits is not None
            else protocol.get("val_every_n_admits", run.val_every_n_admits)
        )
        save_manifest(run.manifest_path, manifest)

    return manifest


def record_val_checkpoint(manifest: dict[str, Any], summary: dict[str, Any]) -> None:
    checkpoints = manifest.setdefault("val_checkpoints", [])
    checkpoints.append(
        {
            "run_name": summary.get("run_name"),
            "synthetic_count": summary.get("synthetic_count"),
            "n_val": summary.get("n_val"),
            "mean_token_f1": summary.get("mean_token_f1"),
            "detail_path": summary.get("detail_path"),
            "timestamp": summary.get("timestamp"),
        }
    )
    manifest["synthetic_count"] = summary.get("synthetic_count", manifest.get("synthetic_count"))
