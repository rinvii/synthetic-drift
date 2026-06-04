"""Reset an experiment directory to clean block A (e.g. 500 admits) after a bad extend."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

import faiss
import numpy as np

from .drift_run import MANIFEST_VERSION, save_manifest
from .index_store import VectorIndex


_CHECKPOINT_RE = re.compile(r"checkpoint_(\d+)$")


def _checkpoint_n(name: str) -> int | None:
    match = _CHECKPOINT_RE.match(name)
    return int(match.group(1)) if match else None


def _truncate_synth_index(synth_faiss: Path, synth_id_map: Path, *, keep_n: int) -> None:
    index = VectorIndex.load(synth_faiss, synth_id_map)
    if index.size < keep_n:
        raise ValueError(f"synth index size {index.size} < keep_n={keep_n}")
    if index.size == keep_n:
        return
    raw = faiss.read_index(str(synth_faiss))
    ids = index.ids[:keep_n]
    vectors = np.vstack([raw.reconstruct(i) for i in range(keep_n)]).astype(np.float32)
    trimmed = VectorIndex.empty(index.dim)
    trimmed.add(vectors, ids)
    trimmed.save(synth_faiss, synth_id_map)


def reset_experiment_to_block_a(
    experiment_dir: Path,
    *,
    block_a_n: int = 500,
    data_dir: Path | None = None,
    archive_dir: Path | None = None,
) -> dict:
    """Truncate run artifacts to the first `block_a_n` synthetic admits."""
    experiment_dir = experiment_dir.resolve()
    manifest_path = experiment_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_qids = list(manifest.get("train_qids", []))
    if len(train_qids) < block_a_n:
        raise ValueError(f"manifest has only {len(train_qids)} train_qids, need {block_a_n}")

    data_dir = data_dir or (experiment_dir.parents[1] / "data")
    nq = data_dir / "nq"
    pool_bak = nq / "train_pool_500.jsonl.bak"
    pool_active = nq / "train_pool.jsonl"

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    archive = archive_dir or (experiment_dir.parent / f"{experiment_dir.name}-post-block-b-archive-{ts}")
    archive.mkdir(parents=True, exist_ok=True)

    # Archive truncated / removed artifacts
    for name in ("synthetic.jsonl", "drift.csv", "drift_progress.jsonl", "manifest.json"):
        src = experiment_dir / name
        if src.exists():
            shutil.copy2(src, archive / name)

    synth_path = experiment_dir / "synthetic.jsonl"
    lines = [ln for ln in synth_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) < block_a_n:
        raise ValueError(f"synthetic.jsonl has {len(lines)} rows, need {block_a_n}")
    kept_lines = lines[:block_a_n]
    (archive / "synthetic_block_b.jsonl").write_text(
        "\n".join(lines[block_a_n:]) + ("\n" if len(lines) > block_a_n else ""),
        encoding="utf-8",
    )
    synth_path.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")

    _truncate_synth_index(
        experiment_dir / "synth.faiss",
        experiment_dir / "synth_id_map.json",
        keep_n=block_a_n,
    )

    if pool_bak.exists():
        shutil.copy2(pool_bak, pool_active)
    else:
        raise FileNotFoundError(f"missing pool backup: {pool_bak}")

    # drift.csv — keep baseline + checkpoints <= block_a_n
    drift_csv = experiment_dir / "drift.csv"
    drift_rows: list[dict[str, str]] = []
    with drift_csv.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        for row in reader:
            if int(row["synthetic_count"]) <= block_a_n:
                drift_rows.append(row)
    if not fieldnames:
        raise ValueError("drift.csv has no header")
    with drift_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(drift_rows)

    # drift_progress — keep events with synthetic_count <= block_a_n
    progress_path = experiment_dir / "drift_progress.jsonl"
    if progress_path.exists():
        kept_progress: list[str] = []
        for line in progress_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if int(event.get("synthetic_count", 0)) <= block_a_n:
                kept_progress.append(line)
        progress_path.write_text(
            "\n".join(kept_progress) + ("\n" if kept_progress else ""),
            encoding="utf-8",
        )

    # val/ — keep baseline + checkpoint <= block_a_n (complete files only)
    val_dir = experiment_dir / "val"
    val_archive = archive / "val"
    val_archive.mkdir(parents=True, exist_ok=True)
    removed_val: list[str] = []
    for path in list(val_dir.glob("val_*")):
        stem = path.name.removesuffix(".partial")
        name = Path(stem).stem.removeprefix("val_")
        if name == "baseline":
            continue
        n = _checkpoint_n(name)
        if n is None or n > block_a_n or path.name.endswith(".partial"):
            shutil.move(str(path), str(val_archive / path.name))
            removed_val.append(path.name)

    # Rebuild manifest val_checkpoints from drift.csv + val files on disk
    val_checkpoints: list[dict] = []
    for row in drift_rows:
        if row["run_name"] == "baseline":
            continue
        detail = val_dir / f"val_{row['run_name']}.jsonl"
        if not detail.exists():
            continue
        val_checkpoints.append(
            {
                "run_name": row["run_name"],
                "synthetic_count": int(row["synthetic_count"]),
                "n_val": int(row.get("n_val", 100)),
                "mean_token_f1": float(row["mean_token_f1"]),
                "detail_path": str(detail.resolve()),
                "timestamp": row.get("timestamp", ""),
            }
        )

    protocol = dict(manifest.get("protocol", {}))
    protocol.pop("extended_from_steps", None)
    protocol.pop("extended_at", None)
    protocol.pop("block_b_shuffle_seed", None)
    protocol.pop("continue_pool", None)
    protocol["train_limit"] = block_a_n

    new_manifest = {
        "version": manifest.get("version", MANIFEST_VERSION),
        "run_name": manifest.get("run_name", experiment_dir.name),
        "created_at": manifest.get("created_at", datetime.now(UTC).isoformat()),
        "protocol": protocol,
        "paths": manifest.get("paths", {}),
        "train_qids": train_qids[:block_a_n],
        "train_cursor": block_a_n,
        "steps_total": block_a_n,
        "synthetic_count": block_a_n,
        "finished": True,
        "val_checkpoints": val_checkpoints,
    }
    save_manifest(manifest_path, new_manifest)

    return {
        "experiment_dir": str(experiment_dir),
        "archive_dir": str(archive),
        "block_a_n": block_a_n,
        "drift_rows": len(drift_rows),
        "val_checkpoints": len(val_checkpoints),
        "removed_val_files": len(removed_val),
        "train_pool_restored_from": str(pool_bak),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reset experiments/<name> to clean block A (truncate block B admits and vals)."
    )
    parser.add_argument("experiment_dir", type=Path, help="e.g. experiments/default")
    parser.add_argument("--block-a-n", type=int, default=500)
    parser.add_argument("--archive-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        manifest = json.loads((args.experiment_dir / "manifest.json").read_text(encoding="utf-8"))
        synth_lines = sum(
            1
            for _ in (args.experiment_dir / "synthetic.jsonl").read_text(encoding="utf-8").splitlines()
            if _.strip()
        )
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "cursor": manifest.get("train_cursor"),
                    "steps_total": manifest.get("steps_total"),
                    "synthetic_jsonl_lines": synth_lines,
                    "would_reset_to": args.block_a_n,
                },
                indent=2,
            )
        )
        return

    report = reset_experiment_to_block_a(
        args.experiment_dir,
        block_a_n=args.block_a_n,
        archive_dir=args.archive_dir,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
