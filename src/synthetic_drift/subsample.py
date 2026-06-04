"""Subsample train/val pools and filter seed passages to matching URLs."""

from __future__ import annotations

import argparse
import gzip
import json
import random
import shutil
from pathlib import Path

from .config import assert_disjoint_pools, project_root
from .download_nq import load_seed_passages, write_jsonl, write_seed_passages
from .records import load_jsonl


def backup_full_nq(data_dir: Path) -> Path:
    full_dir = data_dir / "full"
    full_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train_pool.jsonl", "val_pool.jsonl", "seed_passages.jsonl.gz", "manifest.json"):
        src = data_dir / name
        if src.exists():
            shutil.copy2(src, full_dir / name)
    return full_dir


def subsample_nq(
    data_dir: Path,
    *,
    train_n: int | None,
    val_n: int,
    seed: int = 42,
    backup: bool = True,
    val_only: bool = False,
) -> dict:
    train_path = data_dir / "train_pool.jsonl"
    val_path = data_dir / "val_pool.jsonl"
    seed_path = data_dir / "seed_passages.jsonl.gz"

    train_rows = load_jsonl(train_path)
    val_rows = load_jsonl(val_path)
    if val_only:
        train_sub = train_rows
        effective_train_n = len(train_rows)
    else:
        if train_n is None:
            raise ValueError("train_n is required unless val_only=True")
        if train_n > len(train_rows):
            raise ValueError(f"train_n={train_n} > pool size {len(train_rows)}")
        effective_train_n = train_n
    if val_n > len(val_rows):
        raise ValueError(f"val_n={val_n} > pool size {len(val_rows)}")

    if backup:
        backup_full_nq(data_dir)

    rng = random.Random(seed)
    if not val_only:
        train_sub = rng.sample(train_rows, effective_train_n)
    val_sub = rng.sample(val_rows, val_n)

    if not val_only:
        write_jsonl(train_path, train_sub)
    write_jsonl(val_path, val_sub)

    target_urls = {r["document_url"] for r in train_sub} | {r["document_url"] for r in val_sub}
    all_seed = load_seed_passages(seed_path)
    seed_sub = [row for row in all_seed if row["document_url"] in target_urls]
    missing = target_urls - {row["document_url"] for row in seed_sub}
    if missing:
        raise RuntimeError(f"{len(missing)} pool URLs lack seed text; re-run augment-seed")

    write_seed_passages(seed_path, seed_sub)

    assert_disjoint_pools(data_dir)

    stats = {
        "seed": seed,
        "val_only": val_only,
        "train_n": len(train_sub),
        "val_n": val_n,
        "unique_seed_pages": len(seed_sub),
        "train_unique_urls": len({r["document_url"] for r in train_sub}),
        "val_unique_urls": len({r["document_url"] for r in val_sub}),
        "backup_dir": str(data_dir / "full") if backup else None,
    }
    manifest = {
        "subsampled": True,
        **stats,
        "note": "Pools subsampled; seed_passages filtered to union of pool document_urls.",
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Subsample NQ pools and matching seed pages.")
    parser.add_argument("--data-dir", type=Path, default=project_root() / "data" / "nq")
    parser.add_argument("--train-n", type=int, default=500)
    parser.add_argument("--val-n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--val-only",
        action="store_true",
        help="Subsample val only; leave train_pool.jsonl unchanged",
    )
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args()
    stats = subsample_nq(
        args.data_dir,
        train_n=None if args.val_only else args.train_n,
        val_n=args.val_n,
        seed=args.seed,
        backup=not args.no_backup,
        val_only=args.val_only,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
