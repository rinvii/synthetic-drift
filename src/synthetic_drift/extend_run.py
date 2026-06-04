"""Extend a finished drift run from block A (e.g. 500) to A+B (e.g. 1000) using a prepared plan."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from .download_nq import load_jsonl
from .drift_run import load_manifest, save_manifest


def _load_plan(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def extend_run_manifest(
    manifest_path: Path,
    plan: dict,
    *,
    install_pool: bool = True,
    dry_run: bool = False,
) -> dict:
    """Append block B qids to manifest after block A completed."""
    manifest = load_manifest(manifest_path)
    if manifest is None:
        raise FileNotFoundError(manifest_path)

    cursor = int(manifest.get("train_cursor", 0))
    steps_total = int(manifest.get("steps_total", 0))
    train_qids: list[str] = list(manifest.get("train_qids", []))
    block_a_n = int(plan["block_a_n"])
    block_b_qids: list[str] = list(plan["block_b_qids"])

    if len(train_qids) != block_a_n:
        raise ValueError(
            f"manifest has {len(train_qids)} train_qids, plan block_a_n={block_a_n}"
        )
    if cursor != steps_total or cursor != block_a_n:
        raise ValueError(
            f"run not at end of block A: cursor={cursor} steps_total={steps_total} "
            f"(expected {block_a_n})"
        )
    if not manifest.get("finished"):
        raise ValueError(
            "manifest finished=false — wait for the loop to finish block A "
            "(or stop the loop before extending)"
        )

    pool_path = Path(plan["out_path"])
    if not pool_path.is_file():
        raise FileNotFoundError(pool_path)

    pool_rows = load_jsonl(pool_path)
    pool_by_qid = {r["qid"]: r for r in pool_rows}
    base_path = Path(plan["base_path"])
    base_qids = {r["qid"] for r in load_jsonl(base_path)}

    if set(train_qids) != base_qids:
        raise ValueError("manifest train_qids set != base pool qids")
    if set(block_b_qids) & set(train_qids):
        raise ValueError("block B overlaps manifest train_qids")
    if len(block_b_qids) != len(set(block_b_qids)):
        raise ValueError("duplicate qids in block B plan")

    missing = (set(train_qids) | set(block_b_qids)) - set(pool_by_qid)
    if missing:
        raise ValueError(f"pool missing {len(missing)} qids (e.g. {next(iter(missing))})")

    expected_len = block_a_n + len(block_b_qids)
    if len(pool_rows) != expected_len:
        raise ValueError(f"pool row count {len(pool_rows)} != {expected_len}")

    new_train_qids = train_qids + block_b_qids
    updates = {
        "train_qids": new_train_qids,
        "steps_total": len(new_train_qids),
        "finished": False,
        "protocol": {
            **manifest.get("protocol", {}),
            "train_limit": len(new_train_qids),
            "extended_from_steps": block_a_n,
            "block_b_shuffle_seed": plan.get("block_b_shuffle_seed"),
            "extended_at": datetime.now(UTC).isoformat(),
            "continue_pool": str(pool_path.resolve()),
        },
    }

    report = {
        "dry_run": dry_run,
        "manifest_path": str(manifest_path.resolve()),
        "block_a_n": block_a_n,
        "block_b_n": len(block_b_qids),
        "new_steps_total": len(new_train_qids),
        "synthetic_count": manifest.get("synthetic_count"),
        "install_pool": install_pool,
    }

    if dry_run:
        return report

    manifest.update(updates)
    save_manifest(manifest_path, manifest)

    if install_pool:
        nq_dir = pool_path.parent
        active = nq_dir / "train_pool.jsonl"
        backup = nq_dir / "train_pool_500.jsonl.bak"
        if active.exists() and not backup.exists():
            shutil.copy2(active, backup)
        shutil.copy2(pool_path, active)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "After block A finishes, append block B train qids to the experiment manifest. "
            "Do not run while the drift loop is active on this experiment."
        )
    )
    parser.add_argument(
        "experiment_dir",
        type=Path,
        help="Experiment directory (e.g. experiments/default)",
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=Path("data/nq/train_pool_1000_continue.jsonl.plan.json"),
        help="Plan JSON from synthetic-extend-train-pool",
    )
    parser.add_argument(
        "--no-install-pool",
        action="store_true",
        help="Only update manifest; do not copy continue pool over data/nq/train_pool.jsonl",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest_path = args.experiment_dir / "manifest.json"
    plan = _load_plan(args.plan)
    report = extend_run_manifest(
        manifest_path,
        plan,
        install_pool=not args.no_install_pool,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
