"""Build a prefix-preserving train pool (block A + disjoint block B) for run continuation."""

from __future__ import annotations

import argparse
import json
import random
from datetime import UTC, datetime
from pathlib import Path

from .download_nq import load_jsonl, short_gold_from_annotations, write_jsonl


def stream_disjoint_rows(
    *,
    exclude_qids: set[str],
    target_n: int,
    scan_limit: int,
) -> list[dict]:
    from datasets import load_dataset

    rows: list[dict] = []
    scanned = 0
    stream = load_dataset(
        "google-research-datasets/natural_questions",
        "default",
        split="train",
        streaming=True,
    )
    for row in stream:
        scanned += 1
        if scanned > scan_limit:
            break
        qid = f"train_{row['id']}"
        if qid in exclude_qids:
            continue
        question = row["question"]["text"].strip()
        gold = short_gold_from_annotations(row["annotations"])
        if not question or not gold:
            continue
        rows.append(
            {
                "qid": qid,
                "example_id": row["id"],
                "question": question,
                "gold": gold,
                "document_url": row["document"]["url"],
            }
        )
        if len(rows) >= target_n:
            break
    return rows


def extend_train_pool(
    base_path: Path,
    val_path: Path,
    out_path: Path,
    *,
    add_n: int,
    scan_limit: int,
    block_shuffle_seed: int = 43,
) -> dict:
    """Write block A (exact copy of base) + shuffled block B; return plan metadata."""
    base_rows = load_jsonl(base_path)
    val_rows = load_jsonl(val_path)
    val_qids = {r["qid"] for r in val_rows}
    base_qids = [r["qid"] for r in base_rows]
    reserved = val_qids | set(base_qids)

    if len(base_rows) != len(set(base_qids)):
        raise ValueError(f"duplicate qids in base pool: {base_path}")
    overlap = val_qids & set(base_qids)
    if overlap:
        raise ValueError(f"base pool overlaps val by {len(overlap)} qids")

    new_rows = stream_disjoint_rows(
        exclude_qids=reserved,
        target_n=add_n,
        scan_limit=scan_limit,
    )
    if len(new_rows) < add_n:
        raise RuntimeError(
            f"only found {len(new_rows)} new rows (need {add_n}); raise --scan-limit"
        )

    rng = random.Random(block_shuffle_seed)
    rng.shuffle(new_rows)
    new_qids = {r["qid"] for r in new_rows}
    if new_qids & reserved:
        raise RuntimeError("block B overlaps reserved qids after stream")

    combined = base_rows + new_rows
    write_jsonl(out_path, combined)

    return {
        "version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "base_path": str(base_path.resolve()),
        "val_path": str(val_path.resolve()),
        "out_path": str(out_path.resolve()),
        "block_a_n": len(base_rows),
        "block_b_n": len(new_rows),
        "block_b_shuffle_seed": block_shuffle_seed,
        "block_b_qids": [r["qid"] for r in new_rows],
        "scan_limit": scan_limit,
        "reserved_qids_n": len(reserved),
        "note": (
            "Block A is an exact copy of base_path row order. "
            "Append block_b_qids to manifest train_qids after the run finishes block A."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Append disjoint train rows to an existing pool (block A unchanged). "
            "Safe while a run is in progress — does not touch experiment manifest."
        )
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=Path("data/nq/train_pool.jsonl"),
        help="Current 500-row pool (block A)",
    )
    parser.add_argument(
        "--val",
        type=Path,
        default=Path("data/nq/val_pool.jsonl"),
        help="Val pool (excluded from block B)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/nq/train_pool_1000_continue.jsonl"),
        help="Output pool (block A + block B)",
    )
    parser.add_argument("--add", type=int, default=500, help="Rows to add in block B")
    parser.add_argument(
        "--scan-limit",
        type=int,
        default=50_000,
        help="Max NQ train examples to stream while filling block B",
    )
    parser.add_argument(
        "--block-shuffle-seed",
        type=int,
        default=43,
        help="Shuffle seed for block B qid order before manifest append",
    )
    args = parser.parse_args()

    plan = extend_train_pool(
        args.base,
        args.val,
        args.out,
        add_n=args.add,
        scan_limit=args.scan_limit,
        block_shuffle_seed=args.block_shuffle_seed,
    )
    plan_path = args.out.with_suffix(args.out.suffix + ".plan.json")
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    train_qids = {r["qid"] for r in load_jsonl(args.out)}
    val_qids = {r["qid"] for r in load_jsonl(args.val)}
    overlap = train_qids & val_qids
    if overlap:
        raise RuntimeError(f"combined pool overlaps val: {len(overlap)} qids")

    print(
        json.dumps(
            {
                "out": str(args.out),
                "plan": str(plan_path),
                "block_a_n": plan["block_a_n"],
                "block_b_n": plan["block_b_n"],
                "train_val_overlap": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
