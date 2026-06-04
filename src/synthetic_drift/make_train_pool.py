"""Create an expanded NQ train pool without overwriting the default one.

This exists so we can generate e.g. data/nq/train_pool_1000.jsonl while keeping
data/nq/train_pool.jsonl (the current experiment’s pool) unchanged.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .download_nq import short_gold_from_annotations, write_jsonl


def make_train_pool(
    out_path: Path,
    *,
    target_n: int,
    scan_limit: int,
) -> dict:
    """Stream NQ train split and write `target_n` rows with short answers."""
    from datasets import load_dataset

    pool: list[dict] = []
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
        question = row["question"]["text"].strip()
        gold = short_gold_from_annotations(row["annotations"])
        if not question or not gold:
            continue
        pool.append(
            {
                "qid": f"train_{row['id']}",
                "example_id": row["id"],
                "question": question,
                "gold": gold,
                "document_url": row["document"]["url"],
            }
        )
        if len(pool) >= target_n:
            break

    write_jsonl(out_path, pool)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split": "train",
        "target_n": target_n,
        "written_n": len(pool),
        "scan_limit": scan_limit,
        "scanned_n": scanned,
        "note": "Rows require non-empty short gold answer; may need higher scan_limit.",
    }
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write an expanded NQ train_pool JSONL without overwriting data/nq/train_pool.jsonl."
    )
    parser.add_argument("--out", type=Path, default=Path("data/nq/train_pool_1000.jsonl"))
    parser.add_argument("--n", type=int, default=1000, help="Target number of train rows to write")
    parser.add_argument(
        "--scan-limit",
        type=int,
        default=20_000,
        help="Max streamed examples to scan (many NQ examples have no short answer)",
    )
    args = parser.parse_args()

    manifest = make_train_pool(args.out, target_n=args.n, scan_limit=args.scan_limit)
    manifest_path = args.out.with_suffix(args.out.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(args.out), **manifest}, indent=2))


if __name__ == "__main__":
    main()

