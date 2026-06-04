"""Phase 0 data prep: 1000 train + val pools and seed passages scoped to those documents."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .config import assert_disjoint_pools, load_settings, project_root
from .download_nq import (
    load_jsonl,
    load_seed_passages,
    write_jsonl,
    write_seed_passages,
)
def filter_seed_passages_to_pools(
    passages_path: Path,
    train_path: Path,
    val_path: Path,
) -> dict:
    """Keep only Wikipedia passages whose URL appears in train or val pools."""
    train_urls = {r["document_url"] for r in load_jsonl(train_path)}
    val_urls = {r["document_url"] for r in load_jsonl(val_path)}
    allowed = train_urls | val_urls
    rows = load_seed_passages(passages_path)
    filtered = [r for r in rows if r.get("document_url") in allowed]
    missing = allowed - {r.get("document_url") for r in filtered}
    if missing:
        raise RuntimeError(
            f"{len(missing)} pool URLs have no passage text in {passages_path}; "
            "run download-nq or augment-seed first"
        )
    write_seed_passages(passages_path, filtered)
    return {
        "passages_before": len(rows),
        "passages_after": len(filtered),
        "train_urls": len(train_urls),
        "val_urls": len(val_urls),
        "union_urls": len(allowed),
    }


def build_train_pool_1000(
    out_path: Path,
    val_path: Path,
    *,
    target_n: int,
    shuffle_seed: int,
    scan_limit: int,
) -> dict:
    """Stream NQ until we have target_n train rows disjoint from val qids."""
    from datasets import load_dataset

    from .download_nq import short_gold_from_annotations

    val_qids = {r["qid"] for r in load_jsonl(val_path)}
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
        qid = f"train_{row['id']}"
        if qid in val_qids:
            continue
        question = row["question"]["text"].strip()
        gold = short_gold_from_annotations(row["annotations"])
        if not question or not gold:
            continue
        pool.append(
            {
                "qid": qid,
                "example_id": row["id"],
                "question": question,
                "gold": gold,
                "document_url": row["document"]["url"],
            }
        )
        if len(pool) >= target_n * 3:
            break

    rng = random.Random(shuffle_seed)
    rng.shuffle(pool)
    chosen = pool[:target_n]
    if len(chosen) < target_n:
        raise RuntimeError(f"only collected {len(chosen)} train rows (need {target_n})")

    write_jsonl(out_path, chosen)
    return {
        "target_n": target_n,
        "written_n": len(chosen),
        "scanned_n": scanned,
        "shuffle_seed": shuffle_seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 0: write train_pool.jsonl (1000), ensure val_pool exists, "
            "filter seed_passages to pool document URLs only. Does not ingest or run loop."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--train-n", type=int, default=1000)
    parser.add_argument("--shuffle-seed", type=int, default=42)
    parser.add_argument("--scan-limit", type=int, default=80_000)
    parser.add_argument("--skip-train-pool", action="store_true")
    parser.add_argument("--skip-seed-filter", action="store_true")
    args = parser.parse_args()

    settings = load_settings()
    nq = args.data_dir or (settings.data_dir / "nq")
    train_path = nq / "train_pool.jsonl"
    val_path = nq / "val_pool.jsonl"
    passages_path = nq / "seed_passages.jsonl.gz"

    report: dict = {"data_dir": str(nq.resolve())}

    if not val_path.exists():
        raise SystemExit(f"missing {val_path} — create val_pool.jsonl first (e.g. subsample --val-n 50)")

    if not args.skip_train_pool:
        report["train_pool"] = build_train_pool_1000(
            train_path,
            val_path,
            target_n=args.train_n,
            shuffle_seed=args.shuffle_seed,
            scan_limit=args.scan_limit,
        )

    assert_disjoint_pools(nq)

    if not args.skip_seed_filter:
        if not passages_path.exists():
            raise SystemExit(
                f"missing {passages_path} — run synthetic-download-nq or keep existing passages file"
            )
        report["seed_filter"] = filter_seed_passages_to_pools(
            passages_path, train_path, val_path
        )

    manifest_path = nq / "manifest.json"
    manifest = {
        "phase": 0,
        "train_n": args.train_n,
        "val_n": sum(1 for _ in load_jsonl(val_path)),
        "shuffle_seed": args.shuffle_seed,
        "note": (
            "seed_passages contains Wikipedia text only for document_url values "
            "in train_pool ∪ val_pool; run synthetic-ingest-seed to build seed.faiss"
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report["manifest"] = str(manifest_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
