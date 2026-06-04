"""Stream Natural Questions from Hugging Face and write a small local subset."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


def document_text_from_row(row: dict) -> str:
    tokens = row["document"]["tokens"]["token"]
    return " ".join(tokens)


def short_gold_from_annotations(ann: dict) -> str | None:
    for block in ann.get("short_answers") or []:
        texts = block.get("text") or []
        for text in texts:
            if text and str(text).strip():
                return str(text).strip()
    return None


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_seed_passages(path: Path) -> list[dict]:
    rows: list[dict] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_seed_passages(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def _append_seed_row(
    seed_rows: list[dict],
    seen_urls: set[str],
    *,
    url: str,
    document_text: str,
    source_example_id: str,
    source_split: str,
) -> bool:
    if url in seen_urls:
        return False
    seen_urls.add(url)
    seed_rows.append(
        {
            "passage_id": f"seed_src_{len(seed_rows)}",
            "document_url": url,
            "document_text": document_text,
            "source_example_id": source_example_id,
            "source_split": source_split,
        }
    )
    return True


def urls_from_pool(path: Path) -> set[str]:
    return {str(row["document_url"]) for row in load_jsonl(path)}


def augment_seed_from_pools(
    out_dir: Path,
    *,
    max_val_scan: int = 50_000,
    seed_path: Path | None = None,
    train_pool_path: Path | None = None,
    val_pool_path: Path | None = None,
) -> dict:
    """Add any train/val pool Wikipedia pages missing from seed_passages.jsonl.gz."""
    from datasets import load_dataset

    seed_path = seed_path or out_dir / "seed_passages.jsonl.gz"
    train_pool_path = train_pool_path or out_dir / "train_pool.jsonl"
    val_pool_path = val_pool_path or out_dir / "val_pool.jsonl"

    seed_rows = load_seed_passages(seed_path) if seed_path.exists() else []
    seen_urls = {row["document_url"] for row in seed_rows}
    train_urls = urls_from_pool(train_pool_path)
    val_urls = urls_from_pool(val_pool_path)
    target_urls = train_urls | val_urls
    needed = target_urls - seen_urls

    added_train = 0
    added_val = 0

    if needed:
        train_stream = load_dataset(
            "google-research-datasets/natural_questions",
            "default",
            split="train",
            streaming=True,
        )
        for row in train_stream:
            if not needed:
                break
            url = row["document"]["url"]
            if url not in needed:
                continue
            if _append_seed_row(
                seed_rows,
                seen_urls,
                url=url,
                document_text=document_text_from_row(row),
                source_example_id=str(row["id"]),
                source_split="train",
            ):
                added_train += 1
                needed.discard(url)

    if needed:
        val_stream = load_dataset(
            "google-research-datasets/natural_questions",
            "default",
            split="validation",
            streaming=True,
        )
        for idx, row in enumerate(val_stream):
            if not needed or idx >= max_val_scan:
                break
            url = row["document"]["url"]
            if url not in needed:
                continue
            if _append_seed_row(
                seed_rows,
                seen_urls,
                url=url,
                document_text=document_text_from_row(row),
                source_example_id=str(row["id"]),
                source_split="validation",
            ):
                added_val += 1
                needed.discard(url)

    write_seed_passages(seed_path, seed_rows)

    train_covered = len(train_urls & seen_urls)
    val_covered = len(val_urls & seen_urls)
    stats = {
        "seed_path": str(seed_path),
        "train_pool_path": str(train_pool_path),
        "val_pool_path": str(val_pool_path),
        "unique_seed_documents": len(seed_rows),
        "added_from_train_stream": added_train,
        "added_from_val_stream": added_val,
        "train_urls_in_pools": len(train_urls),
        "val_urls_in_pools": len(val_urls),
        "train_urls_with_seed_text": train_covered,
        "val_urls_with_seed_text": val_covered,
        "urls_still_missing": len(needed),
        "missing_sample": sorted(needed)[:5],
    }
    return stats


def download_nq_subset(
    out_dir: Path,
    *,
    train_limit: int,
    val_limit: int,
) -> dict:
    from datasets import load_dataset

    train_pool: list[dict] = []
    val_pool: list[dict] = []
    seen_urls: set[str] = set()
    seed_rows: list[dict] = []
    seed_from_train = 0
    seed_from_val = 0

    train_stream = load_dataset(
        "google-research-datasets/natural_questions",
        "default",
        split="train",
        streaming=True,
    )
    for idx, row in enumerate(train_stream):
        if idx >= train_limit:
            break
        qid = f"train_{row['id']}"
        question = row["question"]["text"].strip()
        gold = short_gold_from_annotations(row["annotations"])
        if not question or not gold:
            continue
        url = row["document"]["url"]
        train_pool.append(
            {
                "qid": qid,
                "example_id": row["id"],
                "question": question,
                "gold": gold,
                "document_url": url,
            }
        )
        if _append_seed_row(
            seed_rows,
            seen_urls,
            url=url,
            document_text=document_text_from_row(row),
            source_example_id=str(row["id"]),
            source_split="train",
        ):
            seed_from_train += 1

    val_stream = load_dataset(
        "google-research-datasets/natural_questions",
        "default",
        split="validation",
        streaming=True,
    )
    for idx, row in enumerate(val_stream):
        if idx >= val_limit:
            break
        qid = f"val_{row['id']}"
        question = row["question"]["text"].strip()
        gold = short_gold_from_annotations(row["annotations"])
        if not question or not gold:
            continue
        url = row["document"]["url"]
        val_pool.append(
            {
                "qid": qid,
                "example_id": row["id"],
                "question": question,
                "gold": gold,
                "document_url": url,
            }
        )
        if _append_seed_row(
            seed_rows,
            seen_urls,
            url=url,
            document_text=document_text_from_row(row),
            source_example_id=str(row["id"]),
            source_split="validation",
        ):
            seed_from_val += 1

    train_qids = {r["qid"] for r in train_pool}
    val_qids = {r["qid"] for r in val_pool}
    overlap = train_qids & val_qids
    if overlap:
        raise RuntimeError(f"Train/val qid overlap: {len(overlap)} examples")

    write_jsonl(out_dir / "train_pool.jsonl", train_pool)
    write_jsonl(out_dir / "val_pool.jsonl", val_pool)
    write_seed_passages(out_dir / "seed_passages.jsonl.gz", seed_rows)

    train_urls = {r["document_url"] for r in train_pool}
    val_urls = {r["document_url"] for r in val_pool}
    seed_urls = {r["document_url"] for r in seed_rows}

    manifest = {
        "source": "huggingface:google-research-datasets/natural_questions",
        "train_limit_requested": train_limit,
        "val_limit_requested": val_limit,
        "train_pool_count": len(train_pool),
        "val_pool_count": len(val_pool),
        "unique_seed_documents": len(seed_rows),
        "seed_pages_from_train_stream": seed_from_train,
        "seed_pages_from_val_stream": seed_from_val,
        "train_urls_covered_in_seed": len(train_urls & seed_urls),
        "val_urls_covered_in_seed": len(val_urls & seed_urls),
        "note": (
            "seed_passages = unique Wikipedia pages for train+val pools (passage text only); "
            "val Q&A never admitted to index."
        ),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a small NQ subset via Hugging Face.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/nq"))
    parser.add_argument("--train-limit", type=int, default=2000)
    parser.add_argument("--val-limit", type=int, default=800)
    parser.add_argument("--max-val-scan", type=int, default=50_000)
    parser.add_argument("--seed-path", type=Path, default=None)
    parser.add_argument("--train-pool", type=Path, default=None)
    parser.add_argument("--val-pool", type=Path, default=None)
    parser.add_argument(
        "--augment-seed-only",
        action="store_true",
        help="Keep existing pools; add missing train/val Wikipedia pages to seed_passages",
    )
    args = parser.parse_args()

    if args.augment_seed_only:
        stats = augment_seed_from_pools(
            args.out_dir,
            max_val_scan=args.max_val_scan,
            seed_path=args.seed_path,
            train_pool_path=args.train_pool,
            val_pool_path=args.val_pool,
        )
        print(json.dumps(stats, indent=2))
        if stats["urls_still_missing"]:
            raise SystemExit(
                f"{stats['urls_still_missing']} pool URLs still lack seed text; "
                "try increasing scan or re-run full download."
            )
        return

    manifest = download_nq_subset(
        args.out_dir,
        train_limit=args.train_limit,
        val_limit=args.val_limit,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
