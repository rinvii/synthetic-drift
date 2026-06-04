"""Phase 0: chunk seed passages and build seed FAISS index."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

from .chunking import chunk_text
from .config import Settings, assert_disjoint_pools, load_settings
from .index_store import VectorIndex
from .ollama import OllamaError, embed_texts
from .records import Record, write_jsonl


def load_seed_passages(path: Path) -> list[dict]:
    rows: list[dict] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def passage_header(passage: dict) -> str:
    url = str(passage.get("document_url") or "").strip()
    title = str(passage.get("title") or "").strip()
    if not title and url:
        slug = url.split("/")[-1].split("?")[0].replace("_", " ")
        title = slug or url
    if title and url:
        return f"Document: {title}\nSource: {url}\n\n"
    if url:
        return f"Source: {url}\n\n"
    return ""


def truncate_passage(text: str, max_chars: int) -> tuple[str, bool, int]:
    text = text.strip()
    original_len = len(text)
    if original_len <= max_chars:
        return text, False, original_len
    cut = text[:max_chars]
    last_space = cut.rfind(" ")
    if last_space > max_chars // 2:
        cut = cut[:last_space]
    return cut.strip(), True, original_len


def build_seed_records(
    passages: list[dict],
    *,
    chunk_size: int,
    chunk_overlap: int,
    max_passage_chars: int,
    limit_passages: int | None = None,
    chunk_headers: bool = True,
) -> tuple[list[Record], dict]:
    records: list[Record] = []
    truncated_passages = 0
    seq = 0
    subset = passages[: limit_passages or len(passages)]
    for passage in subset:
        raw_text = str(passage.get("document_text") or "").strip()
        if not raw_text:
            continue
        text, truncated, original_len = truncate_passage(raw_text, max_passage_chars)
        if truncated:
            truncated_passages += 1
        url = passage.get("document_url", "")
        passage_id = passage.get("passage_id", "")
        header = passage_header(passage) if chunk_headers else ""
        for chunk_idx, chunk in enumerate(
            chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        ):
            seq += 1
            record_id = f"seed_{seq:06d}"
            body = f"{header}{chunk}" if header else chunk
            records.append(
                Record(
                    record_id=record_id,
                    kind="seed",
                    text=body,
                    index_text=body,
                    metadata={
                        "source": "nq",
                        "document_url": url,
                        "passage_id": passage_id,
                        "chunk_idx": chunk_idx,
                        "truncated": truncated,
                        "original_chars": original_len,
                        "indexed_chars": len(text),
                    },
                )
            )
    stats = {
        "passages_processed": len(subset),
        "truncated_passages": truncated_passages,
        "seed_chunks": len(records),
    }
    return records, stats


def estimate_ingest(
    settings: Settings,
    *,
    limit_passages: int | None = None,
    passages_path: Path | None = None,
) -> dict:
    passages_path = passages_path or settings.data_dir / "nq" / "seed_passages.jsonl.gz"
    passages = load_seed_passages(passages_path)
    _, stats = build_seed_records(
        passages,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        max_passage_chars=settings.max_passage_chars,
        limit_passages=limit_passages,
        chunk_headers=settings.chunk_headers,
    )
    stats.update(
        {
            "passages_path": str(passages_path),
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "max_passage_chars": settings.max_passage_chars,
        }
    )
    return stats


def ingest_seed(
    settings: Settings,
    *,
    force: bool = False,
    limit_passages: int | None = None,
    passages_path: Path | None = None,
    seed_records_path: Path | None = None,
    seed_index_path: Path | None = None,
    seed_id_map_path: Path | None = None,
    synth_index_path: Path | None = None,
    synth_id_map_path: Path | None = None,
    synthetic_records_path: Path | None = None,
) -> dict:
    nq_dir = settings.data_dir / "nq"
    passages_path = passages_path or nq_dir / "seed_passages.jsonl.gz"
    seed_records_path = seed_records_path or settings.data_dir / "records" / "seed.jsonl"
    seed_index_path = seed_index_path or settings.index_dir / "seed.faiss"
    seed_id_map_path = seed_id_map_path or settings.index_dir / "seed_id_map.json"

    if seed_index_path.exists() and not force:
        raise FileExistsError(f"{seed_index_path} already exists. Pass --force to rebuild.")

    if passages_path == nq_dir / "seed_passages.jsonl.gz":
        assert_disjoint_pools(settings.data_dir / "nq")
    passages = load_seed_passages(passages_path)
    records, build_stats = build_seed_records(
        passages,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        max_passage_chars=settings.max_passage_chars,
        limit_passages=limit_passages,
        chunk_headers=settings.chunk_headers,
    )
    if not records:
        raise RuntimeError("No seed records produced")

    workers = settings.embed_workers
    print(
        f"ingest plan: {build_stats['seed_chunks']} chunks "
        f"({build_stats['truncated_passages']}/{build_stats['passages_processed']} passages truncated "
        f"at {settings.max_passage_chars} chars)",
        flush=True,
    )
    print(
        f"ollama embed: {settings.ollama_url} model={settings.ollama_embed_model} workers={workers}",
        flush=True,
    )

    started = time.perf_counter()
    batch_size = 100
    vectors: list[list[float]] = []
    texts = [r.index_text for r in records]
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        vectors.extend(
            embed_texts(
                settings.ollama_url,
                settings.ollama_embed_model,
                batch,
                max_workers=workers,
            )
        )
        done = len(vectors)
        if done % 100 == 0 or done == len(records):
            elapsed = time.perf_counter() - started
            rate = done / elapsed if elapsed > 0 else 0.0
            remaining = (len(records) - done) / rate if rate > 0 else 0.0
            print(
                f"embedded {done}/{len(records)} ({rate:.1f} chunks/s, ~{remaining / 60:.1f} min left)",
                flush=True,
            )

    dim = len(vectors[0])
    matrix = np.array(vectors, dtype=np.float32)
    index = VectorIndex(dim)
    index.add(matrix, [r.record_id for r in records])
    index.save(seed_index_path, seed_id_map_path)
    write_jsonl(seed_records_path, [r.to_dict() for r in records])

    synth_index_path = synth_index_path or settings.index_dir / "synth.faiss"
    synth_id_map_path = synth_id_map_path or settings.index_dir / "synth_id_map.json"
    empty = VectorIndex.empty(dim)
    empty.save(synth_index_path, synth_id_map_path)
    synthetic_records_path = synthetic_records_path or settings.data_dir / "records" / "synthetic.jsonl"
    synthetic_records_path.parent.mkdir(parents=True, exist_ok=True)
    synthetic_records_path.touch(exist_ok=True)

    elapsed = time.perf_counter() - started
    summary = {
        **build_stats,
        "embedding_dim": dim,
        "elapsed_seconds": round(elapsed, 1),
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "max_passage_chars": settings.max_passage_chars,
        "seed_index": str(seed_index_path),
        "seed_records": str(seed_records_path),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest NQ seed passages into FAISS.")
    parser.add_argument("--force", action="store_true", help="Rebuild even if index exists")
    parser.add_argument(
        "--limit-passages",
        type=int,
        default=None,
        help="Smoke test: only ingest first N passages",
    )
    parser.add_argument(
        "--estimate",
        action="store_true",
        help="Print chunk count plan and exit (no Ollama calls)",
    )
    parser.add_argument("--passages-path", type=Path, default=None)
    parser.add_argument("--seed-records-path", type=Path, default=None)
    parser.add_argument("--seed-index-path", type=Path, default=None)
    parser.add_argument("--seed-id-map-path", type=Path, default=None)
    parser.add_argument("--synth-index-path", type=Path, default=None)
    parser.add_argument("--synth-id-map-path", type=Path, default=None)
    parser.add_argument("--synthetic-records-path", type=Path, default=None)
    args = parser.parse_args()
    settings = load_settings()
    if args.estimate:
        print(
            json.dumps(
                estimate_ingest(
                    settings,
                    limit_passages=args.limit_passages,
                    passages_path=args.passages_path,
                ),
                indent=2,
            )
        )
        return
    try:
        ingest_seed(
            settings,
            force=args.force,
            limit_passages=args.limit_passages,
            passages_path=args.passages_path,
            seed_records_path=args.seed_records_path,
            seed_index_path=args.seed_index_path,
            seed_id_map_path=args.seed_id_map_path,
            synth_index_path=args.synth_index_path,
            synth_id_map_path=args.synth_id_map_path,
            synthetic_records_path=args.synthetic_records_path,
        )
    except OllamaError as exc:
        raise SystemExit(f"Ollama error: {exc}") from exc


if __name__ == "__main__":
    main()
