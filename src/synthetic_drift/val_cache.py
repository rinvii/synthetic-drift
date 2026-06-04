"""Precomputed val question + gold embeddings (avoid re-embedding every val pass)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Settings, load_settings
from .ollama import OllamaError, embed_texts
from .records import load_jsonl, load_pool, write_jsonl


def cache_path(settings: Settings) -> Path:
    return settings.data_dir / "nq" / "val_embeddings.jsonl"


def load_val_embedding_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out: dict[str, dict] = {}
    for row in load_jsonl(path):
        out[row["qid"]] = row
    return out


def precompute_val_embeddings(settings: Settings, *, limit: int | None = None) -> dict:
    val_rows = load_pool(settings.data_dir / "nq" / "val_pool.jsonl")
    effective_limit = limit if limit is not None else settings.val_limit
    if effective_limit is not None:
        val_rows = val_rows[:effective_limit]
    out_path = cache_path(settings)
    workers = settings.embed_workers
    questions = [row["question"] for row in val_rows]
    golds = [row["gold"] for row in val_rows]
    print(
        f"precompute val embeddings: n={len(val_rows)} workers={workers} -> {out_path}",
        flush=True,
    )
    query_embs = embed_texts(
        settings.ollama_url,
        settings.ollama_embed_model,
        questions,
        max_workers=workers,
    )
    gold_embs = embed_texts(
        settings.ollama_url,
        settings.ollama_embed_model,
        golds,
        max_workers=workers,
    )
    rows: list[dict] = []
    for row, query_emb, gold_emb in zip(val_rows, query_embs, gold_embs, strict=True):
        rows.append(
            {
                "qid": row["qid"],
                "question": row["question"],
                "gold": row["gold"],
                "query_embedding": query_emb,
                "gold_embedding": gold_emb,
            }
        )
    write_jsonl(out_path, rows)
    return {"path": str(out_path), "count": len(rows), "dim": len(rows[0]["query_embedding"]) if rows else 0}


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute val query + gold embeddings.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing cache")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Override config val_limit (default: all val rows in pool)",
    )
    args = parser.parse_args()
    settings = load_settings()
    path = cache_path(settings)
    if path.exists() and not args.force:
        print(f"{path} already exists — skipping (use: make cache-val-force)", flush=True)
        return
    try:
        summary = precompute_val_embeddings(settings, limit=args.limit)
    except OllamaError as exc:
        raise SystemExit(f"Ollama error: {exc}") from exc
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
