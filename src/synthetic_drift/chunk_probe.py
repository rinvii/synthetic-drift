"""Probe retrieval gold-page hit rate at different retrieve_k (no re-ingest)."""

from __future__ import annotations

import argparse
import json

import numpy as np

from .config import load_settings, nq_dir
from .index_store import VectorIndex, merge_search
from .metrics import gold_url_in_top_k, normalize_document_url
from .ollama import embed_text
from .records import load_jsonl, load_records


def probe_retrieve_k(
    settings,
    *,
    val_limit: int = 30,
    retrieve_ks: list[int] | None = None,
) -> dict:
    retrieve_ks = retrieve_ks or [12, 24, 36]
    top_k = settings.top_k
    val_rows = load_jsonl(nq_dir(settings.data_dir) / "val_pool.jsonl")[:val_limit]
    seed_index = VectorIndex.load(
        settings.index_dir / "seed.faiss",
        settings.index_dir / "seed_id_map.json",
    )
    records = load_records(settings.data_dir / "records" / "seed.jsonl")
    record_urls = {rid: str(r.metadata.get("document_url", "")) for rid, r in records.items()}

    report: dict = {"top_k": top_k, "val_limit": val_limit, "by_retrieve_k": {}}
    for rk in retrieve_ks:
        hits_rate: list[float] = []
        for row in val_rows:
            q_emb = embed_text(
                settings.ollama_url,
                settings.ollama_embed_model,
                row["question"],
            )
            q = np.array(q_emb, dtype=np.float32)
            hits = merge_search(seed_index, None, q, retrieve_k=rk, top_k=top_k)
            hit_dicts = [{"record_id": rid} for rid, _, _ in hits]
            hits_rate.append(
                gold_url_in_top_k(hit_dicts, record_urls, row.get("document_url", ""))
            )
        report["by_retrieve_k"][str(rk)] = {
            "mean_gold_url_in_top_k": sum(hits_rate) / len(hits_rate) if hits_rate else 0.0,
        }
    report["note"] = (
        "Chunk-size sweeps require re-ingest per size: "
        "uv run synthetic-ingest-seed --force (after changing chunk_size in config.toml)"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe retrieve_k vs gold URL hit rate.")
    parser.add_argument("--val-limit", type=int, default=30)
    args = parser.parse_args()
    settings = load_settings()
    print(json.dumps(probe_retrieve_k(settings, val_limit=args.val_limit), indent=2))


if __name__ == "__main__":
    main()
