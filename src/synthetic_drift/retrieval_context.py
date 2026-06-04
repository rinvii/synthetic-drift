"""Retrieval post-processing: neighbor chunks and context assembly."""

from __future__ import annotations

from collections import defaultdict

from .records import Record


def build_seed_chunk_index(
    records: dict[str, Record],
) -> dict[str, dict[int, str]]:
    """Map document_url -> chunk_idx -> record_id for seed chunks."""
    by_url: dict[str, dict[int, str]] = defaultdict(dict)
    for record_id, rec in records.items():
        if rec.kind != "seed":
            continue
        url = str(rec.metadata.get("document_url") or "")
        chunk_idx = rec.metadata.get("chunk_idx")
        if url and chunk_idx is not None:
            by_url[url][int(chunk_idx)] = record_id
    return by_url


def expand_neighbor_hits(
    hits: list[tuple[str, float, str]],
    records: dict[str, Record],
    chunk_index: dict[str, dict[int, str]],
    *,
    window: int,
) -> list[tuple[str, float, str]]:
    """Add adjacent seed chunks from the same page (distance penalty)."""
    if window <= 0:
        return hits
    seen = {rid for rid, _, _ in hits}
    extra: list[tuple[str, float, str]] = []
    max_dist = max((d for _, d, _ in hits), default=1.0) + 1.0
    for record_id, dist, kind in hits:
        if kind != "seed":
            continue
        rec = records.get(record_id)
        if rec is None:
            continue
        url = str(rec.metadata.get("document_url") or "")
        chunk_idx = rec.metadata.get("chunk_idx")
        if not url or chunk_idx is None:
            continue
        siblings = chunk_index.get(url, {})
        for offset in range(-window, window + 1):
            if offset == 0:
                continue
            neighbor_id = siblings.get(int(chunk_idx) + offset)
            if neighbor_id and neighbor_id not in seen:
                seen.add(neighbor_id)
                extra.append((neighbor_id, dist + max_dist * 0.01 * abs(offset), "seed"))
    merged = list(hits) + extra
    merged.sort(key=lambda item: item[1])
    return merged
