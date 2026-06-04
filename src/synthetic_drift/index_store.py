"""FAISS vector index with record_id mapping."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np


class VectorIndex:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._index: faiss.Index = faiss.IndexFlatL2(dim)
        self.ids: list[str] = []

    @property
    def size(self) -> int:
        return int(self._index.ntotal)

    def add(self, vectors: np.ndarray, record_ids: list[str]) -> None:
        if vectors.shape[0] != len(record_ids):
            raise ValueError("vectors and record_ids length mismatch")
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        self._index.add(vectors.astype(np.float32))
        self.ids.extend(record_ids)

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        if self.size == 0:
            return []
        k = min(k, self.size)
        distances, indices = self._index.search(query.reshape(1, -1).astype(np.float32), k)
        hits: list[tuple[str, float]] = []
        for dist, idx in zip(distances[0], indices[0], strict=True):
            if idx < 0:
                continue
            hits.append((self.ids[int(idx)], float(dist)))
        return hits

    def save(self, index_path: Path, id_map_path: Path) -> None:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(index_path))
        id_map_path.write_text(json.dumps(self.ids, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_path: Path, id_map_path: Path) -> VectorIndex:
        loaded = faiss.read_index(str(index_path))
        dim = loaded.d
        obj = cls(dim)
        obj._index = loaded
        obj.ids = json.loads(id_map_path.read_text(encoding="utf-8"))
        if obj.size != len(obj.ids):
            raise ValueError("FAISS size does not match id map length")
        return obj

    @classmethod
    def empty(cls, dim: int) -> VectorIndex:
        return cls(dim)


def merge_search(
    seed_index: VectorIndex,
    synth_index: VectorIndex | None,
    query: np.ndarray,
    *,
    retrieve_k: int,
    top_k: int,
) -> list[tuple[str, float, str]]:
    """Retrieve up to retrieve_k per index, merge by distance, return top_k."""
    hits: list[tuple[str, float, str]] = []
    rk = max(retrieve_k, top_k)
    for record_id, dist in seed_index.search(query, rk):
        hits.append((record_id, dist, "seed"))
    if synth_index is not None and synth_index.size > 0:
        for record_id, dist in synth_index.search(query, rk):
            hits.append((record_id, dist, "synthetic"))
    hits.sort(key=lambda item: item[1])
    return hits[:top_k]
