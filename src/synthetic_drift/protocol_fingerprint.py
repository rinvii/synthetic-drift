"""Stable hash of RAG protocol settings for drift.csv provenance."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .config import Settings


def protocol_fingerprint(settings: Settings, *, prompt_name: str | None = None) -> str:
    payload: dict[str, Any] = {
        "ollama_model": settings.ollama_model,
        "ollama_embed_model": settings.ollama_embed_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "max_passage_chars": settings.max_passage_chars,
        "top_k": settings.top_k,
        "retrieve_k": settings.retrieve_k,
        "neighbor_window": settings.neighbor_window,
        "chunk_headers": settings.chunk_headers,
        "generate_prompt": prompt_name or settings.generate_prompt,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
