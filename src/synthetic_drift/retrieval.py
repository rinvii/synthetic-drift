"""Retrieve context and generate answers."""

from __future__ import annotations

import re
from html import unescape

import numpy as np

from .config import Settings
from .index_store import VectorIndex, merge_search
from .generation import normalize_generated_answer
from .ollama import embed_text, generate_text
from .prompts import load_prompt, render_generate_prompt
from .records import Record
from .retrieval_context import build_seed_chunk_index, expand_neighbor_hits


_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _context_text(text: str) -> str:
    """Clean Wikipedia-ish markup for generation without changing indexed text."""
    text = unescape(text)
    text = _HTML_TAG_RE.sub(" ", text)
    return " ".join(text.split())


def build_context(hits: list[tuple[str, float, str]], records: dict[str, Record]) -> str:
    blocks: list[str] = []
    for record_id, _dist, kind in hits:
        record = records[record_id]
        blocks.append(f"[{kind}:{record_id}]\n{_context_text(record.text)}")
    return "\n\n".join(blocks)


def retrieve_hits(
    settings: Settings,
    *,
    question: str,
    seed_index: VectorIndex,
    synth_index: VectorIndex | None,
    records: dict[str, Record],
    seed_only: bool,
    query_embedding: list[float] | None = None,
    chunk_index: dict[str, dict[int, str]] | None = None,
) -> tuple[list[tuple[str, float, str]], list[tuple[str, float, str]]]:
    retry = {
        "max_retries": settings.ollama_max_retries,
        "retry_backoff_seconds": settings.ollama_retry_backoff_seconds,
    }
    if query_embedding is None:
        query_embedding = embed_text(
            settings.ollama_url, settings.ollama_embed_model, question, **retry
        )
    query_vec = np.array(query_embedding, dtype=np.float32)
    top_k = settings.top_k
    retrieve_k = max(settings.retrieve_k, top_k)
    if seed_only:
        merged = [(rid, dist, "seed") for rid, dist in seed_index.search(query_vec, retrieve_k)]
        hits = merged[:top_k]
    else:
        hits = merge_search(
            seed_index,
            synth_index,
            query_vec,
            retrieve_k=retrieve_k,
            top_k=top_k,
        )
    primary = hits[:top_k]
    context_hits = primary
    if settings.neighbor_window > 0:
        if chunk_index is None:
            chunk_index = build_seed_chunk_index(records)
        context_hits = expand_neighbor_hits(
            primary,
            records,
            chunk_index,
            window=settings.neighbor_window,
        )
    return primary, context_hits


def answer_question(
    settings: Settings,
    *,
    question: str,
    records: dict[str, Record],
    seed_index: VectorIndex,
    synth_index: VectorIndex | None = None,
    seed_only: bool = False,
    prompt_name: str | None = None,
    query_embedding: list[float] | None = None,
    chunk_index: dict[str, dict[int, str]] | None = None,
) -> dict:
    prompt_file = prompt_name or settings.generate_prompt
    primary_hits, context_hits = retrieve_hits(
        settings,
        question=question,
        seed_index=seed_index,
        synth_index=synth_index,
        records=records,
        seed_only=seed_only,
        query_embedding=query_embedding,
        chunk_index=chunk_index,
    )
    template = load_prompt(prompt_file)
    context = build_context(context_hits, records)
    prompt = render_generate_prompt(template=template, context=context, question=question)
    raw_answer = generate_text(
        settings.ollama_url,
        settings.ollama_model,
        prompt,
        max_retries=settings.ollama_max_retries,
        retry_backoff_seconds=settings.ollama_retry_backoff_seconds,
    )
    answer = normalize_generated_answer(raw_answer)
    seed_in_top_k = sum(1 for _, _, kind in primary_hits if kind == "seed")
    synthetic_in_top_k = sum(1 for _, _, kind in primary_hits if kind == "synthetic")
    return {
        "answer": answer,
        "answer_raw": raw_answer,
        "hits": [
            {"record_id": rid, "distance": dist, "kind": kind} for rid, dist, kind in primary_hits
        ],
        "context": context,
        "seed_in_top_k": seed_in_top_k,
        "synthetic_in_top_k": synthetic_in_top_k,
        "top_k_used": len(primary_hits),
        "prompt": prompt,
    }
