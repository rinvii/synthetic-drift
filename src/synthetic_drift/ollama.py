"""Minimal Ollama embed + generate client."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests


class OllamaError(RuntimeError):
    pass


def _coerce_embedding_vector(value: Any) -> list[float] | None:
    if isinstance(value, list):
        if not value:
            return None
        if all(isinstance(x, (int, float)) for x in value):
            return [float(x) for x in value]
        first = value[0]
        if isinstance(first, list) and all(isinstance(x, (int, float)) for x in first):
            return [float(x) for x in first]
        if isinstance(first, dict):
            embedded = first.get("embedding")
            if isinstance(embedded, list) and all(isinstance(x, (int, float)) for x in embedded):
                return [float(x) for x in embedded]
    if isinstance(value, dict):
        data_field = value.get("data")
        if data_field is not None:
            return _coerce_embedding_vector(data_field)
        embedded = value.get("embedding")
        if isinstance(embedded, list) and all(isinstance(x, (int, float)) for x in embedded):
            return [float(x) for x in embedded]
    return None


def _post_json(url: str, payload: dict, *, timeout: int = 120) -> dict:
    res = requests.post(url, json=payload, timeout=timeout)
    if not res.ok:
        raise OllamaError(f"Ollama request failed: {res.status_code} {res.text}")
    return res.json()


def _post_json_with_retry(
    url: str,
    payload: dict,
    *,
    timeout: int = 120,
    max_retries: int = 3,
    backoff_seconds: float = 2.0,
) -> dict:
    last_exc: OllamaError | None = None
    attempts = max(1, max_retries)
    for attempt in range(attempts):
        try:
            return _post_json(url, payload, timeout=timeout)
        except OllamaError as exc:
            last_exc = exc
            if attempt + 1 >= attempts:
                raise
            delay = backoff_seconds * (2**attempt)
            time.sleep(delay)
    if last_exc is not None:
        raise last_exc
    raise OllamaError("retry exhausted")


def embed_text(
    ollama_url: str,
    model: str,
    text: str,
    *,
    max_retries: int = 3,
    retry_backoff_seconds: float = 2.0,
) -> list[float]:
    payload = {"model": model, "prompt": text}
    primary_url = f"{ollama_url}/api/embeddings"
    fallback_url = f"{ollama_url}/api/embed"
    post = lambda url: _post_json_with_retry(  # noqa: E731
        url,
        payload,
        max_retries=max_retries,
        backoff_seconds=retry_backoff_seconds,
    )
    try:
        data = post(primary_url)
        for key in ("embedding", "embeddings"):
            vector = _coerce_embedding_vector(data.get(key))
            if vector:
                return vector
        vector = _coerce_embedding_vector(data)
        if vector:
            return vector
        raise OllamaError("Unexpected embedding response format")
    except OllamaError:
        raise
    except Exception as exc:
        should_try_fallback = "404" in str(exc) or "not found" in str(exc).lower()
        if not should_try_fallback:
            raise OllamaError(str(exc)) from exc

    data = post(fallback_url)
    for key in ("embedding", "embeddings"):
        vector = _coerce_embedding_vector(data.get(key))
        if vector:
            return vector
    vector = _coerce_embedding_vector(data)
    if vector:
        return vector
    raise OllamaError("Unexpected embedding response format")


def embed_texts(
    ollama_url: str,
    model: str,
    texts: list[str],
    *,
    max_workers: int = 1,
) -> list[list[float]]:
    """Embed many texts; uses a thread pool when max_workers > 1."""
    if not texts:
        return []
    if max_workers <= 1:
        return [embed_text(ollama_url, model, text) for text in texts]

    def _one(text: str) -> list[float]:
        return embed_text(ollama_url, model, text)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_one, texts))


def generate_text(
    ollama_url: str,
    model: str,
    prompt: str,
    *,
    max_retries: int = 3,
    retry_backoff_seconds: float = 2.0,
) -> str:
    payload = {"model": model, "prompt": prompt, "stream": False}
    data = _post_json_with_retry(
        f"{ollama_url}/api/generate",
        payload,
        timeout=180,
        max_retries=max_retries,
        backoff_seconds=retry_backoff_seconds,
    )
    if isinstance(data.get("response"), str):
        return data["response"].strip()
    message = data.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return message["content"].strip()
    raise OllamaError("Unexpected generate response format")
