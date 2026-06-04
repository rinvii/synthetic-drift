"""Load config.toml for the synthetic-drift experiment."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from .records import load_jsonl

T = TypeVar("T")


@dataclass(frozen=True)
class Settings:
    ollama_url: str
    ollama_model: str
    ollama_embed_model: str
    chunk_size: int
    chunk_overlap: int
    max_passage_chars: int
    embed_workers: int
    eval_workers: int
    ollama_max_retries: int
    ollama_retry_backoff_seconds: float
    loop_max_consecutive_failures: int
    loop_failure_backoff_seconds: float
    top_k: int
    retrieve_k: int
    neighbor_window: int
    chunk_headers: bool
    generate_prompt: str
    train_spot_check_n: int
    bootstrap_samples: int
    val_every_n_admits: int
    val_limit: int | None
    train_limit: int | None
    data_dir: Path
    index_dir: Path
    results_dir: Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _get(raw: dict, *keys: str, default: T | None = None) -> T | None:
    for key in keys:
        if key in raw and raw[key] is not None:
            return raw[key]  # type: ignore[return-value]
    return default


def _get_int(raw: dict, *keys: str, default: int) -> int:
    value = _get(raw, *keys, default=default)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        return int(value)
    return default


def _get_float(raw: dict, *keys: str, default: float) -> float:
    value = _get(raw, *keys, default=default)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        return float(value)
    return default


def _get_optional_int(raw: dict, *keys: str) -> int | None:
    value = _get(raw, *keys, default=None)
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        return int(value)
    return None


def load_settings(config_path: Path | None = None) -> Settings:
    root = project_root()
    path = config_path or (root / "config.toml")
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Copy config.example.toml to config.toml and edit Ollama URL."
        )
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    s = raw.get("settings", raw)
    return Settings(
        ollama_url=str(
            _get(s, "ollama_url", "OLLAMA_URL", default="http://127.0.0.1:11434")
        ).rstrip("/"),
        ollama_model=str(_get(s, "ollama_model", "OLLAMA_MODEL", default="llama3.1:8b")),
        ollama_embed_model=str(
            _get(s, "ollama_embed_model", "OLLAMA_EMBED_MODEL", default="nomic-embed-text")
        ),
        chunk_size=_get_int(s, "chunk_size", "CHUNK_SIZE", default=1500),
        chunk_overlap=_get_int(s, "chunk_overlap", "CHUNK_OVERLAP", default=150),
        max_passage_chars=_get_int(s, "max_passage_chars", "MAX_PASSAGE_CHARS", default=12000),
        embed_workers=_get_int(s, "embed_workers", "EMBED_WORKERS", default=4),
        eval_workers=_get_int(s, "eval_workers", "EVAL_WORKERS", default=2),
        ollama_max_retries=_get_int(s, "ollama_max_retries", "OLLAMA_MAX_RETRIES", default=3),
        ollama_retry_backoff_seconds=_get_float(
            s, "ollama_retry_backoff_seconds", "OLLAMA_RETRY_BACKOFF_SECONDS", default=2.0
        ),
        loop_max_consecutive_failures=_get_int(
            s, "loop_max_consecutive_failures", "LOOP_MAX_CONSECUTIVE_FAILURES", default=3
        ),
        loop_failure_backoff_seconds=_get_float(
            s, "loop_failure_backoff_seconds", "LOOP_FAILURE_BACKOFF_SECONDS", default=5.0
        ),
        top_k=_get_int(s, "top_k", "TOP_K", default=4),
        retrieve_k=_get_int(s, "retrieve_k", "RETRIEVE_K", default=24),
        neighbor_window=_get_int(s, "neighbor_window", "NEIGHBOR_WINDOW", default=1),
        chunk_headers=bool(_get(s, "chunk_headers", "CHUNK_HEADERS", default=True)),
        generate_prompt=str(
            _get(s, "generate_prompt", "GENERATE_PROMPT", default="generate_v2.txt")
        ),
        train_spot_check_n=_get_int(s, "train_spot_check_n", "TRAIN_SPOT_CHECK_N", default=20),
        bootstrap_samples=_get_int(
            s, "bootstrap_samples", "BOOTSTRAP_SAMPLES", default=1000
        ),
        val_every_n_admits=_get_int(s, "val_every_n_admits", "VAL_EVERY_N_ADMITS", default=10),
        val_limit=_get_optional_int(s, "val_limit", "VAL_LIMIT"),
        train_limit=_get_optional_int(s, "train_limit", "TRAIN_LIMIT"),
        data_dir=root / str(_get(s, "data_dir", "DATA_DIR", default="data")),
        index_dir=root / str(_get(s, "index_dir", "INDEX_DIR", default="data/index")),
        results_dir=root / str(_get(s, "results_dir", "RESULTS_DIR", default="results")),
    )


def nq_dir(data_dir: Path) -> Path:
    if (data_dir / "train_pool.jsonl").exists():
        return data_dir
    return data_dir / "nq"


def assert_disjoint_pools(data_dir: Path) -> None:
    nq = nq_dir(data_dir)
    train = {r["qid"] for r in load_jsonl(nq / "train_pool.jsonl")}
    val = {r["qid"] for r in load_jsonl(nq / "val_pool.jsonl")}
    overlap = train & val
    if overlap:
        raise ValueError(f"train/val qid overlap: {len(overlap)}")
