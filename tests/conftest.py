"""Shared test fixtures."""

from __future__ import annotations

import pytest

from synthetic_drift.config import Settings
from synthetic_drift.index_store import VectorIndex
from synthetic_drift.records import Record


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        ollama_url="http://test-ollama",
        ollama_model="test-model",
        ollama_embed_model="test-embed",
        chunk_size=100,
        chunk_overlap=10,
        max_passage_chars=1000,
        embed_workers=1,
        eval_workers=1,
        ollama_max_retries=1,
        ollama_retry_backoff_seconds=0.1,
        loop_max_consecutive_failures=3,
        loop_failure_backoff_seconds=0.1,
        top_k=3,
        retrieve_k=6,
        neighbor_window=1,
        chunk_headers=True,
        generate_prompt="generate_v2.txt",
        train_spot_check_n=5,
        bootstrap_samples=100,
        val_every_n_admits=10,
        val_limit=10,
        train_limit=50,
        data_dir=tmp_path / "data",
        index_dir=tmp_path / "index",
        results_dir=tmp_path / "results",
    )


@pytest.fixture
def seed_index() -> VectorIndex:
    idx = VectorIndex.empty(4)
    import numpy as np

    idx.add(
        np.array([[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0]], dtype=np.float32),
        ["seed_1", "seed_2"],
    )
    return idx


@pytest.fixture
def sample_records() -> dict[str, Record]:
    return {
        "seed_1": Record(
            record_id="seed_1",
            kind="seed",
            text="Georgia has 159 counties.",
            index_text="Georgia has 159 counties.",
            metadata={"document_url": "http://wiki/georgia"},
        ),
        "seed_2": Record(
            record_id="seed_2",
            kind="seed",
            text="Other page.",
            index_text="Other page.",
            metadata={"document_url": "http://wiki/other"},
        ),
    }
