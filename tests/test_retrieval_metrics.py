"""Tests for retrieval hit kinds and top-k counts."""

from __future__ import annotations

import numpy as np

from synthetic_drift.index_store import VectorIndex, merge_search
from synthetic_drift.retrieval import answer_question, build_context, retrieve_hits


def test_merge_search_merges_and_sorts_by_distance():
    seed = VectorIndex.empty(2)
    seed.add(np.array([[10.0, 10.0], [11.0, 11.0]], dtype=np.float32), ["seed_far", "seed_mid"])

    synth = VectorIndex.empty(2)
    synth.add(np.array([[0.0, 0.0], [9.0, 9.0]], dtype=np.float32), ["synth_best", "synth_far"])

    query = np.array([0.0, 0.0], dtype=np.float32)
    hits = merge_search(seed, synth, query, retrieve_k=6, top_k=3)

    assert len(hits) == 3
    assert hits[0][0] == "synth_best"
    assert hits[0][2] == "synthetic"
    assert any(h[2] == "seed" for h in hits)
    assert any(h[2] == "synthetic" for h in hits)
    dists = [h[1] for h in hits]
    assert dists == sorted(dists)


def test_merge_search_empty_synth():
    seed = VectorIndex.empty(2)
    seed.add(np.array([[0.0, 0.0]], dtype=np.float32), ["seed_1"])
    hits = merge_search(seed, None, np.array([0.0, 0.0], dtype=np.float32), retrieve_k=10, top_k=5)
    assert len(hits) == 1
    assert hits[0][2] == "seed"


def test_build_context_includes_record_ids():
    from synthetic_drift.records import Record

    records = {
        "seed_1": Record(
            record_id="seed_1",
            kind="seed",
            text="Body text",
            index_text="Body text",
            metadata={},
        )
    }
    ctx = build_context([("seed_1", 1.0, "seed")], records)
    assert "[seed:seed_1]" in ctx
    assert "Body text" in ctx


def test_answer_question_hit_counts(monkeypatch, settings, sample_records, seed_index):
    import numpy as np
    from synthetic_drift.records import Record

    records = dict(sample_records)
    records["synth_1"] = Record(
        record_id="synth_1",
        kind="synthetic",
        text="Synthetic chunk",
        index_text="Synthetic chunk",
        metadata={},
    )
    synth = VectorIndex.empty(4)
    synth.add(np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32), ["synth_1"])

    def fake_retrieve(*_a, **kwargs):
        if kwargs.get("seed_only"):
            primary = [("seed_1", 1.0, "seed"), ("seed_2", 2.0, "seed")]
        else:
            primary = [
                ("seed_1", 1.0, "seed"),
                ("synth_1", 0.5, "synthetic"),
                ("seed_2", 2.0, "seed"),
            ]
        return primary, primary

    monkeypatch.setattr("synthetic_drift.retrieval.retrieve_hits", fake_retrieve)
    monkeypatch.setattr("synthetic_drift.retrieval.generate_text", lambda *_a, **_k: "answer")
    monkeypatch.setattr("synthetic_drift.retrieval.load_prompt", lambda _n: "template")

    seed_only = answer_question(
        settings,
        question="q",
        records=records,
        seed_index=seed_index,
        seed_only=True,
        query_embedding=[0.0, 0.0, 0.0, 0.0],
    )
    assert seed_only["seed_in_top_k"] == 2
    assert seed_only["synthetic_in_top_k"] == 0

    mixed = answer_question(
        settings,
        question="q",
        records=records,
        seed_index=seed_index,
        synth_index=synth,
        seed_only=False,
        query_embedding=[0.0, 0.0, 0.0, 0.0],
    )
    assert mixed["seed_in_top_k"] == 2
    assert mixed["synthetic_in_top_k"] == 1


def test_retrieve_hits_seed_only_uses_index(monkeypatch, settings, seed_index):
    monkeypatch.setattr(
        "synthetic_drift.retrieval.embed_text",
        lambda *_a, **_k: [0.0, 0.0, 0.0, 0.0],
    )
    primary, _ctx_hits = retrieve_hits(
        settings,
        question="ignored",
        seed_index=seed_index,
        synth_index=None,
        records={},
        seed_only=True,
    )
    assert len(primary) == 2
    assert all(kind == "seed" for _, _, kind in primary)
