from synthetic_drift.ingest import build_seed_records, truncate_passage


def test_truncate_passage() -> None:
    text = "word " * 5000
    cut, truncated, original_len = truncate_passage(text, max_chars=100)
    assert truncated is True
    assert original_len == len(text.strip())
    assert len(cut) <= 100


def test_build_seed_records_respects_cap() -> None:
    passages = [{"document_text": "x" * 50_000, "document_url": "u", "passage_id": "p1"}]
    records, stats = build_seed_records(
        passages,
        chunk_size=1500,
        chunk_overlap=150,
        max_passage_chars=12_000,
    )
    assert stats["truncated_passages"] == 1
    assert stats["seed_chunks"] < 50
