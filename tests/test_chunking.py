from synthetic_drift.chunking import chunk_text


def test_chunk_text_overlap() -> None:
    text = "a" * 1000
    chunks = chunk_text(text, chunk_size=400, chunk_overlap=50)
    assert len(chunks) >= 2
    assert all(len(c) <= 400 for c in chunks)


def test_short_text_single_chunk() -> None:
    assert chunk_text("hello world", chunk_size=800, chunk_overlap=100) == ["hello world"]
