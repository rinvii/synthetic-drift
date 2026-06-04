import json
from pathlib import Path

from synthetic_drift.val_cache import cache_path, load_val_embedding_cache


def test_load_val_embedding_cache(tmp_path, monkeypatch):
    settings = type(
        "S",
        (),
        {"data_dir": tmp_path},
    )()
    path = cache_path(settings)
    path.parent.mkdir(parents=True)
    rows = [
        {
            "qid": "q1",
            "question": "What?",
            "gold": "answer",
            "query_embedding": [0.1, 0.2],
            "gold_embedding": [0.3, 0.4],
        }
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = load_val_embedding_cache(path)
    assert loaded["q1"]["query_embedding"] == [0.1, 0.2]
    assert load_val_embedding_cache(Path("/nonexistent")) == {}
