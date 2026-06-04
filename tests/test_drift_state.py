import json

from synthetic_drift.drift_state import init_state, save_state, load_state


def test_drift_state_roundtrip(tmp_path):
    path = tmp_path / "drift_state.json"
    state = init_state(shuffle_seed=42, train_limit=500, train_qids=["a", "b", "c"])
    save_state(path, state)
    loaded = load_state(path)
    assert loaded is not None
    assert loaded["train_cursor"] == 0
    assert loaded["steps_total"] == 3
    assert loaded["shuffle_seed"] == 42
    assert "last_updated" in loaded
