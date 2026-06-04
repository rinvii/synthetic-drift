import json
from pathlib import Path

from synthetic_drift.drift_run import (
    init_run,
    load_run_file,
    save_manifest,
    val_checkpoint_recorded,
)
from synthetic_drift.eval_val import (
    load_partial_val_results,
    partial_val_path,
    _append_partial_row,
    _write_val_detail,
)
from synthetic_drift.drift_loop import _recover_pending_step


def test_partial_val_roundtrip(tmp_path):
    detail = tmp_path / "val_checkpoint_0025.jsonl"
    partial = partial_val_path(detail)
    row = {"qid": "q1", "token_f1": 0.5, "pred": "a", "gold": "b"}
    import threading

    lock = threading.Lock()
    _append_partial_row(partial, row, lock=lock)
    loaded = load_partial_val_results(partial)
    assert loaded["q1"]["token_f1"] == 0.5
    _write_val_detail(detail, [row])
    assert detail.read_text(encoding="utf-8").strip()


def test_val_checkpoint_recorded():
    manifest = {"val_checkpoints": [{"run_name": "checkpoint_0025"}]}
    assert val_checkpoint_recorded(manifest, "checkpoint_0025")
    assert not val_checkpoint_recorded(manifest, "checkpoint_0050")


def test_recover_pending_admitted(tmp_path):
    manifest = {
        "pending_train_step": {"qid": "qA", "train_step": 1},
        "train_cursor": 0,
    }
    runtime = {"admitted_qids": {"qA"}}
    train_qids = ["qA", "qB"]
    new_cursor = _recover_pending_step(
        manifest, runtime, cursor=0, train_qids=train_qids
    )
    assert new_cursor == 1
    assert "pending_train_step" not in manifest


def test_save_manifest_atomic(tmp_path):
    path = tmp_path / "manifest.json"
    save_manifest(path, {"train_cursor": 1})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["train_cursor"] == 1
    assert not path.with_suffix(".json.tmp").exists()
