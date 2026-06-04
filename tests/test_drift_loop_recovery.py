"""Tests for pending-step recovery in drift loop."""

from __future__ import annotations

from synthetic_drift.drift_loop import _recover_pending_step


def test_recover_pending_when_already_admitted():
    manifest = {"pending_train_step": {"qid": "qA", "train_step": 5}}
    runtime = {"admitted_qids": {"qA"}}
    train_qids = ["qA", "qB"]

    new_cursor = _recover_pending_step(
        manifest, runtime, cursor=0, train_qids=train_qids
    )

    assert new_cursor == 1
    assert "pending_train_step" not in manifest


def test_recover_pending_retry_when_not_admitted():
    manifest = {"pending_train_step": {"qid": "qA", "train_step": 1}}
    runtime = {"admitted_qids": set()}
    train_qids = ["qA"]

    assert _recover_pending_step(manifest, runtime, cursor=0, train_qids=train_qids) is None
    assert manifest["pending_train_step"]["qid"] == "qA"


def test_recover_pending_clears_stale_qid():
    manifest = {"pending_train_step": {"qid": "stale", "train_step": 1}}
    runtime = {"admitted_qids": set()}
    train_qids = ["qA"]

    assert _recover_pending_step(manifest, runtime, cursor=0, train_qids=train_qids) is None
    assert "pending_train_step" not in manifest
