from __future__ import annotations

from pathlib import Path

from synthetic_drift.drift_run import DriftRun
from synthetic_drift.snapshots import (
    eval_snapshot_dir,
    is_faiss_snapshot_step,
    maybe_write_faiss_snapshot,
    protocol_snapshot_every,
    protocol_val_every,
    write_snapshot,
)


def _manifest(*, val: int = 10, snap: int | None = 100) -> dict:
    protocol: dict = {"val_every_n_admits": val, "snapshot_after_val": True}
    if snap is not None:
        protocol["snapshot_every_n_admits"] = snap
    return {"protocol": protocol}


def test_protocol_snapshot_every_defaults_to_val() -> None:
    m = {"protocol": {"val_every_n_admits": 10}}
    assert protocol_val_every(m) == 10
    assert protocol_snapshot_every(m) == 10


def test_is_faiss_snapshot_step(tmp_path: Path) -> None:
    m = _manifest(val=10, snap=100)
    assert is_faiss_snapshot_step(0, m)
    assert not is_faiss_snapshot_step(10, m)
    assert is_faiss_snapshot_step(100, m)


def test_maybe_write_only_on_snapshot_steps(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for name in ("seed.faiss", "seed_id_map.json", "synth.faiss", "synth_id_map.json"):
        (run_dir / name).write_bytes(b"x")

    run = DriftRun(
        run_name="t",
        run_dir=run_dir,
        seed_faiss_src=run_dir / "seed.faiss",
        seed_id_map_src=run_dir / "seed_id_map.json",
        seed_faiss=run_dir / "seed.faiss",
        seed_id_map=run_dir / "seed_id_map.json",
        synth_faiss=run_dir / "synth.faiss",
        synth_id_map=run_dir / "synth_id_map.json",
        synthetic_records=run_dir / "synthetic.jsonl",
        seed_records=run_dir / "seed.jsonl",
        drift_csv=run_dir / "drift.csv",
        drift_state=run_dir / "drift_state.json",
        drift_progress=run_dir / "drift_progress.jsonl",
        manifest_path=run_dir / "manifest.json",
        train_pool=run_dir / "train_pool.jsonl",
        train_limit=100,
        val_limit=10,
        val_every_n_admits=10,
        snapshot_every_n_admits=100,
        shuffle_seed=42,
        skip_initial_val=True,
        steps_per_invoke=1,
    )
    m = _manifest(val=10, snap=100)

    assert maybe_write_faiss_snapshot(run, m, 10) is None
    assert not (run_dir / "snapshots" / "checkpoint_0010").exists()

    dest = maybe_write_faiss_snapshot(run, m, 100)
    assert dest is not None
    assert (dest / "seed.faiss").exists()

    write_snapshot(run, 200)
    assert eval_snapshot_dir(run, m, 10) is None
    assert eval_snapshot_dir(run, m, 100) is not None
