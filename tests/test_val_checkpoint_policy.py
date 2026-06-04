from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from synthetic_drift.drift_run import save_manifest
from synthetic_drift.val_checkpoint import ValCheckpointHalted, run_val_checkpoint_with_policy


def test_val_checkpoint_halts_after_max_attempts(tmp_path: Path) -> None:
    from synthetic_drift.config import Settings
    from synthetic_drift.drift_run import DriftRun

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "seed.faiss").write_bytes(b"")
    (run_dir / "seed_id_map.json").write_text("[]", encoding="utf-8")
    (run_dir / "synth.faiss").write_bytes(b"")
    (run_dir / "synth_id_map.json").write_text("[]", encoding="utf-8")

    manifest = {
        "protocol": {"val_max_attempts_per_checkpoint": 2, "snapshot_after_val": False},
        "val_checkpoints": [],
        "val_attempt_counts": {},
    }
    manifest_path = run_dir / "manifest.json"
    save_manifest(manifest_path, manifest)

    settings = Settings(
        ollama_url="http://localhost:11434",
        ollama_model="m",
        ollama_embed_model="e",
        chunk_size=100,
        chunk_overlap=10,
        max_passage_chars=1000,
        embed_workers=1,
        eval_workers=1,
        top_k=5,
        retrieve_k=10,
        neighbor_window=0,
        chunk_headers=False,
        generate_prompt="generate_v2.txt",
        train_spot_check_n=0,
        bootstrap_samples=100,
        val_every_n_admits=10,
        val_limit=10,
        train_limit=100,
        data_dir=tmp_path / "data",
        index_dir=tmp_path / "index",
        results_dir=tmp_path / "results",
        ollama_max_retries=0,
        ollama_retry_backoff_seconds=0.01,
        loop_max_consecutive_failures=3,
        loop_failure_backoff_seconds=0.01,
    )
    run = DriftRun(
        run_name="t",
        run_dir=run_dir,
        seed_faiss_src=tmp_path / "seed.faiss",
        seed_id_map_src=tmp_path / "seed_id_map.json",
        seed_faiss=run_dir / "seed.faiss",
        seed_id_map=run_dir / "seed_id_map.json",
        synth_faiss=run_dir / "synth.faiss",
        synth_id_map=run_dir / "synth_id_map.json",
        synthetic_records=run_dir / "synthetic.jsonl",
        seed_records=tmp_path / "seed.jsonl",
        drift_csv=run_dir / "drift.csv",
        drift_state=run_dir / "drift_state.json",
        drift_progress=run_dir / "drift_progress.jsonl",
        manifest_path=manifest_path,
        train_pool=tmp_path / "train_pool.jsonl",
        train_limit=100,
        val_limit=10,
        val_every_n_admits=10,
        snapshot_every_n_admits=10,
        shuffle_seed=42,
        skip_initial_val=True,
        steps_per_invoke=1,
    )

    from synthetic_drift.ollama import OllamaError

    with patch(
        "synthetic_drift.val_checkpoint.eval_val",
        side_effect=OllamaError("embed failed"),
    ):
        with pytest.raises(ValCheckpointHalted) as excinfo:
            run_val_checkpoint_with_policy(
                settings,
                run,
                manifest,
                name="checkpoint_0010",
                synthetic_count=10,
            )
    assert excinfo.value.attempts == 2
    assert manifest["run_status"] == "halted"
