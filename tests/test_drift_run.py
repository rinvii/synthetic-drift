from pathlib import Path

from synthetic_drift.config import load_settings
from synthetic_drift.drift_run import load_run_file


def test_load_run_file(tmp_path):
    run_toml = tmp_path / "test.run.toml"
    run_toml.write_text(
        """
run_name = "t1"
run_dir = "results/runs/t1"

[seed]
faiss = "data/index/seed.faiss"
id_map = "data/index/seed_id_map.json"

[protocol]
train_pool = "data/nq/train_pool.jsonl"
val_every_n_admits = 25
train_limit = 100
val_limit = 50
""",
        encoding="utf-8",
    )
    settings = load_settings()
    run = load_run_file(run_toml, settings)
    assert run.run_name == "t1"
    assert run.val_every_n_admits == 25
    assert run.train_limit == 100
    assert run.val_limit == 50
    assert run.train_pool.name == "train_pool.jsonl"
    assert run.synth_faiss.name == "synth.faiss"
