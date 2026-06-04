"""Persistent cursor + progress log for incremental drift steps."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import Settings


STATE_VERSION = 1


def state_path(settings: Settings) -> Path:
    return settings.results_dir / "drift_state.json"


def progress_path(settings: Settings) -> Path:
    return settings.results_dir / "drift_progress.jsonl"


def load_state(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state["last_updated"] = datetime.now(UTC).isoformat()
    path.write_text(json.dumps(state, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def append_progress(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {**event, "timestamp": datetime.now(UTC).isoformat()}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=True) + "\n")


def init_state(
    *,
    shuffle_seed: int,
    train_limit: int | None,
    train_qids: list[str],
) -> dict[str, Any]:
    return {
        "version": STATE_VERSION,
        "shuffle_seed": shuffle_seed,
        "train_limit": train_limit,
        "train_qids": train_qids,
        "train_cursor": 0,
        "steps_total": len(train_qids),
        "finished": False,
    }
