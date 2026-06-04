"""JSONL record store for seed and synthetic corpora."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Record:
    record_id: str
    kind: str
    text: str
    index_text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_records(path: Path) -> dict[str, Record]:
    out: dict[str, Record] = {}
    for row in load_jsonl(path):
        record = Record(
            record_id=row["record_id"],
            kind=row["kind"],
            text=row["text"],
            index_text=row["index_text"],
            metadata=row.get("metadata") or {},
        )
        out[record.record_id] = record
    return out


def load_pool(path: Path) -> list[dict[str, Any]]:
    return load_jsonl(path)
