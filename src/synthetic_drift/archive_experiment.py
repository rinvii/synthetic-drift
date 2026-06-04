"""Archive an experiment directory (pilot) without deleting originals."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from .config import project_root


def archive_experiment(
    src: Path,
    *,
    archive_root: Path | None = None,
    label: str | None = None,
) -> Path:
    src = src.resolve()
    if not src.is_dir():
        raise FileNotFoundError(src)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    name = label or f"{src.name}-archived-{ts}"
    root = archive_root or (project_root() / "experiments" / "archive")
    dest = root / name
    if dest.exists():
        raise FileExistsError(dest)
    root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dest)
    meta = {
        "archived_at": datetime.now(UTC).isoformat(),
        "source": str(src),
        "archive": str(dest),
    }
    (dest / "ARCHIVE_META.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy experiment dir to experiments/archive/")
    parser.add_argument("experiment_dir", type=Path, help="e.g. experiments/default")
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--archive-root", type=Path, default=None)
    args = parser.parse_args()
    dest = archive_experiment(
        args.experiment_dir,
        archive_root=args.archive_root,
        label=args.label,
    )
    print(json.dumps({"archived_to": str(dest)}, indent=2))


if __name__ == "__main__":
    main()
