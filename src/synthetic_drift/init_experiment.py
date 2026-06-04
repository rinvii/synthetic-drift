"""CLI: create experiments/<name>/ with experiment.toml and run scripts."""

from __future__ import annotations

import argparse
import json

from .experiment import experiment_dir, init_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize a self-contained experiment directory.")
    parser.add_argument("--name", required=True, help="Experiment name (folder under experiments/)")
    parser.add_argument(
        "--template",
        type=str,
        default=None,
        help="Optional experiment.toml to copy (e.g. experiments/_template/experiment.toml)",
    )
    parser.add_argument("--force", action="store_true", help="Remove existing directory first")
    args = parser.parse_args()

    exp_dir = experiment_dir(args.name)
    if args.force and exp_dir.exists():
        import shutil

        shutil.rmtree(exp_dir)

    path = init_experiment(args.name, template=args.template)
    print(json.dumps({"experiment_dir": str(path), "toml": str(path / "experiment.toml")}, indent=2))


if __name__ == "__main__":
    main()
