"""Phase 2: one train step per invocation; run manifest owns protocol and paths."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_settings
from .drift_run import (
    DriftRun,
    clear_pending_train_step,
    ensure_run_ready,
    load_run_file,
    save_manifest,
    set_pending_train_step,
    val_checkpoint_recorded,
)
from .drift_state import append_progress
from .snapshots import (
    checkpoint_name,
    maybe_write_faiss_snapshot,
    protocol_snapshot_every,
    protocol_val_every,
)
from .val_checkpoint import (
    ValCheckpointHalted,
    pending_val_checkpoint,
    run_val_checkpoint_with_policy,
    try_resume_halted_val,
)
from .metrics import token_f1
from .ollama import OllamaError, embed_text
from .records import Record, append_jsonl, load_pool, load_records
from .retrieval import answer_question


def synthetic_index_text(question: str, answer: str) -> str:
    return f"Question: {question.strip()}\nAnswer: {answer.strip()}"


def _ollama_retry_kwargs(settings) -> dict[str, Any]:
    return {
        "max_retries": settings.ollama_max_retries,
        "retry_backoff_seconds": settings.ollama_retry_backoff_seconds,
    }


def _load_runtime(run: DriftRun) -> dict[str, Any]:
    admitted_qids: set[str] = set()
    seen_hashes: set[str] = set()
    if run.synthetic_records.exists() and run.synthetic_records.stat().st_size > 0:
        for row in load_pool(run.synthetic_records):
            admitted_qids.add(row["metadata"]["qid"])
            seen_hashes.add(hashlib.sha256(str(row["index_text"]).encode("utf-8")).hexdigest())

    records = dict(load_records(run.seed_records))
    if run.synthetic_records.exists() and run.synthetic_records.stat().st_size > 0:
        records.update(load_records(run.synthetic_records))

    synth_index = run.load_synth_index()
    settings = load_settings()
    train_by_qid = {row["qid"]: row for row in load_pool(run.train_pool)}

    return {
        "admitted_qids": admitted_qids,
        "seen_hashes": seen_hashes,
        "records": records,
        "seed_index": run.load_seed_index(),
        "synth_index": synth_index,
        "train_by_qid": train_by_qid,
        "synthetic_count": len(admitted_qids),
        "synth_seq": synth_index.size,
    }


def _persist_step_manifest(
    run: DriftRun,
    manifest: dict[str, Any],
    *,
    cursor: int,
    synthetic_count: int,
    finished: bool,
) -> None:
    manifest["train_cursor"] = cursor
    manifest["synthetic_count"] = synthetic_count
    manifest["finished"] = finished
    manifest["run_status"] = "finished" if finished else "running"
    save_manifest(run.manifest_path, manifest)


def _finalize_train_step(
    run: DriftRun,
    manifest: dict[str, Any],
    runtime: dict[str, Any],
    *,
    cursor: int,
    synthetic_count: int,
    steps_total: int,
) -> None:
    clear_pending_train_step(manifest)
    finished = cursor >= steps_total
    _persist_step_manifest(
        run,
        manifest,
        cursor=cursor,
        synthetic_count=synthetic_count,
        finished=finished,
    )


def _recover_pending_step(
    manifest: dict[str, Any],
    runtime: dict[str, Any],
    *,
    cursor: int,
    train_qids: list[str],
) -> int | None:
    """If a prior crash left pending_train_step, reconcile cursor vs admits."""
    pending = manifest.get("pending_train_step")
    if not pending:
        return None
    qid = str(pending.get("qid", ""))
    if cursor >= len(train_qids) or train_qids[cursor] != qid:
        clear_pending_train_step(manifest)
        return None
    if qid in runtime["admitted_qids"]:
        clear_pending_train_step(manifest)
        return cursor + 1
    return None


def _auto_finish(
    settings,
    run: DriftRun,
    manifest: dict[str, Any],
    *,
    synthetic_count: int,
) -> dict[str, Any] | None:
    val_every = protocol_val_every(manifest)
    if synthetic_count % val_every == 0:
        return None
    name = f"{checkpoint_name(synthetic_count)}_final"
    return run_val_checkpoint_with_policy(
        settings,
        run,
        manifest,
        name=name,
        synthetic_count=synthetic_count,
    )


def _complete_outstanding_val(
    settings,
    run: DriftRun,
    manifest: dict[str, Any],
) -> dict[str, Any] | None:
    """Finish halted or in-progress val before any new train step."""
    resumed = try_resume_halted_val(settings, run, manifest)
    if resumed is not None:
        return resumed

    pending = pending_val_checkpoint(manifest)
    if pending:
        return run_val_checkpoint_with_policy(
            settings,
            run,
            manifest,
            name=str(pending["run_name"]),
            synthetic_count=int(pending["synthetic_count"]),
        )

    vip = manifest.get("val_in_progress")
    if isinstance(vip, dict):
        run_name = str(vip.get("run_name", ""))
        if run_name and not val_checkpoint_recorded(manifest, run_name):
            synth_n = int(vip.get("synthetic_count", 0))
            if synth_n <= 0 and run_name.startswith("checkpoint_"):
                try:
                    synth_n = int(run_name.removeprefix("checkpoint_"))
                except ValueError:
                    synth_n = 0
            return run_val_checkpoint_with_policy(
                settings,
                run,
                manifest,
                name=run_name,
                synthetic_count=synth_n,
            )
    return None


def run_drift_step(
    run_file: Path,
    *,
    reset: bool = False,
) -> dict[str, Any]:
    settings = load_settings()
    run = load_run_file(run_file, settings)
    manifest = ensure_run_ready(settings, run, reset=reset)

    if manifest.get("run_status") == "halted" and not pending_val_checkpoint(manifest):
        return {
            "status": "halted",
            "run_name": run.run_name,
            "halt_checkpoint": manifest.get("halt_checkpoint"),
            "halt_reason": manifest.get("halt_reason"),
            "manifest_path": str(run.manifest_path),
        }

    try:
        _complete_outstanding_val(settings, run, manifest)
    except ValCheckpointHalted as exc:
        return {
            "status": "halted",
            "run_name": run.run_name,
            "halt_checkpoint": exc.checkpoint,
            "halt_reason": exc.last_error,
            "manifest_path": str(run.manifest_path),
        }

    if manifest.get("run_status") == "halted":
        return {
            "status": "halted",
            "run_name": run.run_name,
            "halt_checkpoint": manifest.get("halt_checkpoint"),
            "halt_reason": manifest.get("halt_reason"),
            "manifest_path": str(run.manifest_path),
        }

    if manifest.get("finished"):
        report = {
            "status": "already_finished",
            "run_name": run.run_name,
            "manifest_path": str(run.manifest_path),
        }
        print(f"drift: run {run.run_name} already finished")
        return report

    runtime = _load_runtime(run)
    synthetic_count: int = runtime["synthetic_count"]
    synth_seq: int = runtime["synth_seq"]

    train_qids: list[str] = manifest["train_qids"]
    cursor: int = int(manifest["train_cursor"])
    steps_total: int = int(manifest["steps_total"])
    val_every = protocol_val_every(manifest)
    snapshot_every = protocol_snapshot_every(manifest)
    steps = int(manifest["protocol"].get("steps_per_invoke", run.steps_per_invoke))

    recovered_cursor = _recover_pending_step(
        manifest, runtime, cursor=cursor, train_qids=train_qids
    )
    if recovered_cursor is not None:
        cursor = recovered_cursor
        synthetic_count = runtime["synthetic_count"]
        _persist_step_manifest(
            run,
            manifest,
            cursor=cursor,
            synthetic_count=synthetic_count,
            finished=cursor >= steps_total,
        )
        print(
            f"drift: recovered pending step for {train_qids[cursor - 1]} "
            f"(already admitted), cursor={cursor}",
            flush=True,
        )

    if cursor >= steps_total:
        manifest["finished"] = True
        manifest["run_status"] = "finished"
        save_manifest(run.manifest_path, manifest)
        _auto_finish(settings, run, manifest, synthetic_count=synthetic_count)
        return {
            "status": "finished",
            "run_name": run.run_name,
            "train_cursor": cursor,
            "manifest_path": str(run.manifest_path),
        }

    # Baseline @0 is phase1 only (run.py phase1). Phase 2 never sets drift.csv baseline.

    processed = 0
    retry = _ollama_retry_kwargs(settings)

    for _ in range(steps):
        if cursor >= steps_total:
            break

        qid = train_qids[cursor]
        step_index = cursor + 1
        row = runtime["train_by_qid"][qid]
        question = row["question"]
        gold = row["gold"]

        event: dict[str, Any] = {
            "train_step": step_index,
            "train_cursor": cursor,
            "qid": qid,
            "admitted": False,
            "record_id": None,
            "synthetic_count": synthetic_count,
            "train_f1": None,
            "skip_reason": None,
        }

        if qid in runtime["admitted_qids"]:
            event["skip_reason"] = "duplicate_qid"
            print(f"[{step_index}/{steps_total}] skip admit (duplicate qid) {qid}")
            append_progress(run.drift_progress, event)
            cursor += 1
            _finalize_train_step(
                run,
                manifest,
                runtime,
                cursor=cursor,
                synthetic_count=synthetic_count,
                steps_total=steps_total,
            )
            processed += 1
            continue

        set_pending_train_step(manifest, qid=qid, train_step=step_index)
        save_manifest(run.manifest_path, manifest)

        result = answer_question(
            settings,
            question=question,
            records=runtime["records"],
            seed_index=runtime["seed_index"],
            synth_index=runtime["synth_index"],
            seed_only=False,
        )
        answer = result["answer"]
        train_f1 = token_f1(answer, gold)
        event["train_f1"] = train_f1

        index_text = synthetic_index_text(question, answer)
        digest = hashlib.sha256(index_text.encode("utf-8")).hexdigest()
        if digest in runtime["seen_hashes"]:
            runtime["admitted_qids"].add(qid)
            event["skip_reason"] = "hash_dup"
            print(f"[{step_index}/{steps_total}] skip admit (hash dup) {qid}")
            append_progress(run.drift_progress, event)
            cursor += 1
            _finalize_train_step(
                run,
                manifest,
                runtime,
                cursor=cursor,
                synthetic_count=synthetic_count,
                steps_total=steps_total,
            )
            processed += 1
            continue

        synth_seq += 1
        record_id = f"synth_{synth_seq:06d}"
        record = Record(
            record_id=record_id,
            kind="synthetic",
            text=index_text,
            index_text=index_text,
            metadata={
                "qid": qid,
                "train_f1": train_f1,
                "model": settings.ollama_model,
                "prompt": settings.generate_prompt,
                "retrieved_ids": [h["record_id"] for h in result["hits"]],
            },
        )
        vector = np.array(
            [
                embed_text(
                    settings.ollama_url,
                    settings.ollama_embed_model,
                    index_text,
                    **retry,
                )
            ],
            dtype=np.float32,
        )
        runtime["synth_index"].add(vector, [record_id])
        runtime["synth_index"].save(run.synth_faiss, run.synth_id_map)
        append_jsonl(run.synthetic_records, record.to_dict())
        runtime["records"][record_id] = record
        runtime["admitted_qids"].add(qid)
        runtime["seen_hashes"].add(digest)
        synthetic_count += 1

        event["admitted"] = True
        event["record_id"] = record_id
        event["synthetic_count"] = synthetic_count
        print(
            f"[{step_index}/{steps_total}] admitted {record_id} "
            f"synthetic_count={synthetic_count} train_f1={train_f1:.3f}"
        )
        append_progress(run.drift_progress, event)

        cursor += 1
        _finalize_train_step(
            run,
            manifest,
            runtime,
            cursor=cursor,
            synthetic_count=synthetic_count,
            steps_total=steps_total,
        )
        processed += 1

        if synthetic_count % snapshot_every == 0:
            maybe_write_faiss_snapshot(run, manifest, synthetic_count)

        if synthetic_count % val_every == 0:
            try:
                run_val_checkpoint_with_policy(
                    settings,
                    run,
                    manifest,
                    name=checkpoint_name(synthetic_count),
                    synthetic_count=synthetic_count,
                )
            except ValCheckpointHalted as exc:
                return {
                    "status": "halted",
                    "run_name": run.run_name,
                    "train_cursor": cursor,
                    "steps_total": steps_total,
                    "synthetic_count": synthetic_count,
                    "halt_checkpoint": exc.checkpoint,
                    "halt_reason": exc.last_error,
                    "manifest_path": str(run.manifest_path),
                }

    finished = cursor >= steps_total
    if finished:
        manifest["finished"] = True
        save_manifest(run.manifest_path, manifest)
        _auto_finish(settings, run, manifest, synthetic_count=synthetic_count)

    report = {
        "status": "finished" if finished else "ok",
        "run_name": run.run_name,
        "steps_run": processed,
        "train_cursor": cursor,
        "steps_total": steps_total,
        "synthetic_count": synthetic_count,
        "finished": finished,
        "manifest_path": str(run.manifest_path),
        "drift_csv": str(run.drift_csv),
        "val_every_n_admits": val_every,
        "snapshot_every_n_admits": snapshot_every,
    }
    print(
        f"drift: run={run.run_name} cursor={cursor}/{steps_total} "
        f"synthetic_count={synthetic_count} finished={finished}",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="One drift step per invocation (see run file).")
    parser.add_argument(
        "--run",
        type=Path,
        default=None,
        help="Run manifest TOML (e.g. experiments/default/experiment.toml)",
    )
    parser.add_argument(
        "--experiment",
        type=Path,
        default=None,
        help="Experiment dir or experiment.toml (alias for --run)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Re-copy canonical seed.faiss and restart this run directory",
    )
    args = parser.parse_args()
    run_path = args.run or args.experiment
    if run_path is None:
        raise SystemExit("Provide --run or --experiment (e.g. experiments/default)")

    try:
        report = run_drift_step(run_path, reset=args.reset)
    except OllamaError as exc:
        raise SystemExit(f"Ollama error: {exc}") from exc

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
