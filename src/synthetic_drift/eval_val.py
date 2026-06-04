"""Phase 1 / 2b: run val pool and score vs gold."""

from __future__ import annotations

import argparse
import csv
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from .config import Settings, load_settings
from .drift_run import (
    DriftRun,
    clear_val_in_progress,
    find_val_checkpoint,
    save_manifest,
    set_val_in_progress,
    val_checkpoint_recorded,
)
from .index_store import VectorIndex
from .metrics import (
    cosine_similarity,
    exact_match,
    gold_in_pred,
    gold_span_in_context,
    gold_url_in_top_k,
    is_abstain,
    summarize_val_rows,
    token_f1,
)
from .ollama import OllamaError, embed_text
from .protocol_fingerprint import protocol_fingerprint
from .records import Record, load_jsonl, load_pool, load_records
from .retrieval import answer_question
from .retrieval_context import build_seed_chunk_index
from . import val_cache

DRIFT_CSV_FIELDS = [
    "timestamp",
    "run_name",
    "synthetic_count",
    "seed_only",
    "n_val",
    "eval_workers",
    "protocol_hash",
    "mean_token_f1",
    "f1_ci_low",
    "f1_ci_high",
    "mean_token_f1_when_gold_url",
    "f1_when_gold_url_ci_low",
    "f1_when_gold_url_ci_high",
    "abstain_rate",
    "mean_exact_match",
    "mean_cosine",
    "mean_gold_in_pred",
    "mean_gold_url_in_top_k",
    "mean_chunk_has_gold_span",
    "mean_seed_in_top_k",
    "mean_synthetic_in_top_k",
    "mean_seed_share_top_k",
    "n_gold_url_in_top_k",
    "val_elapsed_seconds",
    "val_seconds_per_question",
    "train_spot_check_n",
    "mean_train_spot_f1",
]


def load_indexes(
    settings: Settings,
    *,
    drift_run: DriftRun | None = None,
    snapshot_dir: Path | None = None,
) -> tuple[VectorIndex, VectorIndex | None]:
    if snapshot_dir is not None:
        snap = Path(snapshot_dir)
        seed_index = VectorIndex.load(snap / "seed.faiss", snap / "seed_id_map.json")
        synth_faiss = snap / "synth.faiss"
        synth_map = snap / "synth_id_map.json"
        if synth_faiss.exists() and synth_map.exists():
            loaded = VectorIndex.load(synth_faiss, synth_map)
            if loaded.size > 0:
                return seed_index, loaded
        return seed_index, None

    if drift_run is not None:
        seed_index = drift_run.load_seed_index()
        if drift_run.synth_faiss.exists() and drift_run.synth_id_map.exists():
            loaded = VectorIndex.load(drift_run.synth_faiss, drift_run.synth_id_map)
            if loaded.size > 0:
                return seed_index, loaded
        return seed_index, None

    seed_index = VectorIndex.load(
        settings.index_dir / "seed.faiss",
        settings.index_dir / "seed_id_map.json",
    )
    synth_path = settings.index_dir / "synth.faiss"
    synth_map = settings.index_dir / "synth_id_map.json"
    synth_index = None
    if synth_path.exists() and synth_map.exists():
        loaded = VectorIndex.load(synth_path, synth_map)
        if loaded.size > 0:
            synth_index = loaded
    return seed_index, synth_index


def _ollama_retry_kwargs(settings: Settings) -> dict[str, Any]:
    return {
        "max_retries": settings.ollama_max_retries,
        "retry_backoff_seconds": settings.ollama_retry_backoff_seconds,
    }


def partial_val_path(detail_path: Path) -> Path:
    return detail_path.with_suffix(detail_path.suffix + ".partial")


def load_partial_val_results(path: Path) -> dict[str, dict]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    by_qid: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            by_qid[row["qid"]] = row
    return by_qid


def _append_partial_row(path: Path, row_out: dict, *, lock: threading.Lock) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(row_out, ensure_ascii=True) + "\n"
    with lock:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()


def _write_val_detail(path: Path, row_outs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row_out in row_outs:
            handle.write(json.dumps(row_out, ensure_ascii=True) + "\n")


def _manifest_touch_val_progress(
    manifest: dict[str, Any] | None,
    manifest_path: Path | None,
    *,
    run_name: str,
    partial_path: Path,
    completed: int,
    total: int,
) -> None:
    if manifest is None or manifest_path is None:
        return
    set_val_in_progress(
        manifest,
        run_name=run_name,
        partial_path=partial_path,
        completed=completed,
        total=total,
    )
    save_manifest(manifest_path, manifest)


@dataclass(frozen=True)
class ValEvalContext:
    settings: Settings
    records: dict[str, Record]
    record_urls: dict[str, str]
    seed_index: VectorIndex
    synth_index: VectorIndex | None
    seed_only: bool
    embedding_cache: dict[str, dict]
    chunk_index: dict[str, dict[int, str]]


def score_val_row(ctx: ValEvalContext, row: dict) -> dict:
    retry = _ollama_retry_kwargs(ctx.settings)
    question = row["question"]
    gold = row["gold"]
    document_url = str(row.get("document_url", ""))
    cached = ctx.embedding_cache.get(row["qid"])
    query_embedding = cached["query_embedding"] if cached else None
    gold_embedding = cached["gold_embedding"] if cached else None
    t0 = time.perf_counter()
    result = answer_question(
        ctx.settings,
        question=question,
        records=ctx.records,
        seed_index=ctx.seed_index,
        synth_index=ctx.synth_index,
        seed_only=ctx.seed_only,
        query_embedding=query_embedding,
        chunk_index=ctx.chunk_index,
    )
    gen_elapsed = time.perf_counter() - t0
    pred = result["answer"]
    f1 = token_f1(pred, gold)
    em = exact_match(pred, gold)
    pred_emb = embed_text(
        ctx.settings.ollama_url, ctx.settings.ollama_embed_model, pred, **retry
    )
    if gold_embedding is None:
        gold_embedding = embed_text(
            ctx.settings.ollama_url,
            ctx.settings.ollama_embed_model,
            gold,
            **retry,
        )
    cos = cosine_similarity(pred_emb, gold_embedding)
    context = str(result.get("context") or "")

    return {
        "qid": row["qid"],
        "question": question,
        "gold": gold,
        "document_url": document_url,
        "pred": pred,
        "pred_raw": result.get("answer_raw"),
        "abstain": is_abstain(pred),
        "token_f1": f1,
        "exact_match": em,
        "cosine": cos,
        "gold_in_pred": gold_in_pred(pred, gold),
        "gold_url_in_top_k": gold_url_in_top_k(result["hits"], ctx.record_urls, document_url),
        "chunk_has_gold_span": gold_span_in_context(gold, context),
        "seed_in_top_k": result["seed_in_top_k"],
        "synthetic_in_top_k": result["synthetic_in_top_k"],
        "top_k_used": result.get("top_k_used", ctx.settings.top_k),
        "elapsed_seconds": round(gen_elapsed, 3),
        "hits": result["hits"],
    }


def run_train_spot_check(
    ctx: ValEvalContext,
    train_rows: list[dict],
) -> dict[str, float]:
    """Fixed train questions — memorization diagnostic (not in drift primary metric)."""
    if not train_rows:
        return {"train_spot_check_n": 0, "mean_train_spot_f1": 0.0}
    f1s: list[float] = []
    for row in train_rows:
        scored = score_val_row(ctx, row)
        f1s.append(float(scored["token_f1"]))
    return {
        "train_spot_check_n": len(train_rows),
        "mean_train_spot_f1": sum(f1s) / len(f1s),
    }


def _protocol_int(
    manifest: dict[str, Any] | None,
    key: str,
    default: int,
) -> int:
    if manifest is None:
        return default
    raw = manifest.get("protocol", {}).get(key, default)
    return int(raw) if raw is not None else default


def eval_val(
    settings: Settings,
    *,
    run_name: str,
    seed_only: bool,
    synthetic_only: bool = False,
    limit: int | None = None,
    synthetic_count: int = 0,
    eval_workers: int | None = None,
    use_val_cache: bool = True,
    drift_run: DriftRun | None = None,
    results_dir: Path | None = None,
    manifest: dict[str, Any] | None = None,
    manifest_path: Path | None = None,
    force: bool = False,
    snapshot_dir: Path | None = None,
) -> dict:
    val_path = settings.data_dir / "nq" / "val_pool.jsonl"
    val_rows = load_pool(val_path)
    if limit is not None:
        effective_limit = limit
    elif drift_run is not None:
        effective_limit = drift_run.val_limit
    else:
        effective_limit = settings.val_limit
    if effective_limit is not None:
        val_rows = val_rows[:effective_limit]

    seed_records_path = (
        drift_run.seed_records if drift_run is not None else settings.data_dir / "records" / "seed.jsonl"
    )
    seed_records = load_records(seed_records_path)
    records = dict(seed_records)
    synthetic_path = (
        drift_run.synthetic_records
        if drift_run is not None
        else settings.data_dir / "records" / "synthetic.jsonl"
    )
    if synthetic_path.exists() and synthetic_path.stat().st_size > 0:
        records.update(load_records(synthetic_path))

    seed_index, synth_index = load_indexes(
        settings, drift_run=drift_run, snapshot_dir=snapshot_dir
    )
    if synthetic_only:
        if synth_index is None or synth_index.size <= 0:
            raise ValueError("synthetic_only=True requires a non-empty synthetic index")
        seed_index = VectorIndex.empty(seed_index.dim)
        seed_only = False
    workers = eval_workers if eval_workers is not None else settings.eval_workers

    embedding_cache: dict[str, dict] = {}
    cache_file = val_cache.cache_path(settings)
    if use_val_cache and cache_file.exists():
        embedding_cache = val_cache.load_val_embedding_cache(cache_file)
    missing_qids = [row["qid"] for row in val_rows if row["qid"] not in embedding_cache]

    chunk_index = build_seed_chunk_index(records)
    ctx = ValEvalContext(
        settings=settings,
        records=records,
        record_urls={rid: str(rec.metadata.get("document_url", "")) for rid, rec in records.items()},
        seed_index=seed_index,
        synth_index=synth_index,
        seed_only=seed_only,
        embedding_cache=embedding_cache,
        chunk_index=chunk_index,
    )

    if drift_run is not None:
        out_dir = results_dir or drift_run.run_dir
        drift_run.val_dir.mkdir(parents=True, exist_ok=True)
        detail_path = drift_run.val_dir / f"val_{run_name}.jsonl"
        if manifest_path is None:
            manifest_path = drift_run.manifest_path
        if manifest is None and manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        out_dir = results_dir or settings.results_dir
        detail_path = out_dir / f"val_{run_name}.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    if (
        not force
        and manifest is not None
        and val_checkpoint_recorded(manifest, run_name)
        and detail_path.exists()
    ):
        existing = find_val_checkpoint(manifest, run_name) or {}
        print(
            f"val eval: checkpoint {run_name} already complete "
            f"(mean_f1={existing.get('mean_token_f1', '?')})",
            flush=True,
        )
        return {
            "run_name": run_name,
            "timestamp": existing.get("timestamp", datetime.now(UTC).isoformat()),
            "synthetic_count": existing.get("synthetic_count", synthetic_count),
            "seed_only": seed_only,
            "n_val": existing.get("n_val", len(val_rows)),
            "eval_workers": workers,
            "mean_token_f1": existing.get("mean_token_f1", 0.0),
            "mean_exact_match": 0.0,
            "mean_cosine": 0.0,
            "mean_gold_in_pred": 0.0,
            "mean_gold_url_in_top_k": 0.0,
            "val_embed_cache": bool(embedding_cache),
            "val_embed_cache_hits": len(val_rows) - len(missing_qids),
            "detail_path": str(detail_path),
            "resumed": True,
            "skipped": True,
        }

    partial_path = partial_val_path(detail_path)
    completed_by_qid = load_partial_val_results(partial_path)
    if completed_by_qid:
        print(
            f"val eval: resuming {len(completed_by_qid)}/{len(val_rows)} from {partial_path}",
            flush=True,
        )

    print(
        f"val eval: n={len(val_rows)} workers={workers} seed_only={seed_only}"
        + (f" (val_limit={effective_limit})" if effective_limit is not None else ""),
        flush=True,
    )
    if use_val_cache and embedding_cache:
        cached_n = len(val_rows) - len(missing_qids)
        print(
            f"val embed cache: {cached_n}/{len(val_rows)} from {cache_file}",
            flush=True,
        )
        if missing_qids:
            print(
                f"val embed cache: missing {len(missing_qids)} qids (will embed on the fly)",
                flush=True,
            )
    elif use_val_cache:
        print(
            f"val embed cache: not found at {cache_file} (run: make cache-val)",
            flush=True,
        )
    retry = _ollama_retry_kwargs(settings)
    print("ollama healthcheck (embed)...", flush=True)
    embed_text(settings.ollama_url, settings.ollama_embed_model, "healthcheck", **retry)
    print("ollama healthcheck ok", flush=True)

    val_started = time.perf_counter()
    progress_every = 1 if len(val_rows) <= 50 else 10
    row_outs: list[dict | None] = [None] * len(val_rows)
    for idx, row in enumerate(val_rows):
        cached_row = completed_by_qid.get(row["qid"])
        if cached_row is not None:
            row_outs[idx] = cached_row

    partial_lock = threading.Lock()
    scored_f1: list[float] = [
        row_outs[i]["token_f1"] for i in range(len(val_rows)) if row_outs[i] is not None
    ]
    manifest_every = progress_every

    def _on_row_done(idx: int, row_out: dict) -> None:
        row_outs[idx] = row_out
        scored_f1.append(row_out["token_f1"])
        _append_partial_row(partial_path, row_out, lock=partial_lock)
        done = sum(1 for r in row_outs if r is not None)
        if manifest is not None and (
            done % manifest_every == 0 or done == len(val_rows)
        ):
            _manifest_touch_val_progress(
                manifest,
                manifest_path,
                run_name=run_name,
                partial_path=partial_path,
                completed=done,
                total=len(val_rows),
            )
        if done % progress_every == 0 or done == len(val_rows):
            print(
                f"val {done}/{len(val_rows)} mean_f1={mean(scored_f1):.4f}",
                flush=True,
            )

    pending: list[tuple[int, dict]] = [
        (idx, row) for idx, row in enumerate(val_rows) if row_outs[idx] is None
    ]

    if pending:
        _manifest_touch_val_progress(
            manifest,
            manifest_path,
            run_name=run_name,
            partial_path=partial_path,
            completed=len(val_rows) - len(pending),
            total=len(val_rows),
        )
        print(
            f"val scoring: {len(pending)} questions, workers={workers} "
            f"(progress every {progress_every})…",
            flush=True,
        )

    if workers <= 1:
        for idx, row in pending:
            _on_row_done(idx, score_val_row(ctx, row))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(score_val_row, ctx, row): idx for idx, row in pending}
            for fut in as_completed(futures):
                idx = futures[fut]
                _on_row_done(idx, fut.result())

    for i, row_out in enumerate(row_outs):
        if row_out is None:
            raise RuntimeError(f"val eval incomplete: missing row index {i}")

    _write_val_detail(detail_path, row_outs)
    if partial_path.exists():
        partial_path.unlink()

    if manifest is not None and manifest_path is not None:
        clear_val_in_progress(manifest)
        save_manifest(manifest_path, manifest)

    val_elapsed = time.perf_counter() - val_started
    bootstrap_samples = _protocol_int(
        manifest,
        "bootstrap_samples",
        settings.bootstrap_samples,
    )
    t_summary = time.perf_counter()
    agg = summarize_val_rows(row_outs, bootstrap_samples=bootstrap_samples)
    summary_elapsed = time.perf_counter() - t_summary

    train_spot: dict[str, float] = {}
    spot_n = _protocol_int(
        manifest,
        "train_spot_check_n",
        settings.train_spot_check_n,
    )
    if spot_n > 0 and manifest is not None:
        train_qids = list(manifest.get("train_qids", []))[:spot_n]
        if train_qids:
            train_path = (
                drift_run.train_pool
                if drift_run is not None
                else settings.data_dir / "nq" / "train_pool.jsonl"
            )
            by_qid = {r["qid"]: r for r in load_jsonl(train_path)}
            spot_rows = [by_qid[q] for q in train_qids if q in by_qid]
            print(
                f"train spot-check: {len(spot_rows)} questions "
                "(set train_spot_check_n=0 to skip)",
                flush=True,
            )
            t_spot = time.perf_counter()
            train_spot = run_train_spot_check(ctx, spot_rows)
            print(
                f"train spot-check done in {time.perf_counter() - t_spot:.1f}s",
                flush=True,
            )
    elif manifest is not None:
        train_spot = {"train_spot_check_n": 0, "mean_train_spot_f1": 0.0}

    if summary_elapsed >= 1.0:
        print(f"val summary aggregation done in {summary_elapsed:.1f}s", flush=True)

    summary = {
        "run_name": run_name,
        "timestamp": datetime.now(UTC).isoformat(),
        "synthetic_count": synthetic_count,
        "seed_only": seed_only,
        "synthetic_only": synthetic_only,
        "n_val": len(val_rows),
        "eval_workers": workers,
        "protocol_hash": protocol_fingerprint(settings),
        **agg,
        "val_elapsed_seconds": round(val_elapsed, 2),
        "val_seconds_per_question": round(val_elapsed / len(val_rows), 3) if val_rows else 0.0,
        **train_spot,
        "val_embed_cache": bool(embedding_cache),
        "val_embed_cache_hits": len(val_rows) - len(missing_qids),
        "detail_path": str(detail_path),
        "resumed": bool(completed_by_qid),
    }
    return summary


def append_drift_row(
    settings: Settings,
    summary: dict,
    *,
    csv_path: Path | None = None,
) -> None:
    path = csv_path or (settings.results_dir / "drift.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    row = {k: summary.get(k) for k in DRIFT_CSV_FIELDS}
    if "protocol_hash" not in summary or not summary.get("protocol_hash"):
        row["protocol_hash"] = protocol_fingerprint(settings)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=DRIFT_CSV_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate validation pool (val split).")
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument(
        "--seed-only",
        action="store_true",
        help="Retrieve from seed index only (baseline)",
    )
    parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Retrieve from synthetic index only",
    )
    parser.add_argument("--limit", type=int, default=None, help="Smoke: first N val questions")
    parser.add_argument(
        "--synthetic-count",
        type=int,
        default=0,
        help="Label for drift.csv (synthetic docs admitted so far)",
    )
    parser.add_argument(
        "--append-drift-csv",
        action="store_true",
        help="Append summary row to results/drift.csv",
    )
    parser.add_argument("--eval-workers", type=int, default=None)
    parser.add_argument(
        "--experiment",
        type=Path,
        default=None,
        help="Experiment dir or experiment.toml (phase 1/2 outputs under experiments/<name>/)",
    )
    parser.add_argument(
        "--no-val-cache",
        action="store_true",
        help="Ignore data/nq/val_embeddings.jsonl and embed questions/gold each run",
    )
    args = parser.parse_args()
    settings = load_settings()
    drift_run = None
    csv_path = None
    if args.experiment is not None:
        from .experiment import load_experiment

        drift_run = load_experiment(args.experiment, settings)
        csv_path = drift_run.drift_csv

    try:
        summary = eval_val(
            settings,
            run_name=args.run_name,
            seed_only=args.seed_only,
            synthetic_only=args.synthetic_only,
            limit=args.limit,
            synthetic_count=args.synthetic_count,
            eval_workers=args.eval_workers,
            use_val_cache=not args.no_val_cache,
            drift_run=drift_run,
        )
    except OllamaError as exc:
        raise SystemExit(f"Ollama error: {exc}") from exc

    if args.append_drift_csv:
        append_drift_row(settings, summary, csv_path=csv_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
