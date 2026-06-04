from __future__ import annotations

import json
from pathlib import Path

from synthetic_drift.config import load_settings
from synthetic_drift.eval_val import load_indexes
from synthetic_drift.experiment import load_experiment
from synthetic_drift.index_store import VectorIndex
from synthetic_drift.metrics import gold_span_in_context, gold_url_in_top_k
from synthetic_drift.records import load_jsonl, load_records
from synthetic_drift.retrieval import build_context, retrieve_hits
from synthetic_drift.retrieval_context import build_seed_chunk_index
from synthetic_drift.val_cache import cache_path, load_val_embedding_cache


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "n": n,
        "mean_gold_url_in_top_k": sum(r["gold_url_in_top_k"] for r in rows) / n,
        "mean_chunk_has_gold_span": sum(r["chunk_has_gold_span"] for r in rows) / n,
        "mean_seed_in_top_k": sum(r["seed_in_top_k"] for r in rows) / n,
        "mean_synthetic_in_top_k": sum(r["synthetic_in_top_k"] for r in rows) / n,
        "mean_seed_share_top_k": sum(r["seed_share_top_k"] for r in rows) / n,
        "synthetic_only_retrieval_rate": sum(
            1 for r in rows if r["synthetic_in_top_k"] > 0 and r["seed_in_top_k"] == 0
        )
        / n,
    }


def main() -> None:
    settings = load_settings()
    run = load_experiment(Path("experiments/closed-loop-10k-snapshots"), settings)
    val_rows = load_jsonl(settings.data_dir / "nq" / "val_pool.jsonl")[: run.val_limit]
    cache = load_val_embedding_cache(cache_path(settings))

    seed_records = load_records(run.seed_records)
    records = dict(seed_records)
    records.update(load_records(run.synthetic_records))
    record_urls = {
        rid: str(record.metadata.get("document_url", "")) for rid, record in records.items()
    }
    chunk_index = build_seed_chunk_index(records)
    seed_index, synth_index = load_indexes(settings, drift_run=run)
    if synth_index is None:
        raise RuntimeError("missing synthetic index")
    empty_seed = VectorIndex.empty(seed_index.dim)

    modes = {
        "seed_only": (seed_index, None, True),
        "seed_plus_synthetic": (seed_index, synth_index, False),
        "synthetic_only": (empty_seed, synth_index, False),
    }
    outputs: dict[str, list[dict]] = {}
    for mode, (mode_seed, mode_synth, seed_only) in modes.items():
        mode_rows = []
        for val in val_rows:
            primary, context_hits = retrieve_hits(
                settings,
                question=val["question"],
                seed_index=mode_seed,
                synth_index=mode_synth,
                records=records,
                seed_only=seed_only,
                query_embedding=cache[val["qid"]]["query_embedding"],
                chunk_index=chunk_index,
            )
            hits = [
                {"record_id": rid, "distance": dist, "kind": kind}
                for rid, dist, kind in primary
            ]
            context = build_context(context_hits, records)
            seed_n = sum(1 for _, _, kind in primary if kind == "seed")
            synth_n = sum(1 for _, _, kind in primary if kind == "synthetic")
            top_k_used = max(len(primary), 1)
            mode_rows.append(
                {
                    "qid": val["qid"],
                    "question": val["question"],
                    "gold": val["gold"],
                    "document_url": val["document_url"],
                    "gold_url_in_top_k": gold_url_in_top_k(
                        hits, record_urls, val["document_url"]
                    ),
                    "chunk_has_gold_span": gold_span_in_context(val["gold"], context),
                    "seed_in_top_k": seed_n,
                    "synthetic_in_top_k": synth_n,
                    "seed_share_top_k": seed_n / top_k_used,
                    "hits": hits,
                }
            )
        outputs[mode] = mode_rows

    summary = {mode: summarize(rows) for mode, rows in outputs.items()}
    qids = [r["qid"] for r in val_rows]
    paired = []
    by_mode = {mode: {r["qid"]: r for r in rows} for mode, rows in outputs.items()}
    for qid in qids:
        seed = by_mode["seed_only"][qid]
        combo = by_mode["seed_plus_synthetic"][qid]
        synth = by_mode["synthetic_only"][qid]
        paired.append(
            {
                "qid": qid,
                "question": seed["question"],
                "gold": seed["gold"],
                "seed_url_hit": seed["gold_url_in_top_k"],
                "combo_url_hit": combo["gold_url_in_top_k"],
                "synth_url_hit": synth["gold_url_in_top_k"],
                "combo_lost_seed_gold_url": (
                    seed["gold_url_in_top_k"] == 1.0
                    and combo["gold_url_in_top_k"] == 0.0
                ),
                "synth_only_has_gold_url": synth["gold_url_in_top_k"] == 1.0,
                "combo_synthetic_in_top_k": combo["synthetic_in_top_k"],
                "combo_seed_in_top_k": combo["seed_in_top_k"],
            }
        )
    summary["paired"] = {
        "combo_lost_seed_gold_url": sum(r["combo_lost_seed_gold_url"] for r in paired),
        "synth_only_has_gold_url": sum(r["synth_only_has_gold_url"] for r in paired),
        "n": len(paired),
    }

    out_dir = run.run_dir
    (out_dir / "retrieval_counterfactual_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (out_dir / "retrieval_counterfactual_rows.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in paired) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
