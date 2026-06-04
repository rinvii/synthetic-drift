#!/usr/bin/env python3
"""Preflight checks before Phase 0 / phase1 (no train loop)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    from synthetic_drift.config import assert_disjoint_pools, load_settings, nq_dir
    from synthetic_drift.eval_val import DRIFT_CSV_FIELDS, append_drift_row, eval_val
    from synthetic_drift.ingest import estimate_ingest
    from synthetic_drift.protocol_fingerprint import protocol_fingerprint
    from synthetic_drift.records import load_jsonl

    settings = load_settings()
    nq = nq_dir(settings.data_dir)
    train_p = nq / "train_pool.jsonl"
    val_p = nq / "val_pool.jsonl"
    seed_idx = settings.index_dir / "seed.faiss"
    exp = ROOT / "experiments" / "closed-loop-1k-snapshots"

    report: dict = {"ok": True, "checks": []}

    def check(name: str, ok: bool, detail: str = "") -> None:
        report["checks"].append({"name": name, "ok": ok, "detail": detail})
        if not ok:
            report["ok"] = False

    train_n = sum(1 for _ in open(train_p, encoding="utf-8"))
    val_n = sum(1 for _ in open(val_p, encoding="utf-8"))
    check("train_pool", train_n >= 1000, f"{train_n} rows")
    check("val_pool", val_n == settings.val_limit, f"{val_n} rows (val_limit={settings.val_limit})")

    try:
        assert_disjoint_pools(settings.data_dir)
        check("disjoint_pools", True)
    except ValueError as exc:
        check("disjoint_pools", False, str(exc))

    check("seed_index_exists", seed_idx.exists(), str(seed_idx))
    est = estimate_ingest(settings)
    check("ingest_estimate", est.get("seed_chunks", 0) > 0, json.dumps(est))

    pf = protocol_fingerprint(settings)
    check("protocol_fingerprint", len(pf) == 16, pf)

    stale = []
    if exp.exists():
        for name in ("manifest.json", "drift.csv", "synthetic.jsonl", "synth.faiss"):
            if (exp / name).exists():
                stale.append(name)
    check(
        "experiment_dir_clean",
        len(stale) == 0,
        f"archive or delete stale: {stale}" if stale else "clean",
    )

    print("preflight: 2-question val smoke (Ollama)...", flush=True)
    try:
        summary = eval_val(
            settings,
            run_name="preflight_smoke",
            seed_only=True,
            limit=2,
            synthetic_count=0,
            use_val_cache=True,
        )
        required = ("mean_token_f1", "abstain_rate", "f1_ci_low", "protocol_hash")
        missing = [k for k in required if k not in summary]
        check("val_smoke", not missing, f"missing keys {missing}" if missing else summary.get("run_name"))
        smoke_csv = ROOT / "results" / "preflight_drift.csv"
        if smoke_csv.exists():
            smoke_csv.unlink()
        append_drift_row(settings, summary, csv_path=smoke_csv)
        header = smoke_csv.read_text(encoding="utf-8").splitlines()[0]
        check("drift_csv_schema", all(f in header for f in DRIFT_CSV_FIELDS[:8]), header[:120])
    except Exception as exc:
        check("val_smoke", False, repr(exc))

    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
