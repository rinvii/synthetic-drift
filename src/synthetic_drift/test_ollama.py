"""Smoke-test Ollama connectivity and parallel embedding throughput."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from .config import load_settings
from .ollama import OllamaError, embed_text, embed_texts


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Ollama URL and parallel embeds.")
    parser.add_argument("--n", type=int, default=24, help="Number of probe embeds")
    args = parser.parse_args()

    settings = load_settings()
    base = settings.ollama_url
    model = settings.ollama_embed_model

    report: dict = {
        "ollama_url": base,
        "embed_model": model,
        "embed_workers_config": settings.embed_workers,
    }

    try:
        tags = requests.get(f"{base}/api/tags", timeout=15)
        report["tags_status"] = tags.status_code
        if tags.ok:
            names = [m.get("name") for m in tags.json().get("models", [])]
            report["models"] = names
            report["embed_model_present"] = any("nomic-embed" in (n or "") for n in names)
    except Exception as exc:
        report["tags_error"] = str(exc)

    texts = [f"probe sentence {i} for synthetic drift ingest test." for i in range(args.n)]

    try:
        t0 = time.perf_counter()
        dim = len(embed_text(base, model, texts[0]))
        report["single_embed_seconds"] = round(time.perf_counter() - t0, 3)
        report["embedding_dim"] = dim

        ps = requests.get(f"{base}/api/ps", timeout=15)
        if ps.ok:
            loaded = []
            for m in ps.json().get("models", []):
                vram = int(m.get("size_vram") or 0)
                loaded.append(
                    {
                        "name": m.get("name"),
                        "size_vram_bytes": vram,
                        "on_gpu": vram > 0,
                    }
                )
            report["loaded_models"] = loaded
            embed_loaded = next(
                (x for x in loaded if "nomic-embed" in (x.get("name") or "")),
                None,
            )
            if embed_loaded is not None:
                report["embed_on_gpu"] = embed_loaded["on_gpu"]

        t0 = time.perf_counter()
        embed_texts(base, model, texts, max_workers=1)
        seq_s = time.perf_counter() - t0
        report["sequential"] = {
            "n": args.n,
            "seconds": round(seq_s, 3),
            "req_per_sec": round(args.n / seq_s, 2) if seq_s else None,
        }

        for workers in (2, 4, 8):
            t0 = time.perf_counter()
            embed_texts(base, model, texts, max_workers=workers)
            par_s = time.perf_counter() - t0
            report[f"parallel_{workers}"] = {
                "seconds": round(par_s, 3),
                "req_per_sec": round(args.n / par_s, 2) if par_s else None,
                "speedup_vs_sequential": round(seq_s / par_s, 2) if par_s else None,
            }
    except OllamaError as exc:
        report["embed_error"] = str(exc)
        raise SystemExit(1) from exc

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
