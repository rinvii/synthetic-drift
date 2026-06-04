"""Seed vs synthetic corpus / retrieval visualizations."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

from .plot_style import PALETTE, add_footer, apply_paper_style, style_axes
from .plot_val_detail import load_val_rows
from .records import load_jsonl


_CHECKPOINT_RE = re.compile(r"^checkpoint_(\d+)$")


def synthetic_count_from_val_name(name: str) -> int:
    if name == "baseline":
        return 0
    match = _CHECKPOINT_RE.match(name)
    if match:
        return int(match.group(1))
    return 0


def list_val_detail_files(val_dir: Path) -> list[Path]:
    paths = [
        p
        for p in val_dir.glob("val_*.jsonl")
        if not p.name.endswith(".partial") and p.is_file()
    ]
    return sorted(paths, key=lambda p: synthetic_count_from_val_name(p.stem.removeprefix("val_")))


def _val_checkpoint_summaries(val_dir: Path, *, top_k: int) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for path in list_val_detail_files(val_dir):
        rows = load_val_rows(path)
        label = path.stem.removeprefix("val_")
        synth_n = synthetic_count_from_val_name(label)
        seed_hits = np.array([float(r["seed_in_top_k"]) for r in rows])
        synth_hits = np.array([float(r["synthetic_in_top_k"]) for r in rows])
        f1 = np.array([float(r["token_f1"]) for r in rows])
        summaries.append(
            {
                "label": label,
                "synthetic_count": synth_n,
                "n": len(rows),
                "mean_seed": float(seed_hits.mean()),
                "mean_synth": float(synth_hits.mean()),
                "mean_seed_share": float(seed_hits.mean() / top_k),
                "mean_synth_share": float(synth_hits.mean() / top_k),
                "pct_any_synth": float((synth_hits > 0).mean()),
                "mean_f1": float(f1.mean()),
            }
        )
    return summaries


def _admit_answer_text(row: dict[str, Any]) -> str:
    text = str(row.get("text", ""))
    if "Answer:" in text:
        return text.split("Answer:", 1)[1].strip()
    return text.strip()


def _admit_outcome(train_f1: float, answer: str) -> str:
    if "does not mention" in answer.lower() or "context does not" in answer.lower():
        return "abstain"
    if train_f1 <= 0:
        return "wrong"
    if train_f1 >= 0.9:
        return "strong"
    return "partial"


def _train_admit_retrieval(synthetic_path: Path) -> list[dict[str, Any]]:
    if not synthetic_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for i, row in enumerate(load_jsonl(synthetic_path), start=1):
        meta = row.get("metadata") or {}
        retrieved = meta.get("retrieved_ids") or []
        n_seed = sum(1 for rid in retrieved if str(rid).startswith("seed_"))
        n_synth = sum(1 for rid in retrieved if str(rid).startswith("synth_"))
        n_total = len(retrieved) or 1
        train_f1 = float(meta.get("train_f1", 0))
        answer = _admit_answer_text(row)
        rows.append(
            {
                "admit_index": i,
                "synthetic_count": i,
                "n_seed": n_seed,
                "n_synth": n_synth,
                "synth_share": n_synth / n_total,
                "train_f1": train_f1,
                "outcome": _admit_outcome(train_f1, answer),
            }
        )
    return rows


OUTCOME_COLORS = {
    "strong": PALETTE["positive"],
    "partial": PALETTE["primary"],
    "wrong": PALETTE["gold"],
    "abstain": PALETTE["accent"],
}

OUTCOME_LABELS = {
    "strong": "Strong (F1 ≥ 0.9)",
    "partial": "Partial (0 < F1 < 0.9)",
    "wrong": "Wrong (F1 = 0)",
    "abstain": "Abstain",
}


def plot_retrieval_mix_vs_synthetic(
    val_dir: Path,
    *,
    out_dir: Path,
    top_k: int = 5,
) -> Path | None:
    summaries = _val_checkpoint_summaries(val_dir, top_k=top_k)
    if not summaries:
        return None

    apply_paper_style()
    xs = [s["synthetic_count"] for s in summaries]
    seed_share = [s["mean_seed_share"] for s in summaries]
    synth_share = [s["mean_synth_share"] for s in summaries]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.stackplot(
        xs,
        seed_share,
        synth_share,
        labels=["Seed (mean share of top-k)", "Synthetic (mean share of top-k)"],
        colors=[PALETTE["primary"], PALETTE["accent"]],
        alpha=0.88,
    )
    ax.plot(xs, seed_share, color=PALETTE["primary"], lw=0.0)
    for x, ss, sy in zip(xs, seed_share, synth_share, strict=True):
        if sy > 0.02:
            ax.annotate(
                f"{sy * 100:.0f}% synth",
                xy=(x, ss + sy / 2),
                fontsize=8,
                ha="center",
                color=PALETTE["ink"],
            )
    ax.set_xlabel("Synthetic documents admitted (at val time)")
    ax.set_ylabel("Mean share of top-k slots")
    ax.set_ylim(0, 1.02)
    ax.set_title("Val retrieval mix: seed vs synthetic in top-k")
    ax.legend(loc="upper left", fontsize=9)
    _set_xlim_counts(ax, xs)
    style_axes(ax)
    add_footer(
        fig,
        f"{len(summaries)} val checkpoint(s) · top_k={top_k} · stacked = mean seed + synthetic share",
    )
    fig.subplots_adjust(bottom=0.14)
    out_path = out_dir / "retrieval_mix_vs_synthetic.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_retrieval_mix_latest(
    val_dir: Path,
    *,
    out_dir: Path,
    top_k: int = 5,
) -> Path | None:
    paths = list_val_detail_files(val_dir)
    if not paths:
        return None
    latest = paths[-1]
    rows = load_val_rows(latest)
    label = latest.stem.removeprefix("val_")
    synth_n = synthetic_count_from_val_name(label)

    counts = np.zeros(top_k + 1, dtype=int)
    for row in rows:
        k = int(float(row["synthetic_in_top_k"]))
        counts[min(k, top_k)] += 1

    apply_paper_style()
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    fig.patch.set_facecolor(PALETTE["bg"])
    xs = np.arange(top_k + 1)
    bars = ax.bar(
        xs,
        counts,
        color=PALETTE["accent"],
        edgecolor=PALETTE["card"],
        linewidth=0.8,
        alpha=0.92,
    )
    for bar, c in zip(bars, counts, strict=True):
        if c > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                str(c),
                ha="center",
                va="bottom",
                fontsize=9,
                color=PALETTE["ink"],
            )
    ax.set_xticks(xs)
    ax.set_xlabel("# synthetic hits in top-k")
    ax.set_ylabel("Val questions")
    ax.set_title(f"Synthetic retrieval presence — {label}")
    legend_handles = [
        Patch(facecolor=PALETTE["accent"], label="Questions at this synthetic hit count"),
        Patch(facecolor=PALETTE["primary"], label=f"Mean seed hits ≈ {np.mean([r['seed_in_top_k'] for r in rows]):.1f}"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=9)
    style_axes(ax)
    add_footer(fig, f"synthetic_count={synth_n} · n={len(rows)} · top_k={top_k}")
    fig.subplots_adjust(bottom=0.14)
    out_path = out_dir / f"retrieval_mix_{label}.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_train_admit_quality(
    synthetic_path: Path,
    *,
    out_dir: Path,
    rolling_window: int = 25,
) -> Path | None:
    """Ingested synthetic accuracy: per-admit F1, rolling mean, outcome mix."""
    admits = _train_admit_retrieval(synthetic_path)
    if not admits:
        return None

    apply_paper_style()
    fig = plt.figure(figsize=(9.5, 6.2))
    fig.patch.set_facecolor(PALETTE["bg"])
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.15, 1.0], hspace=0.32)

    xs = [a["synthetic_count"] for a in admits]
    f1 = [a["train_f1"] for a in admits]
    outcomes = [a["outcome"] for a in admits]

    ax_f1 = fig.add_subplot(gs[0, 0])
    colors = [OUTCOME_COLORS[o] for o in outcomes]
    ax_f1.bar(
        xs,
        f1,
        color=colors,
        edgecolor=PALETTE["card"],
        linewidth=0.6,
        alpha=0.92,
        label="Per-admit token F1",
    )
    if len(f1) >= 2:
        window = min(rolling_window, len(f1))
        roll = np.convolve(f1, np.ones(window) / window, mode="valid")
        roll_x = xs[window - 1 :]
        ax_f1.plot(
            roll_x,
            roll,
            color=PALETTE["ink"],
            linewidth=2.2,
            marker="o",
            markerfacecolor=PALETTE["card"],
            markeredgewidth=1.5,
            label=f"Rolling mean (w={window})",
        )
    ax_f1.axhline(float(np.mean(f1)), color=PALETTE["baseline"], linestyle=(0, (4, 4)), lw=1.4)
    ax_f1.text(
        xs[-1],
        float(np.mean(f1)),
        f"  mean={np.mean(f1):.2f}",
        va="bottom",
        fontsize=8,
        color=PALETTE["muted"],
    )
    ax_f1.set_ylabel("Train token F1")
    ax_f1.set_title("Ingested synthetic accuracy (at admit time)")
    ax_f1.set_ylim(0, 1.05)
    _set_xlim_counts(ax_f1, xs)
    ax_f1.legend(loc="upper right", fontsize=8)
    style_axes(ax_f1)

    ax_mix = fig.add_subplot(gs[1, 0])
    outcome_order = ["strong", "partial", "wrong", "abstain"]
    bottom = np.zeros(len(xs))
    for key in outcome_order:
        mask = np.array([1.0 if o == key else 0.0 for o in outcomes])
        ax_mix.bar(
            xs,
            mask,
            bottom=bottom,
            color=OUTCOME_COLORS[key],
            edgecolor=PALETTE["card"],
            linewidth=0.5,
            label=OUTCOME_LABELS[key],
        )
        bottom = bottom + mask
    ax_mix.set_xlabel("Synthetic admit #")
    ax_mix.set_ylabel("Admits (stacked)")
    ax_mix.set_ylim(0, 1.2)
    ax_mix.set_yticks([0, 1])
    ax_mix.set_yticklabels(["0", "1"])
    ax_mix.set_title("What we indexed (outcome per admit)")
    _set_xlim_counts(ax_mix, xs)
    ax_mix.legend(loc="upper left", ncol=2, fontsize=8, frameon=False)
    style_axes(ax_mix)

    n = len(admits)
    pct = lambda k: 100 * sum(1 for o in outcomes if o == k) / n
    add_footer(
        fig,
        f"n={n} admits · mean F1={np.mean(f1):.2f} · "
        f"abstain {pct('abstain'):.0f}% · wrong {pct('wrong'):.0f}% · "
        f"partial {pct('partial'):.0f}% · strong {pct('strong'):.0f}%",
    )
    fig.subplots_adjust(bottom=0.12, top=0.94)
    out_path = out_dir / "train_admit_quality.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_train_admit_retrieval(
    synthetic_path: Path,
    *,
    out_dir: Path,
) -> Path | None:
    admits = _train_admit_retrieval(synthetic_path)
    if not admits:
        return None

    apply_paper_style()
    fig, (ax_share, ax_f1) = plt.subplots(2, 1, figsize=(9.0, 6.5), sharex=True)
    fig.patch.set_facecolor(PALETTE["bg"])

    xs = [a["synthetic_count"] for a in admits]
    seed_n = [a["n_seed"] for a in admits]
    synth_n = [a["n_synth"] for a in admits]
    ax_share.stackplot(
        xs,
        seed_n,
        synth_n,
        labels=["Seed ids in train retrieve", "Synthetic ids in train retrieve"],
        colors=[PALETTE["primary"], PALETTE["accent"]],
        alpha=0.88,
    )
    ax_share.set_ylabel("Retrieved ids (count)")
    ax_share.set_title("At each train admit: what entered the generation context?")
    ax_share.legend(loc="upper left", fontsize=9)
    _set_xlim_counts(ax_share, xs)
    style_axes(ax_share)

    train_f1 = [a["train_f1"] for a in admits]
    ax_f1.bar(
        xs,
        train_f1,
        color=PALETTE["teal"],
        alpha=0.75,
        edgecolor=PALETTE["card"],
        linewidth=0.6,
    )
    ax_f1.set_xlabel("Synthetic admit #")
    ax_f1.set_ylabel("Train token F1")
    ax_f1.set_ylim(0, 1.05)
    ax_f1.set_title("Train answer F1 at admit time")
    style_axes(ax_f1)

    add_footer(fig, f"{len(admits)} admits from {synthetic_path.name}")
    fig.subplots_adjust(bottom=0.10, hspace=0.28)
    out_path = out_dir / "train_admit_retrieval.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_seed_synthetic_dashboard(
    *,
    val_dir: Path,
    synthetic_path: Path,
    out_dir: Path,
    top_k: int = 5,
) -> list[Path]:
    """Write all seed vs synthetic figures; skip any missing inputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    mix = plot_retrieval_mix_vs_synthetic(val_dir, out_dir=out_dir, top_k=top_k)
    if mix is not None:
        written.append(mix)

    latest = plot_retrieval_mix_latest(val_dir, out_dir=out_dir, top_k=top_k)
    if latest is not None:
        written.append(latest)

    quality = plot_train_admit_quality(synthetic_path, out_dir=out_dir)
    if quality is not None:
        written.append(quality)

    train = plot_train_admit_retrieval(synthetic_path, out_dir=out_dir)
    if train is not None:
        written.append(train)

    return written


def _set_xlim_counts(ax: plt.Axes, xs: list[int]) -> None:
    if not xs:
        return
    x_min, x_max = min(xs), max(xs)
    if x_min == x_max:
        pad = max(10, x_max * 0.15 + 5)
        ax.set_xlim(x_min - pad, x_max + pad)
    else:
        span = x_max - x_min
        pad = max(5, span * 0.08)
        ax.set_xlim(x_min - pad, x_max + pad)


def main() -> None:
    import argparse

    from .config import load_settings

    parser = argparse.ArgumentParser(description="Plot seed vs synthetic retrieval/corpus.")
    parser.add_argument(
        "--experiment",
        type=Path,
        default=None,
        help="Experiment dir (default: results/)",
    )
    args = parser.parse_args()
    settings = load_settings()
    exp = args.experiment or settings.results_dir
    val_dir = exp / "val"
    synthetic_path = exp / "synthetic.jsonl"
    out_dir = exp / "figures"

    written = plot_seed_synthetic_dashboard(
        val_dir=val_dir,
        synthetic_path=synthetic_path,
        out_dir=out_dir,
        top_k=settings.top_k,
    )
    if not written:
        raise SystemExit(f"No figures written (check {val_dir} and {synthetic_path})")
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
