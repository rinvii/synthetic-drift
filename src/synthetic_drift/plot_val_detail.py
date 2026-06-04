"""Per-question val diagnostics from val_*.jsonl (works after phase1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

from .plot_style import PALETTE, add_footer, apply_paper_style, style_axes
from .records import load_jsonl


def _is_abstain(pred: str) -> bool:
    text = pred.lower()
    return "does not mention" in text or "context does not" in text


def classify_row(row: dict[str, Any]) -> str:
    """Mutually exclusive outcome bucket for one val question."""
    if _is_abstain(str(row.get("pred", ""))):
        return "abstain"
    if float(row.get("gold_url_in_top_k", 0)) < 0.5:
        return "retrieve_miss"
    if float(row.get("token_f1", 0)) <= 0:
        return "retrieve_ok_gen_fail"
    if float(row.get("token_f1", 0)) >= 0.9:
        return "strong_hit"
    return "partial_hit"


OUTCOME_ORDER = [
    "strong_hit",
    "partial_hit",
    "retrieve_ok_gen_fail",
    "abstain",
    "retrieve_miss",
]

OUTCOME_LABELS = {
    "strong_hit": "Strong (F1 ≥ 0.9)",
    "partial_hit": "Partial (0 < F1 < 0.9)",
    "retrieve_ok_gen_fail": "URL hit, F1 = 0",
    "abstain": "Abstain",
    "retrieve_miss": "URL miss",
}

OUTCOME_LEGEND_LABELS = {
    "strong_hit": "Strong",
    "partial_hit": "Partial",
    "retrieve_ok_gen_fail": "URL hit · F1=0",
    "abstain": "Abstain",
    "retrieve_miss": "URL miss",
}

OUTCOME_COLORS = {
    "strong_hit": PALETTE["positive"],
    "partial_hit": PALETTE["primary"],
    "retrieve_ok_gen_fail": PALETTE["gold"],
    "abstain": PALETTE["accent"],
    "retrieve_miss": PALETTE["negative"],
}


def load_val_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    rows = load_jsonl(path)
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows


def outcome_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = {k: 0 for k in OUTCOME_ORDER}
    for row in rows:
        counts[classify_row(row)] += 1
    return counts


def plot_val_detail_jsonl(
    detail_path: Path,
    *,
    out_dir: Path | None = None,
    run_label: str | None = None,
) -> Path:
    """Write a 2×2 diagnostic figure for one val_*.jsonl file."""
    apply_paper_style()
    rows = load_val_rows(detail_path)
    label = run_label or detail_path.stem.removeprefix("val_")

    f1 = np.array([float(r["token_f1"]) for r in rows], dtype=float)
    cosine = np.array([float(r["cosine"]) for r in rows], dtype=float)
    url_hit = np.array([float(r["gold_url_in_top_k"]) for r in rows], dtype=float)
    n = len(rows)

    fig = plt.figure(figsize=(11.0, 9.0))
    fig.patch.set_facecolor(PALETTE["bg"])
    gs = GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.0, 1.05],
        hspace=0.40,
        wspace=0.32,
        top=0.90,
        bottom=0.11,
        left=0.08,
        right=0.97,
    )

    # --- Panel A: F1 distribution ---
    ax_hist = fig.add_subplot(gs[0, 0])
    bins = np.linspace(0, 1, 21)
    ax_hist.hist(
        f1,
        bins=bins,
        color=PALETTE["primary"],
        edgecolor=PALETTE["card"],
        linewidth=0.6,
        alpha=0.92,
    )
    ax_hist.axvline(float(f1.mean()), color=PALETTE["accent"], lw=2.0, label=f"mean={f1.mean():.3f}")
    ax_hist.set_xlabel("Token F1")
    ax_hist.set_ylabel("Questions")
    ax_hist.set_title("Per-question F1 distribution")
    ax_hist.legend(loc="upper right", fontsize=9)
    style_axes(ax_hist)

    # --- Panel B: outcome breakdown (SSD-style stacked bar) ---
    ax_bar = fig.add_subplot(gs[0, 1])
    counts = outcome_counts(rows)
    left = 0.0
    bar_h = 0.42
    for key in OUTCOME_ORDER:
        c = counts[key]
        if c == 0:
            continue
        pct = 100.0 * c / n
        ax_bar.barh(
            0,
            pct,
            left=left,
            height=bar_h,
            color=OUTCOME_COLORS[key],
            edgecolor=PALETTE["card"],
            linewidth=0.8,
            label=f"{OUTCOME_LEGEND_LABELS[key]} ({c})",
        )
        if pct >= 8:
            ax_bar.text(
                left + pct / 2,
                0,
                f"{pct:.0f}%",
                ha="center",
                va="center",
                fontsize=9,
                fontweight="semibold",
                color="white",
            )
        left += pct
    ax_bar.set_xlim(0, 100)
    ax_bar.set_ylim(-0.6, 0.6)
    ax_bar.set_yticks([])
    ax_bar.set_xlabel("Share of validation set (%)")
    ax_bar.set_title("Outcome mix", pad=10)
    bar_handles, bar_labels = ax_bar.get_legend_handles_labels()
    if bar_handles:
        ax_bar.legend(
            bar_handles,
            bar_labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.04),
            bbox_transform=ax_bar.transAxes,
            ncol=2,
            fontsize=7.5,
            frameon=False,
            columnspacing=1.0,
            handletextpad=0.35,
        )
    style_axes(ax_bar, hide_top_right=False)
    ax_bar.spines["left"].set_visible(False)

    # --- Panel C: retrieval vs generation ---
    ax_ret = fig.add_subplot(gs[1, 0])
    jitter = np.random.default_rng(42).uniform(-0.08, 0.08, size=n)
    colors = np.where(url_hit >= 0.5, PALETTE["primary"], PALETTE["negative"])
    ax_ret.scatter(
        url_hit + jitter,
        f1,
        c=colors,
        alpha=0.55,
        s=36,
        edgecolors=PALETTE["card"],
        linewidths=0.4,
    )
    ax_ret.set_xticks([0, 1])
    ax_ret.set_xticklabels(["URL miss", "URL in top-k"])
    ax_ret.set_ylabel("Token F1")
    ax_ret.set_title("Retrieval vs. answer quality")
    ax_ret.set_xlim(-0.25, 1.25)
    ax_ret.set_ylim(-0.05, 1.05)
    legend_handles = [
        Patch(facecolor=PALETTE["primary"], label="Gold URL in top-k"),
        Patch(facecolor=PALETTE["negative"], label="Gold URL miss"),
    ]
    ax_ret.legend(handles=legend_handles, loc="upper left", fontsize=9)
    style_axes(ax_ret)

    # --- Panel D: cosine vs F1 ---
    ax_cos = fig.add_subplot(gs[1, 1])
    ax_cos.scatter(
        cosine,
        f1,
        c=np.where(url_hit >= 0.5, PALETTE["teal"], PALETTE["muted"]),
        alpha=0.55,
        s=36,
        edgecolors=PALETTE["card"],
        linewidths=0.4,
    )
    ax_cos.set_xlabel("Cosine (pred vs gold embed)")
    ax_cos.set_ylabel("Token F1")
    ax_cos.set_title("Semantic similarity vs. token F1", pad=10)
    ax_cos.set_xlim(0.35, 1.02)
    ax_cos.set_ylim(-0.05, 1.05)
    cos_legend_handles = [
        Patch(facecolor=PALETTE["teal"], label="Gold URL in top-k"),
        Patch(facecolor=PALETTE["muted"], label="Gold URL miss"),
    ]
    ax_cos.legend(handles=cos_legend_handles, loc="lower right", fontsize=9)
    style_axes(ax_cos)

    mean_url = float(url_hit.mean())
    add_footer(
        fig,
        f"run={label} · n={n} · mean F1={f1.mean():.3f} · gold URL@k={mean_url:.2f}",
    )
    fig.suptitle(
        f"Validation diagnostics — {label}",
        fontsize=14,
        fontweight="semibold",
        y=0.97,
    )

    target_dir = out_dir or detail_path.parent.parent / "figures"
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"val_detail_{label}.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_val_cdf_compare(
    detail_paths: list[Path],
    *,
    out_dir: Path,
    labels: list[str] | None = None,
) -> Path | None:
    """Overlay F1 CDFs when multiple val_*.jsonl exist (baseline vs checkpoints)."""
    if len(detail_paths) < 2:
        return None

    apply_paper_style()
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    fig.patch.set_facecolor(PALETTE["bg"])

    palette = [PALETTE["baseline"], PALETTE["primary"], PALETTE["teal"], PALETTE["accent"]]
    for i, path in enumerate(sorted(detail_paths, key=lambda p: p.stat().st_mtime)):
        rows = load_val_rows(path)
        f1 = np.sort([float(r["token_f1"]) for r in rows])
        ys = np.arange(1, len(f1) + 1) / len(f1)
        name = labels[i] if labels and i < len(labels) else path.stem.removeprefix("val_")
        color = palette[i % len(palette)]
        ax.plot(
            f1,
            ys,
            color=color,
            linewidth=2.2,
            label=f"{name} (mean={f1.mean():.3f})",
        )

    ax.set_xlabel("Token F1")
    ax.set_ylabel("Fraction of questions ≤ F1")
    ax.set_title("Val F1 cumulative distribution — checkpoint comparison")
    ax.legend(loc="lower right")
    style_axes(ax)
    add_footer(fig, f"{len(detail_paths)} checkpoints compared")
    fig.subplots_adjust(bottom=0.14)

    out_path = out_dir / "val_f1_cdf_compare.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_val_dir(val_dir: Path, *, figures_dir: Path | None = None) -> list[Path]:
    """Plot every val_*.jsonl under an experiment val/ directory."""
    if not val_dir.is_dir():
        return []

    out_dir = figures_dir or val_dir.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(val_dir.glob("val_*.jsonl"))
    written: list[Path] = []
    for detail in paths:
        if detail.name.endswith(".partial"):
            continue
        label = detail.stem.removeprefix("val_")
        written.append(plot_val_detail_jsonl(detail, out_dir=out_dir, run_label=label))

    cdf = plot_val_cdf_compare(paths, out_dir=out_dir)
    if cdf is not None:
        written.append(cdf)
    return written


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Plot per-question val diagnostics.")
    parser.add_argument(
        "detail",
        type=Path,
        nargs="?",
        default=None,
        help="val_*.jsonl path (default: experiment val/val_baseline.jsonl)",
    )
    parser.add_argument(
        "--val-dir",
        type=Path,
        default=None,
        help="Plot all val_*.jsonl in this directory",
    )
    args = parser.parse_args()

    if args.val_dir is not None:
        written = plot_val_dir(args.val_dir)
    elif args.detail is not None:
        written = [plot_val_detail_jsonl(args.detail)]
    else:
        raise SystemExit("Provide detail path or --val-dir")

    if not written:
        raise SystemExit("No figures written")
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
