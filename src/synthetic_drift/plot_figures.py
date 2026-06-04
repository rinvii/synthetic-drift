"""Simple experiment figures (default: 2 PNGs)."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .config import Settings
from .index_store import VectorIndex
from .plot_seed_synthetic import (
    OUTCOME_COLORS,
    _train_admit_retrieval,
    _val_checkpoint_summaries,
)
from .plot_style import METRIC_STYLES, PALETTE, add_footer, apply_paper_style, style_axes

# Train-admit trend lines on ingest panel 2. Per-admit F1 is very noisy, especially
# for long 10k runs, so use a broad window and keep raw points as context.
ADMIT_F1_ROLLING_WINDOW = 250
ADMIT_BAD_RATE_ROLLING_WINDOW = 250


def _effective_rolling_window(n: int, default: int, *, min_points: int = 3) -> int:
    if n < min_points:
        return 0
    return min(default, n)


def _load_drift_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows in {csv_path}")
    return rows


def _xlim_admits(ax: plt.Axes, xs: list[int]) -> None:
    if not xs:
        return
    lo, hi = min(xs), max(xs)
    pad = max(8, (hi - lo) * 0.12 + 4) if hi > lo else max(12, hi * 0.2 + 8)
    ax.set_xlim(lo - pad, hi + pad)


def _ylim_positive(ax: plt.Axes, values: list[float], *, floor: float, pad_frac: float = 0.2) -> None:
    hi = max(values) if values else 0.0
    ax.set_ylim(0, max(floor, hi * (1 + pad_frac) + hi * 0.05))


def _plot_drift_series(
    ax: plt.Axes,
    xs: list[int],
    ys: list[float],
    *,
    color: str,
    label: str,
    marker: str,
    linewidth: float = 2.4,
    markersize: float = 8,
) -> None:
    ax.plot(
        xs,
        ys,
        color=color,
        linewidth=linewidth,
        marker=marker,
        markersize=markersize,
        markerfacecolor=PALETTE["card"],
        markeredgewidth=1.8 if marker != "o" else 2.0,
        markeredgecolor=color,
        label=label,
        zorder=3,
    )


def _metric_series(rows: list[dict[str, str]], key: str) -> list[float]:
    return [float(r.get(key) or 0) for r in rows]


def _ylim_metric_band(ax: plt.Axes, values: list[float], *, floor: float = 0.0, ceiling: float = 1.0) -> None:
    if not values:
        return
    lo, hi = min(values), max(values)
    pad = max(0.02, (hi - lo) * 0.25)
    ax.set_ylim(max(floor, lo - pad), min(ceiling, hi + pad))


def plot_drift_figure(csv_path: Path, *, out_dir: Path | None = None) -> Path:
    """Primary drift panel: token F1/cosine + retrieval diagnostics."""
    apply_paper_style()
    rows = _load_drift_rows(csv_path)
    xs = [int(r["synthetic_count"]) for r in rows]
    f1 = _metric_series(rows, "mean_token_f1")
    f1_lo = _metric_series(rows, "f1_ci_low") if rows[0].get("f1_ci_low") else f1
    f1_hi = _metric_series(rows, "f1_ci_high") if rows[0].get("f1_ci_high") else f1
    f1_url = _metric_series(rows, "mean_token_f1_when_gold_url")
    abstain = _metric_series(rows, "abstain_rate")
    gold_url = _metric_series(rows, "mean_gold_url_in_top_k")
    synth_share = _metric_series(rows, "mean_seed_share_top_k")
    cosine = _metric_series(rows, "mean_cosine") if rows[0].get("mean_cosine") else []
    f1_baseline = f1[0]

    target = out_dir or csv_path.parent / "figures"
    target.mkdir(parents=True, exist_ok=True)

    fig, (ax_main, ax_diag) = plt.subplots(
        2, 1, figsize=(9.2, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
    )
    fig.patch.set_facecolor(PALETTE["bg"])

    ax_main.fill_between(xs, f1_lo, f1_hi, color=PALETTE["primary"], alpha=0.15, zorder=1)
    _plot_drift_series(
        ax_main,
        xs,
        f1,
        color=METRIC_STYLES["mean_token_f1"]["color"],
        label="Val token F1",
        marker="o",
        linewidth=2.6,
        markersize=9,
    )
    if any(r.get("mean_token_f1_when_gold_url") for r in rows):
        _plot_drift_series(
            ax_main,
            xs,
            f1_url,
            color=PALETTE["teal"],
            label="F1 | gold page in top-k",
            marker="s",
            linewidth=2.0,
            markersize=7,
        )
    ax_main.axhline(
        f1_baseline,
        color=PALETTE["baseline"],
        linestyle=(0, (5, 4)),
        linewidth=1.8,
        label=f"F1 baseline ({f1_baseline:.2f})",
        zorder=1,
    )
    ax_main2 = None
    if cosine:
        ax_main2 = ax_main.twinx()
        _plot_drift_series(
            ax_main2,
            xs,
            cosine,
            color=PALETTE["gold"],
            label="Mean cosine",
            marker="D",
            linewidth=2.0,
            markersize=6,
        )
        ax_main2.set_ylabel("Mean cosine", color=PALETTE["gold"])
        _ylim_metric_band(ax_main2, cosine)
        style_axes(ax_main2)
        ax_main2.tick_params(colors=PALETTE["gold"], labelsize=10)
        ax_main2.spines["right"].set_visible(True)
        ax_main2.spines["right"].set_color(PALETTE["gold"])
    ax_main.set_ylabel("Mean token F1")
    ax_main.set_title("Does validation quality drift?", fontsize=13, fontweight="bold", pad=10)
    ax_main.set_ylim(0, min(1.05, max(f1 + f1_hi + [f1_baseline]) + 0.1))
    style_axes(ax_main)
    handles, labels = ax_main.get_legend_handles_labels()
    if ax_main2 is not None:
        handles2, labels2 = ax_main2.get_legend_handles_labels()
        handles += handles2
        labels += labels2
    ax_main.legend(handles, labels, loc="lower right", fontsize=8)

    _plot_drift_series(
        ax_diag,
        xs,
        abstain,
        color=PALETTE["accent"],
        label="Abstain rate",
        marker="v",
        linewidth=2.0,
        markersize=7,
    )
    _plot_drift_series(
        ax_diag,
        xs,
        gold_url,
        color=METRIC_STYLES["mean_gold_url_in_top_k"]["color"],
        label="Gold URL in top-k",
        marker="^",
        linewidth=2.0,
        markersize=7,
    )
    if any(r.get("mean_seed_share_top_k") for r in rows):
        ax_diag2 = ax_diag.twinx()
        _plot_drift_series(
            ax_diag2,
            xs,
            [1.0 - v for v in synth_share],
            color=PALETTE["primary"],
            label="Synthetic share of top-k",
            marker=".",
            linewidth=1.8,
            markersize=6,
        )
        ax_diag2.set_ylabel("Synth share", fontsize=8)
        ax_diag2.set_ylim(0, 1.05)
    ax_diag.set_xlabel("Synthetic documents in the index")
    ax_diag.set_ylabel("Rate")
    ax_diag.set_ylim(0, 1.05)
    _xlim_admits(ax_diag, xs)
    ax_diag.legend(loc="upper left", fontsize=7)
    style_axes(ax_diag)
    footer = f"{len(rows)} checkpoint(s) · shaded band = bootstrap 95% CI on F1"
    if cosine:
        footer += " · cosine uses right axis"
    add_footer(fig, footer)
    fig.subplots_adjust(bottom=0.11, hspace=0.08)

    out = target / "drift.png"
    fig.savefig(out)
    plt.close(fig)

    return out


def _seed_vector_count(experiment_dir: Path) -> int:
    seed_index = experiment_dir / "seed.faiss"
    seed_map = experiment_dir / "seed_id_map.json"
    if not seed_index.exists():
        return 0
    return VectorIndex.load(seed_index, seed_map).size


def _synth_vector_count(experiment_dir: Path) -> int:
    synth_index = experiment_dir / "synth.faiss"
    synth_map = experiment_dir / "synth_id_map.json"
    if not synth_index.exists():
        return 0
    return VectorIndex.load(synth_index, synth_map).size


def _plot_index_composition_bar(ax: plt.Axes, *, seed_n: int, synth_n: int) -> None:
    """Horizontal stacked bar: proportion of seed vs synthetic FAISS vectors."""
    total = seed_n + synth_n
    if total <= 0:
        ax.text(0.5, 0.5, "No index data", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        return

    seed_pct = 100.0 * seed_n / total
    synth_pct = 100.0 * synth_n / total
    y = 0.35
    height = 0.45
    ax.barh(
        y,
        seed_n,
        height=height,
        color=PALETTE["primary"],
        label=f"Seed · {seed_n:,} vectors ({seed_pct:.1f}%)",
    )
    ax.barh(
        y,
        synth_n,
        left=seed_n,
        height=height,
        color=PALETTE["accent"],
        label=f"Synthetic · {synth_n:,} vectors ({synth_pct:.1f}%)",
    )
    ax.set_xlim(0, total)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel("Vectors in retrieval index")
    ax.set_title("Index size: seed vs synthetic", fontsize=11, fontweight="bold")
    if seed_n > 0 and seed_pct >= 8:
        ax.text(
            seed_n / 2,
            y,
            f"{seed_n:,}",
            ha="center",
            va="center",
            fontsize=10,
            color="white",
            fontweight="semibold",
        )
    if synth_n > 0 and synth_pct >= 3:
        ax.text(
            seed_n + synth_n / 2,
            y,
            f"{synth_n:,}",
            ha="center",
            va="center",
            fontsize=10,
            color="white",
            fontweight="semibold",
        )
    ax.legend(loc="upper left", fontsize=8)
    style_axes(ax)


def plot_ingest_figure(
    *,
    drift_csv: Path,
    synthetic_path: Path,
    val_dir: Path,
    out_dir: Path,
    top_k: int = 5,
    admit_f1_rolling_window: int = ADMIT_F1_ROLLING_WINDOW,
    admit_bad_rolling_window: int = ADMIT_BAD_RATE_ROLLING_WINDOW,
) -> Path | None:
    """Three panels: index composition, admit quality, val retrieval."""
    exp_dir = drift_csv.parent
    admits = _train_admit_retrieval(synthetic_path)
    val_pts = _val_checkpoint_summaries(val_dir, top_k=top_k) if val_dir.is_dir() else []
    drift_rows = _load_drift_rows(drift_csv) if drift_csv.exists() else []
    seed_n = _seed_vector_count(exp_dir)
    synth_n = _synth_vector_count(exp_dir)
    if not admits and not val_pts and seed_n <= 0 and synth_n <= 0:
        return None

    apply_paper_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    fig.patch.set_facecolor(PALETTE["bg"])

    _plot_index_composition_bar(axes[0], seed_n=seed_n, synth_n=synth_n)

    admit_legend: tuple[list, list] | None = None

    # Panel 2: per-admit F1 as scatter by outcome; rolling mean for trend
    if admits:
        ax1 = axes[1]
        xs = [a["synthetic_count"] for a in admits]
        f1 = [a["train_f1"] for a in admits]
        rng = np.random.default_rng(42)
        for outcome, color in OUTCOME_COLORS.items():
            pts = [a for a in admits if a["outcome"] == outcome]
            if not pts:
                continue
            y = np.array([p["train_f1"] for p in pts], dtype=float)
            # Zero-quality points pile up at y=0; add tiny deterministic jitter for readability.
            zero_mask = y <= 1e-9
            y[zero_mask] = np.clip(rng.normal(loc=0.02, scale=0.012, size=int(zero_mask.sum())), 0.0, 0.06)
            ax1.scatter(
                [p["synthetic_count"] for p in pts],
                y.tolist(),
                s=28,
                c=color,
                alpha=0.78,
                edgecolors="none",
                label=outcome.capitalize(),
                zorder=2,
            )
        w = _effective_rolling_window(len(f1), admit_f1_rolling_window)
        if w:
            roll = np.convolve(f1, np.ones(w) / w, mode="valid")
            ax1.plot(
                xs[w - 1 :],
                roll,
                color=PALETTE["ink"],
                linewidth=2.2,
                label=f"{w}-admit rolling mean",
                zorder=3,
            )
        bad_flag = np.array([1.0 if a["outcome"] in ("abstain", "wrong") else 0.0 for a in admits], dtype=float)
        ax1b = ax1.twinx()
        w_bad = _effective_rolling_window(len(bad_flag), admit_bad_rolling_window)
        if w_bad:
            bad_roll = np.convolve(bad_flag, np.ones(w_bad) / w_bad, mode="valid")
            ax1b.plot(
                xs[w_bad - 1 :],
                bad_roll * 100.0,
                color=PALETTE["accent"],
                linewidth=1.9,
                linestyle=":",
                label=f"Bad-admit rate ({w_bad})",
                zorder=3,
            )
        ax1b.set_ylim(0, 100)
        ax1b.set_ylabel("Bad admits (%)")
        ax1b.tick_params(colors=PALETTE["muted"], labelsize=9)
        ax1b.spines["right"].set_color(PALETTE["grid"])
        ax1b.spines["top"].set_visible(False)
        ax1b.grid(False)
        ax1.set_title("Train admit quality", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Admit #")
        ax1.set_ylabel("Token F1 at admit time")
        ax1.set_ylim(-0.05, 1.05)
        _xlim_admits(ax1, xs)
        style_axes(ax1)
        lines_l, labels_l = ax1.get_legend_handles_labels()
        lines_r, labels_r = ax1b.get_legend_handles_labels()
        admit_legend = (lines_l + lines_r, labels_l + labels_r)
    else:
        axes[1].text(0.5, 0.5, "No admits yet", ha="center", va="center", transform=axes[1].transAxes)
        axes[1].axis("off")

    # Panel 3: detailed val synthetic retrieval mix
    if val_pts:
        ax2 = axes[2]
        vx = [p["synthetic_count"] for p in val_pts]
        hit_pct = [p["pct_any_synth"] * 100 for p in val_pts]
        slot_pct = [p["mean_synth_share"] * 100 for p in val_pts]
        ax2.plot(
            vx,
            hit_pct,
            color=PALETTE["primary"],
            linewidth=2.4,
            marker="o",
            markersize=6,
            markerfacecolor=PALETTE["card"],
            markeredgewidth=1.6,
            markeredgecolor=PALETTE["primary"],
            label="Questions with any synthetic chunk",
        )
        ax2.plot(
            vx,
            slot_pct,
            color=PALETTE["teal"],
            linewidth=2.1,
            marker="s",
            markersize=5.5,
            markerfacecolor=PALETTE["card"],
            markeredgewidth=1.4,
            markeredgecolor=PALETTE["teal"],
            label=f"Avg share of top-{top_k} slots that are synthetic",
        )
        ax2.set_title("Val synthetic retrieval", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Synthetic admits")
        ax2.set_ylabel("Percent of val questions (%)")
        _ylim_positive(ax2, hit_pct + slot_pct, floor=max(2.0, hit_pct[-1] * 2.5) if hit_pct else 2.0)
        _xlim_admits(ax2, vx)
        ax2.legend(loc="upper left", fontsize=7)
        style_axes(ax2)
    else:
        axes[2].text(
            0.5, 0.5, "No val checkpoints yet", ha="center", va="center", transform=axes[2].transAxes
        )
        axes[2].axis("off")

    total = seed_n + synth_n
    footer = f"index vectors: {seed_n:,} seed + {synth_n:,} synthetic = {total:,} total"
    if total > 0:
        footer += f" ({100 * synth_n / total:.2f}% synthetic)"
    if admits:
        n_bad = sum(1 for a in admits if a["outcome"] in ("abstain", "wrong"))
        footer += f" · {100 * n_bad / len(admits):.0f}% bad admits"
    bottom = 0.30 if admits else 0.18
    fig.subplots_adjust(left=0.07, right=0.98, bottom=bottom, top=0.88, wspace=0.32)
    if admit_legend is not None:
        handles, labels = admit_legend
        pos = axes[1].get_position()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(pos.x0 + pos.width / 2, pos.y0 - 0.1),
            bbox_transform=fig.transFigure,
            ncol=3,
            fontsize=6.5,
            columnspacing=0.9,
            handletextpad=0.4,
            frameon=False,
        )
    add_footer(fig, footer)

    out = out_dir / "ingest.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_experiment_figures(
    *,
    drift_csv: Path,
    synthetic_path: Path,
    val_dir: Path,
    top_k: int = 5,
) -> list[Path]:
    """Write drift.png and ingest.png only."""
    figures_dir = drift_csv.parent / "figures"
    written: list[Path] = [plot_drift_figure(drift_csv, out_dir=figures_dir)]
    ingest = plot_ingest_figure(
        drift_csv=drift_csv,
        synthetic_path=synthetic_path,
        val_dir=val_dir,
        out_dir=figures_dir,
        top_k=top_k,
    )
    if ingest is not None:
        written.append(ingest)
    return written


def plot_experiment_from_run(
    experiment_dir: Path,
    settings: Settings,
) -> list[Path]:
    run_dir = Path(experiment_dir)
    return plot_experiment_figures(
        drift_csv=run_dir / "drift.csv",
        synthetic_path=run_dir / "synthetic.jsonl",
        val_dir=run_dir / "val",
        top_k=settings.top_k,
    )
