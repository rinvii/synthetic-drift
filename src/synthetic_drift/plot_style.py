"""Publication-style matplotlib theme (SSD / poster-inspired)."""

from __future__ import annotations

from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

# Palette aligned with repo poster scripts + SSD paper (blue/orange accents).
PALETTE = {
    "bg": "#FBFAFD",
    "card": "#FFFFFF",
    "ink": "#2F2840",
    "muted": "#6B6578",
    "grid": "#E4E0EB",
    "primary": "#3565B3",
    "accent": "#E87722",
    "teal": "#178A7B",
    "gold": "#C98B0E",
    "positive": "#2C8C69",
    "negative": "#A63D40",
    "baseline": "#9B93A8",
}

METRIC_STYLES: dict[str, dict[str, Any]] = {
    "mean_token_f1": {
        "label": "Token F1",
        "color": PALETTE["primary"],
        "ylabel": "Mean token F1",
    },
    "mean_exact_match": {
        "label": "Exact match",
        "color": PALETTE["accent"],
        "ylabel": "Mean exact match",
    },
    "mean_cosine": {
        "label": "Cosine",
        "color": PALETTE["teal"],
        "ylabel": "Mean cosine",
    },
    "mean_gold_in_pred": {
        "label": "Gold in pred",
        "color": PALETTE["gold"],
        "ylabel": "Mean gold-in-pred",
    },
    "mean_gold_url_in_top_k": {
        "label": "Gold URL @k",
        "color": "#6B4C9A",
        "ylabel": "Mean gold URL in top-k",
    },
}


def apply_paper_style() -> None:
    """Global rcParams for clean, paper-like figures."""
    mpl.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["card"],
            "axes.edgecolor": PALETTE["muted"],
            "axes.labelcolor": PALETTE["ink"],
            "axes.titlecolor": PALETTE["ink"],
            "text.color": PALETTE["ink"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Helvetica Neue",
                "Helvetica",
                "Arial",
                "DejaVu Sans",
            ],
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "semibold",
            "axes.labelsize": 11,
            "axes.labelweight": "medium",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.8,
            "grid.alpha": 0.85,
            "legend.frameon": False,
            "legend.fontsize": 10,
            "lines.linewidth": 2.4,
            "lines.markersize": 7,
            "figure.dpi": 120,
            "savefig.dpi": 220,
            "savefig.facecolor": PALETTE["bg"],
            "savefig.bbox": "tight",
        }
    )


def style_axes(ax: plt.Axes, *, hide_top_right: bool = True) -> None:
    ax.set_facecolor(PALETTE["card"])
    ax.tick_params(colors=PALETTE["muted"], labelsize=10)
    if hide_top_right:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(PALETTE["grid"])
        ax.spines["bottom"].set_color(PALETTE["grid"])


def add_baseline_line(
    ax: plt.Axes,
    y0: float,
    *,
    label: str = "Baseline",
) -> None:
    ax.axhline(
        y0,
        color=PALETTE["baseline"],
        linestyle=(0, (4, 4)),
        linewidth=1.6,
        zorder=1,
        label=label,
    )


def add_delta_annotation(
    ax: plt.Axes,
    x: float,
    y: float,
    y0: float,
    *,
    metric_label: str = "F1",
) -> None:
    delta = y - y0
    sign = "+" if delta >= 0 else ""
    color = PALETTE["positive"] if delta >= 0 else PALETTE["negative"]
    ax.annotate(
        f"{sign}{delta:.3f} {metric_label}",
        xy=(x, y),
        xytext=(10, 14 if delta >= 0 else -18),
        textcoords="offset points",
        fontsize=10,
        fontweight="semibold",
        color=color,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": PALETTE["card"],
            "edgecolor": color,
            "linewidth": 1.0,
            "alpha": 0.95,
        },
        arrowprops={
            "arrowstyle": "-",
            "color": color,
            "lw": 1.0,
        },
    )


def plot_series(
    ax: plt.Axes,
    xs: list[int],
    ys: list[float],
    *,
    metric_key: str,
    baseline_y: float | None = None,
    show_baseline: bool = True,
    show_delta: bool = True,
    zorder: int = 3,
) -> None:
    style = METRIC_STYLES.get(metric_key, {})
    color = style.get("color", PALETTE["primary"])
    label = style.get("label", metric_key)

    if baseline_y is not None and show_baseline:
        add_baseline_line(ax, baseline_y)

    ax.plot(
        xs,
        ys,
        color=color,
        marker="o",
        markerfacecolor=PALETTE["card"],
        markeredgecolor=color,
        markeredgewidth=2.0,
        zorder=zorder,
        label=label,
    )

    if len(xs) >= 2 and baseline_y is not None:
        ax.fill_between(
            xs,
            baseline_y,
            ys,
            color=color,
            alpha=0.12,
            zorder=2,
        )

    if show_delta and baseline_y is not None and len(xs) >= 1:
        add_delta_annotation(ax, xs[-1], ys[-1], baseline_y, metric_label=label)

    ax.set_ylabel(style.get("ylabel", metric_key))
    style_axes(ax)


def add_footer(fig: Figure, text: str) -> None:
    fig.text(
        0.5,
        0.02,
        text,
        ha="center",
        va="bottom",
        fontsize=9,
        color=PALETTE["muted"],
    )
