"""Slide-ready figures for your experiment results.

Every function takes a DataFrame whose rows come from experiment.misreport_row (truthful and
lying best/worst payoffs, truth_regime) plus your own columns, which you name in the arguments
(group=..., by=..., column=...). The comparisons (weak, robust, ...) are computed here.
"""
from pathlib import Path

import matplotlib
import matplotlib.patches
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .experiment import add_comparisons, wilson

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # ordered values, light -> dark
MARKERS = ["o", "s", "^", "D"]  # second cue so overlapping lines stay distinguishable
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
FLAGS = (("weak", "Weak: best lie beats worst truth"), ("robust", "Robust: worst lie beats best truth"))

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.labelcolor": MUTED,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.bbox": "tight",
})


def _headline(fig, title, takeaway):
    fig.subplots_adjust(top=0.78)
    fig.text(0.01, 0.98, title, fontsize=19, fontweight="bold", va="top")
    fig.text(0.01, 0.895, takeaway, color=MUTED, fontsize=13, va="top")


def _save(fig, path, title, takeaway):
    _headline(fig, title, takeaway)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _rate(rows, flag):
    """(rate, ci_low, ci_high) in % over the markets that have an equilibrium."""
    ok = rows[rows.has_eq]
    k, n = (int(ok[flag].sum()) if flag in ok else 0), len(ok)
    if n == 0:
        return np.nan, np.nan, np.nan   # drawn as a gap, not as 0%
    lo, hi = wilson(k, n)
    return 100 * k / n, 100 * lo, 100 * hi


def _groups(df, group, palette=SERIES):
    groups = [(None, df)] if group is None else [(name, df[df[group] == name]) for name in dict.fromkeys(df[group])]
    if len(groups) > len(palette):
        raise ValueError(f"{len(groups)} groups but {len(palette)} colours: filter the data or make one figure per group")
    return groups


def violation_rates(df, path, title, takeaway, by, group=None, xlabel=None, palette=SERIES):
    """Weak and robust violation rates for each value of `by` (a column with few values), one bar per `group`."""
    df = add_comparisons(df)
    groups = _groups(df, group, palette)
    xs = sorted(df[by].unique())
    width = 0.8 / len(groups)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (flag, label) in zip(axes, FLAGS):
        for j, (name, rows) in enumerate(groups):
            rates = [_rate(rows[rows[by] == x], flag) for x in xs]
            pos = np.arange(len(xs)) + (j - (len(groups) - 1) / 2) * width
            mid = [r[0] for r in rates]
            err = [[max(0, r[0] - r[1]) for r in rates], [max(0, r[2] - r[0]) for r in rates]]
            ax.bar(pos, mid, width * 0.92, color=palette[j], label=name, zorder=2)
            ax.errorbar(pos, mid, yerr=err, fmt="none", ecolor=MUTED, elinewidth=1, capsize=3, zorder=3)
            for p, (m, _, hi) in zip(pos, rates):
                if np.isnan(m):
                    continue
                ax.text(p, hi + 1.5, f"{m:.0f}%", ha="center", va="bottom", fontsize=10)
        ax.set_xticks(np.arange(len(xs)), [_tick(x) for x in xs])
        ax.set_xlabel(xlabel or by)
        ax.set_title(label, loc="left", fontsize=13)
        ax.set_ylim(0, 110)
        ax.yaxis.grid(True, color=GRID, zorder=0)
    axes[0].set_ylabel("markets where lying pays (%)")
    if group is not None:
        axes[1].legend(loc="upper right", fontsize=11, title=group)
    _save(fig, path, title, takeaway)


def rate_vs(df, column, path, title, takeaway, bins=6, group=None, xlabel=None, palette=SERIES):
    """Weak and robust violation rates against a continuous column (e.g. budget tightness), in equal-width bins."""
    df = add_comparisons(df)
    low, high = df[column].min(), df[column].max()
    if low == high:
        raise ValueError(f"column {column!r} is constant ({low}); use violation_rates for few distinct values")
    edges = np.linspace(low, high, bins + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    groups = _groups(df, group, palette)
    nudge = 0.06 * (edges[1] - edges[0])   # equal lines (e.g. two at 0%) would otherwise hide each other
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (flag, label) in zip(axes, FLAGS):
        for j, (name, rows) in enumerate(groups):
            binned = pd.cut(rows[column], edges, include_lowest=True, labels=False)
            rates = np.array([_rate(rows[binned == b], flag) for b in range(bins)])
            x = centres + (j - (len(groups) - 1) / 2) * nudge
            ax.fill_between(x, rates[:, 1], rates[:, 2], color=palette[j], alpha=0.15, lw=0)
            ax.plot(x, rates[:, 0], color=palette[j], lw=2, marker=MARKERS[j], ms=6, label=name)
        ax.set_xlabel(xlabel or column)
        ax.set_title(label, loc="left", fontsize=13)
        ax.set_ylim(0, 105)
        ax.yaxis.grid(True, color=GRID, zorder=0)
    axes[0].set_ylabel("markets where lying pays (%)")
    if group is not None:
        axes[1].legend(loc="upper left", fontsize=11, title=group)
    _save(fig, path, title, takeaway)


def gain_sizes(df, path, title, takeaway, group=None, palette=SERIES, comparison="weak"):
    """How much lying gains in each market where it pays, for one comparison (strip + median, log scale).

    comparison: "weak", "best_vs_best", "worst_vs_worst" or "robust".
    """
    df = add_comparisons(df)
    groups = _groups(df, group, palette)
    fig, ax = plt.subplots(figsize=(11, 1.5 + 1.2 * len(groups)))
    rng = np.random.default_rng(0)
    for j, (name, rows) in enumerate(groups):
        gains = rows[rows[comparison]][f"{comparison}_gain_pct"].astype(float)
        gains = gains[gains > 0]
        if gains.empty:
            ax.text(0.5, j, "no profitable lie found", va="center", color=MUTED, transform=ax.get_yaxis_transform())
            continue
        ax.scatter(gains, j + rng.uniform(-0.18, 0.18, len(gains)), s=22, color=palette[j],
                   alpha=0.7, edgecolor="white", linewidth=0.6, zorder=2)
        med = gains.median()
        ax.plot([med, med], [j - 0.3, j + 0.3], color=TEXT, lw=2, zorder=3)
        ax.text(med, j + 0.36, f"median {med:.2g}%", ha="center", fontsize=10)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}%"))
    ax.set_yticks(range(len(groups)), [str(name) if name is not None else "" for name, _ in groups])
    ax.set_ylim(-0.6, len(groups) - 0.3)
    ax.set_xlabel(f"gain from lying, {comparison.replace('_', ' ')} (% of advertiser's total value)")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    _save(fig, path, title, takeaway)


def _tick(value):
    return f"{value:g}" if isinstance(value, (int, float, np.number)) else str(value)


def _regime_label(row):
    if not row.has_eq:
        return "no equilibrium"
    return "equilibria disagree" if "/" in str(row.truth_regime) else row.truth_regime


def rates_by_regime(df, path, title, takeaway, group=None, palette=SERIES):
    """Weak violation rate split by which constraint binds in the truthful equilibrium (two-advertiser rows)."""
    df = add_comparisons(df)
    df = df.assign(regime=[_regime_label(r) for r in df.itertuples()])
    df = df[df.has_eq]
    regimes = list(df.groupby("regime").size().sort_values(ascending=False).index)
    groups = _groups(df, group, palette)
    width = 0.8 / len(groups)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for j, (name, rows) in enumerate(groups):
        pos = np.arange(len(regimes)) + (j - (len(groups) - 1) / 2) * width
        for p, regime in zip(pos, regimes):
            subset = rows[rows.regime == regime]
            if subset.empty:
                continue
            rate = _rate(subset, "weak")[0]
            ax.bar(p, rate, width * 0.92, color=palette[j], zorder=2)
            ax.text(p, rate + 2, f"{rate:.0f}%\nn={len(subset)}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(regimes)), regimes)
    ax.set_xlim(-0.5, len(regimes) - 0.5)
    ax.set_ylim(0, 115)
    ax.set_ylabel("weak violations (%)")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    if group is not None:
        handles = [matplotlib.patches.Patch(color=palette[j], label=name) for j, (name, _) in enumerate(groups)]
        ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=len(groups), title=group)
    _save(fig, path, title, takeaway)


def regime_map(cells, path, title, takeaway, x, y, xlabel=None, ylabel=None, comparison="weak"):
    """For a grid of (x, y) parameter values: which constraint binds (left) and the gain from lying (right).

    Two-advertiser rows only (needs truth_regime). comparison picks which gain is shown.
    """
    cells = add_comparisons(cells)
    colors = {"budget": SERIES[0], "tcpa": SERIES[1], "budget+tcpa": SERIES[2], "unconstrained": "#d9d9d9",
              "equilibria disagree": "#7a7a7a", "no equilibrium": "#ffffff"}
    cells = cells.assign(regime=[_regime_label(r) for r in cells.itertuples()])
    xs, ys = sorted(cells[x].unique()), sorted(cells[y].unique())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))

    for _, c in cells.iterrows():
        axes[0].add_patch(plt.Rectangle((xs.index(c[x]) - 0.5, ys.index(c[y]) - 0.5), 1, 1,
                                        facecolor=colors.get(c.regime, "#9c9c9c"), edgecolor="white", lw=1.5))
    shown = [r for r in colors if r in set(cells.regime)]
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=colors[r], edgecolor=MUTED, lw=0.5) for r in shown]
    axes[0].legend(handles, shown, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=10)
    axes[0].set_title("Which constraint binds (truthful)", loc="left", fontsize=13)

    grid = cells.pivot(index=y, columns=x, values=f"{comparison}_gain_pct").clip(lower=0).values
    image = axes[1].imshow(grid, origin="lower", cmap="Blues", aspect="auto", vmin=0)
    fig.colorbar(image, ax=axes[1], label="best gain from lying (%)", fraction=0.046)
    axes[1].set_title("How much lying pays", loc="left", fontsize=13)

    step = max(1, len(xs) // 6), max(1, len(ys) // 6)
    for ax in axes:
        ax.set_xlim(-0.5, len(xs) - 0.5)
        ax.set_ylim(-0.5, len(ys) - 0.5)
        ax.set_xticks(range(0, len(xs), step[0]), [f"{v:.2g}" for v in xs[::step[0]]])
        ax.set_yticks(range(0, len(ys), step[1]), [f"{v:.2g}" for v in ys[::step[1]]])
        ax.set_xlabel(xlabel or x)
        ax.set_ylabel(ylabel or y)
        ax.spines[:].set_visible(False)
    fig.subplots_adjust(wspace=0.35, bottom=0.25)
    _save(fig, path, title, takeaway)


def save_table(summary, path):
    """Markdown table (no extra dependency) next to a CSV of the same data."""
    fmt = lambda v: f"{v:.1f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, summary.columns)) + " |", "|" + "---|" * len(summary.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in summary.itertuples(index=False)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary.to_csv(Path(path).with_suffix(".csv"), index=False)
