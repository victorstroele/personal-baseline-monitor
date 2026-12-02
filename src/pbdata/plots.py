"""Matplotlib helpers for the experiment figures (PNG, English labels, decimal points).

Categorical colours are the validated default palette of the dataviz guide, always assigned in the same
order; lines with more than three series also get distinct markers so identity is never colour alone.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "font.size": 8.5, "font.family": "DejaVu Sans",
        "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "axes.titlesize": 9, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "legend.frameon": False, "legend.fontsize": 7.5, "lines.linewidth": 1.6, "axes.formatter.use_locale": False,
    })


def color(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def boxplot(ax, data, labels, colour=PALETTE[0], points=True, rotate=0, widths=0.6):
    """Boxplots (one per entry of ``data``) with the individual units as jittered points."""
    clean = [np.asarray(d, dtype=float)[np.isfinite(np.asarray(d, dtype=float))] for d in data]
    pos = np.arange(1, len(clean) + 1)
    keep = [i for i, d in enumerate(clean) if len(d)]
    if keep:
        bp = ax.boxplot([clean[i] for i in keep], positions=pos[keep], widths=widths, patch_artist=True,
                        showfliers=not points, medianprops={"color": TEXT, "linewidth": 1.4},
                        whiskerprops={"color": TEXT_2, "linewidth": 0.9}, capprops={"color": TEXT_2, "linewidth": 0.9},
                        boxprops={"edgecolor": TEXT_2, "linewidth": 0.9},
                        flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": TEXT_2,
                                    "markeredgecolor": "none", "alpha": 0.6})
        for patch in bp["boxes"]:
            patch.set_facecolor(colour)
            patch.set_alpha(0.35)
        if points:
            rng = np.random.default_rng(0)
            for i in keep:
                jit = rng.uniform(-widths / 4, widths / 4, size=len(clean[i]))
                ax.scatter(pos[i] + jit, clean[i], s=7, color=colour, alpha=0.75, linewidths=0, zorder=3)
    ax.set_xticks(pos)
    ax.set_xticklabels(labels, rotation=rotate, ha="right" if rotate else "center")
    ax.set_xlim(0.4, len(clean) + 0.6)
    return ax


def line_ci(ax, x, y, lo=None, hi=None, i=0, label=None, marker=True):
    x = np.asarray(x, dtype=float)
    ax.plot(x, y, color=color(i), label=label, marker=MARKERS[i % len(MARKERS)] if marker else None,
            markersize=4.5, markeredgecolor="white", markeredgewidth=0.6)
    if lo is not None and hi is not None:
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        ok = np.isfinite(lo) & np.isfinite(hi)
        if ok.any():
            ax.fill_between(x[ok], lo[ok], hi[ok], color=color(i), alpha=0.15, linewidth=0)


def errorbar(ax, x, y, lo, hi, i=0, label=None, horizontal=False):
    y = np.asarray(y, dtype=float)
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    err = np.vstack([np.where(np.isfinite(lo), y - lo, 0), np.where(np.isfinite(hi), hi - y, 0)])
    kw = dict(fmt=MARKERS[i % len(MARKERS)], color=color(i), ecolor=color(i), elinewidth=1.0, capsize=2,
              markersize=4.5, markeredgecolor="white", markeredgewidth=0.6, label=label)
    if horizontal:
        ax.errorbar(y, x, xerr=err, **kw)
    else:
        ax.errorbar(x, y, yerr=err, **kw)


def save(fig, path, rect=None) -> str:
    fig.tight_layout(rect=rect) if rect else fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return str(path)


def label_of(dataset: str, indicator: str) -> str:
    return f"{dataset} / {indicator}"
