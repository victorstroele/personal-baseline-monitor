"""Figures 1 to 9 of the article (personal-baseline monitor).

Reads the CSVs in results/ and the calibration table in src/pbdetect/ (figure 1a reads
results/calibration/null_rate_by_history_bins.csv, no simulation here) and writes nine PNG files at
300 dpi to figures/ (figures 7 to 9 from results/e7_welltory and results/e7_butppg, BUT PPG with the
2 s edge as the main configuration).

Run from the repository root:  python3 scripts/make_figures.py
Each build_* function returns the matplotlib figure, so the figures can also be checked interactively.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.stats import norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "figures"
sys.path.insert(0, str(ROOT / "src"))

CM = 1 / 2.54
FULL_W = 17 * CM  # 6.69 in
DPI = 300

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlelocation": "left",
    "axes.titleweight": "normal",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.3,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

# Okabe-Ito colours (colour-vision safe)
OI = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#666666"}

SOURCES = [
    ("lifesnaps", "resting_hr_bpm", "LifeSnaps, resting HR (night)"),
    ("lifesnaps", "rmssd_median_ms", "LifeSnaps, RMSSD (night, 5 min)"),
    ("lifesnaps", "rmssd_daily_ms", "LifeSnaps, RMSSD (night, vendor)"),
    ("baigutanova", "hr_low_daytime_bpm", "Baigutanova, low HR (day)"),
    ("baigutanova", "rmssd_median_ms", "Baigutanova, RMSSD (day)"),
    ("subject_a", "resting_hr_bpm", "Subject A, resting HR"),
    ("subject_b", "resting_hr_bpm", "Subject B, resting HR"),
    ("subject_b", "rmssd_median_ms", "Subject B, RMSSD"),
]
UNIT = {"resting_hr_bpm": "bpm", "hr_low_daytime_bpm": "bpm", "rmssd_median_ms": "ms", "rmssd_daily_ms": "ms"}

HORIZ = ({"orientation": "horizontal"} if tuple(int(t) for t in matplotlib.__version__.split(".")[:2]) >= (3, 10)
         else {"vert": False})
NOMINAL_RATE30 = 30 * 2 * (1 - norm.cdf(3.0))  # 0.081 alerts per 30 periods


def panel_letter(ax, letter, dx=-0.10, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=DPI)
    plt.close(fig)


def grouped_hboxes(ax, data, groups, methods, colors, width=0.8, single_n=1, points=False, seed=0):
    """Horizontal grouped boxplots. data[(group, method)] -> 1D array. Groups top to bottom.
    A group-method cell with a single value is drawn as a diamond (one person or one series)."""
    k = len(methods)
    w = width / k
    ypos = {}
    rng = np.random.default_rng(seed)
    for gi, g in enumerate(groups):
        y0 = len(groups) - 1 - gi
        for mi, m in enumerate(methods):
            y = y0 + (k - 1 - mi - (k - 1) / 2) * w
            ypos[(g, m)] = y
            v = np.asarray(data.get((g, m), []), dtype=float)
            v = v[np.isfinite(v)]
            if len(v) == 0:
                ax.text(0, y, " n.d.", va="center", fontsize=7)
                continue
            if len(v) <= single_n:
                ax.plot(v, [y] * len(v), marker="D", ms=4.5, color=colors[mi], mec="black", mew=0.5,
                        ls="none", zorder=4)
                continue
            bp = ax.boxplot(v, positions=[y], **HORIZ, widths=w * 0.85, patch_artist=True,
                            showfliers=not points, manage_ticks=False,
                            flierprops=dict(marker="o", ms=2.2, mfc=colors[mi], mec="none", alpha=0.7),
                            medianprops=dict(color="black", lw=1.0),
                            whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8),
                            boxprops=dict(lw=0.6))
            bp["boxes"][0].set_facecolor(colors[mi])
            bp["boxes"][0].set_alpha(0.9)
            if points:
                ax.plot(v, y + rng.uniform(-w * 0.32, w * 0.32, len(v)), "o", ms=1.6, color="black", alpha=0.35,
                        mew=0, zorder=3)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(list(reversed(groups)))
    ax.set_ylim(-0.6, len(groups) - 0.4)
    return ypos


# ---------------------------------------------------------------------------------------------------------
# Figure 1. Null false-alert rate of the point rule against history size, and the calibration table
# ---------------------------------------------------------------------------------------------------------
HIST_BINS = [(7, 9), (10, 13), (14, 20), (21, 27), (28, 34), (35, 44), (45, 59), (60, 60)]


def load_null_rate():
    """Point-rule false alerts on i.i.d. N(0, 1) by history size bin, from results/calibration (written by
    scripts/validate_calibration.py, part 3: 100,000 series of 200 periods per rule, window 60, seed 20261211)."""
    d = pd.read_csv(RES / "calibration/null_rate_by_history_bins.csv")
    return pd.DataFrame(dict(cal=d.rule.eq("calibrated_nominal3"), lo=d.h_low, hi=d.h_high, n_scores=d.n_scores,
                             n_alerts=d.n_flags, rate30=d.per_30, lo30=d.per_30_ci_low, hi30=d.per_30_ci_high))


def build_fig_null_rate(sim=None):
    if sim is None:
        sim = load_null_rate()
    tab = json.loads((ROOT / "src/pbdetect/tau_calibration.json").read_text())
    hs = np.arange(tab["h_min"], tab["h_max"] + 1)

    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W, 2.5), gridspec_kw=dict(wspace=0.32))
    for cal, col, mk, lab in [(False, OI["vermillion"], "o", "Fixed threshold (3)"),
                              (True, OI["blue"], "s", "Calibrated (nominal 3)")]:
        g = sim[sim.cal == cal].sort_values("lo")
        x = (g.lo + g.hi) / 2
        a.errorbar(x, g.rate30, xerr=[x - g.lo, g.hi - x], yerr=[g.rate30 - g.lo30, g.hi30 - g.rate30],
                   fmt=mk + "-", color=col, ms=4, lw=1.2, capsize=0, elinewidth=0.7, label=lab)
    a.axhline(NOMINAL_RATE30, color=OI["grey"], ls=":", lw=1.0)
    a.text(62, NOMINAL_RATE30 * 0.88, "nominal 0.081", ha="right", va="top", fontsize=8, color=OI["grey"])
    a.set_yscale("log")
    a.set_ylim(0.02, 10)
    a.set_yticks([0.03, 0.1, 0.3, 1, 3, 10])
    a.set_yticklabels(["0.03", "0.1", "0.3", "1", "3", "10"])
    a.set_xticks([7, 14, 21, 28, 35, 45, 60])
    a.set_xlim(5, 63)
    a.set_xlabel("Values in the baseline history")
    a.set_ylabel("False alarms per 30 periods")
    a.legend(loc="upper right", handlelength=2.2)
    panel_letter(a, "a", dx=-0.13)

    ramp = plt.cm.viridis(np.linspace(0.0, 0.85, len(tab["nominal_taus"])))
    for t, col in zip(tab["nominal_taus"], ramp):
        b.plot(hs, tab["tau"][str(t)], color=col, lw=1.4)
        b.text(hs[0] - 0.8, tab["tau"][str(t)][0], f"{t:g}", va="center", ha="right", fontsize=8, color=col)
    b.text(hs[0] + 2.5, tab["tau"]["4.0"][0], "nominal tau", va="center", ha="left", fontsize=8,
           color=OI["grey"])
    b.set_yscale("log")
    b.set_yticks([2, 3, 5, 10, 20, 40])
    b.set_yticklabels(["2", "3", "5", "10", "20", "40"])
    b.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.set_xlim(0, 62)
    b.set_xticks([7, 14, 21, 28, 35, 45, 60])
    b.set_xlabel("Values in the baseline history")
    b.set_ylabel("Calibrated threshold on |z|")
    panel_letter(b, "b", dx=-0.13)
    return fig


# ---------------------------------------------------------------------------------------------------------
# Figure 2. Within-person variability and lag-1 autocorrelation
# ---------------------------------------------------------------------------------------------------------
def build_fig_variability():
    e1 = pd.read_csv(RES / "e1/e1_per_person.csv")
    dg = pd.read_csv(RES / "diagnostic/diag_per_series.csv")
    labels = [s[2] for s in SOURCES]
    d1 = {(lab, "x"): 100 * e1[(e1.dataset == ds) & (e1.indicator == ind)].within_cv.to_numpy()
          for ds, ind, lab in SOURCES}
    d2 = {(lab, "x"): dg[(dg.dataset == ds) & (dg.indicator == ind)].lag1.to_numpy() for ds, ind, lab in SOURCES}
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W - 0.95, 2.7), sharey=True, gridspec_kw=dict(wspace=0.08))
    grouped_hboxes(a, d1, labels, ["x"], [OI["sky"]], width=0.6)
    grouped_hboxes(b, d2, labels, ["x"], [OI["orange"]], width=0.6)
    a.set_xlabel("Within-person CV (%)")
    a.set_xlim(left=0)
    b.set_xlabel("Lag-1 autocorrelation")
    b.axvline(0, color=OI["grey"], lw=0.6, ls=":")
    b.margins(x=0.04)
    b.tick_params(axis="y", length=0)
    panel_letter(a, "a", dx=-0.02)
    panel_letter(b, "b", dx=-0.02)
    return fig


# ---------------------------------------------------------------------------------------------------------
# Figure 3. False alarms on series with no inserted deviation
# ---------------------------------------------------------------------------------------------------------
FA_METHODS = [("personal_w30_cusum", "Fixed threshold", OI["vermillion"]),
              ("personal_w30_cusum_cal", "Calibrated", OI["sky"]),
              ("personal_w30_cusum_cal_pw", "Calibrated + AR(1)", OI["blue"])]


def build_fig_false_alarms():
    f = pd.read_csv(RES / "e2/e2_false_alerts_clean.csv")
    f = f[(f.threshold_kind == "tau") & (f.threshold == 3.0)]
    labels = [s[2] for s in SOURCES]
    data = {}
    for ds, ind, lab in SOURCES:
        for m, _, _ in FA_METHODS:
            data[(lab, m)] = f[(f.dataset == ds) & (f.indicator == ind) & (f.method == m)].fa30_clean.to_numpy()
    fig, ax = plt.subplots(figsize=(FULL_W - 1.55, 3.9))
    grouped_hboxes(ax, data, labels, [m for m, _, _ in FA_METHODS], [c for _, _, c in FA_METHODS], width=0.84,
                   points=True, seed=3)
    ax.axvline(1.0, color="black", lw=0.9, ls="--")
    ax.set_xscale("symlog", linthresh=1, linscale=0.8)
    ax.set_xlim(-0.05, 25)
    ax.set_xticks([0, 0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0", "0.5", "1", "2", "5", "10", "20"])
    ax.set_xlabel("False alarms per 30 periods (original series, nominal tau 3)")
    handles = [Patch(facecolor=c, edgecolor="black", lw=0.5, label=l) for _, l, c in FA_METHODS]
    handles += [Line2D([], [], marker="D", ls="none", mfc="white", mec="black", ms=4.5, label="One series"),
                Line2D([], [], color="black", ls="--", lw=0.9, label="Budget, 1 per 30")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, handlelength=1.6,
              columnspacing=1.2)
    return fig


# ---------------------------------------------------------------------------------------------------------
# Figure 4. Detection rate against inserted magnitude
# ---------------------------------------------------------------------------------------------------------
DET_METHODS = [("personal_w30_cusum_cal_pw", "Rolling, calibrated + AR(1)", OI["blue"], "-", "o"),
               ("cumulative_baseline_cal", "Cumulative, calibrated", OI["orange"], "-", "s"),
               ("fixed_baseline_cal", "Fixed, calibrated", OI["green"], "-", "^"),
               ("personal_w30_cusum", "Rolling, fixed threshold", OI["vermillion"], "--", "v")]
DET_PANELS = [("lifesnaps", "resting_hr_bpm"), ("lifesnaps", "rmssd_median_ms"),
              ("baigutanova", "rmssd_median_ms"), ("subject_b", "resting_hr_bpm"),
              ("subject_b", "rmssd_median_ms")]
LAB = {(ds, ind): lab for ds, ind, lab in SOURCES}


def build_fig_detection():
    s = pd.read_csv(RES / "e2/e2_summary.csv")
    s = s[(s.threshold_kind == "tau") & (s.threshold == 3.0) & (s.duration == 3)]
    fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 4.3), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.10, hspace=0.45))
    letters = "abcde"
    for i, (ds, ind) in enumerate(DET_PANELS):
        ax = axes.flat[i]
        ns = []
        missing = []
        for m, lab, col, ls, mk in DET_METHODS:
            g = s[(s.dataset == ds) & (s.indicator == ind) & (s.method == m)].sort_values("magnitude")
            if g.empty or g.detection_rate_mean.isna().all():
                missing.append(lab)
                continue
            ax.plot(g.magnitude, g.detection_rate_mean, ls=ls, marker=mk, ms=3.2, color=col, lw=1.2, label=lab)
            if g.detection_rate_ci_low.notna().any():
                ax.fill_between(g.magnitude, g.detection_rate_ci_low, g.detection_rate_ci_high, color=col,
                                alpha=0.15, lw=0)
            ns.append(int(g.n_people_detection_rate.iloc[0]))
        dsn, indn = LAB[(ds, ind)].split(", ", 1)
        ax.set_title(r"$\bf{" + letters[i] + "}$  " + dsn + "\n     " + indn, fontsize=8, loc="left")
        nlab = f"n = {max(ns)}" if max(ns) > 1 else "one series"
        ax.text(6.2, 0.03, nlab, ha="right", va="bottom", fontsize=8, color=OI["grey"])
        if missing:
            ax.text(0.35, 0.97, "\n".join(f"{l}: n.d." for l in missing), ha="left", va="top", fontsize=7,
                    color=OI["grey"])
        ax.set_ylim(0, 1.02)
        ax.set_xticks([1, 2, 3, 4, 5, 6])
        ax.set_xlim(0.2, 6.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("Detection rate")
    for ax in axes[1, :]:
        ax.set_xlabel("Inserted deviation (robust SD)")
    axes[0, 2].tick_params(labelbottom=True)
    leg = axes.flat[5]
    leg.axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    leg.legend(h, l, loc="center left", bbox_to_anchor=(0.02, 0.5), handlelength=2.6)
    return fig


# ---------------------------------------------------------------------------------------------------------
# Figure 5. Detection and false alarms against available history (LifeSnaps)
# ---------------------------------------------------------------------------------------------------------
HIST_METHODS = [("personal_w30_cusum_cal_pw", "Rolling, calibrated + AR(1)", OI["blue"], "-", "o"),
                ("cumulative_baseline_cal", "Cumulative, calibrated", OI["orange"], "-", "s"),
                ("personal_w30_cusum", "Rolling, fixed threshold", OI["vermillion"], "--", "v")]


def build_fig_history():
    det = pd.read_csv(RES / "e3/e3_detection_summary.csv")
    det = det[(det.magnitude == 4) & (det.duration == 3) & (det.dataset == "lifesnaps")]
    fa = pd.read_csv(RES / "e3/e3_false_alerts_summary.csv")
    fa = fa[fa.dataset == "lifesnaps"]
    inds = ["resting_hr_bpm", "rmssd_median_ms"]
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 4.0), sharex=True, sharey="row",
                             gridspec_kw=dict(wspace=0.08, hspace=0.22))
    offs = {m: o for (m, *_), o in zip(HIST_METHODS, (-0.8, 0.0, 0.8))}
    for j, ind in enumerate(inds):
        for m, lab, col, ls, mk in HIST_METHODS:
            g = det[(det.indicator == ind) & (det.method == m)].sort_values("history")
            x = g.history + offs[m]
            axes[0, j].errorbar(x, g.detection_rate_mean,
                                yerr=[g.detection_rate_mean - g.detection_rate_ci_low,
                                      g.detection_rate_ci_high - g.detection_rate_mean],
                                fmt=mk, ls=ls, color=col, ms=3.5, lw=1.2, capsize=1.5, elinewidth=0.7, label=lab)
            g = fa[(fa.indicator == ind) & (fa.method == m)].sort_values("history_from")
            x = g.history_from + offs[m]
            axes[1, j].errorbar(x, g.fa30_mean, yerr=[g.fa30_mean - g.fa30_ci_low, g.fa30_ci_high - g.fa30_mean],
                                fmt=mk, ls=ls, color=col, ms=3.5, lw=1.2, capsize=1.5, elinewidth=0.7)
        axes[0, j].set_title(LAB[("lifesnaps", ind)], fontsize=8, loc="left", x=0.07)
        axes[1, j].axhline(1.0, color="black", lw=0.8, ls=":")
    axes[0, 0].set_ylabel("Detection rate\n(4 robust SD, 3 periods)")
    axes[1, 0].set_ylabel("False alarms per 30 periods")
    axes[0, 0].set_ylim(0, 1.0)
    axes[1, 0].set_ylim(-0.2, 8.2)
    axes[1, 0].set_yticks([0, 2, 4, 6, 8])
    for ax in axes[1, :]:
        ax.set_xlabel("Values in the baseline history")
        ax.set_xticks([7, 14, 21, 28, 35, 45, 60])
    axes[0, 0].legend(loc="lower right", handlelength=2.6)
    for ax, l in zip(axes.flat, "abcd"):
        ax.text(0.0, 1.03, l, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
    return fig


# ---------------------------------------------------------------------------------------------------------
# Figure 6. Long-term alert load and re-anchoring after a simulated step (subject B)
# ---------------------------------------------------------------------------------------------------------
LT_METHODS = [("personal_w30_cusum", "Fixed threshold", OI["vermillion"]),
              ("personal_w30_cusum_cal", "Calibrated", OI["sky"]),
              ("personal_w30_cusum_cal_pw", "Calibrated + AR(1)", OI["blue"])]
STEP_METHODS = [("personal_w30_none_cal", "No regime test", OI["purple"]),
                ("personal_w30_cusum_cal_pw", "CUSUM + AR(1)", OI["blue"]),
                ("personal_w30_ph_cal_pw", "Page-Hinkley + AR(1)", OI["green"])]
MIN_MONTH_PERIODS = 10  # same rule as results/e4 (min_month_periods)


def vboxes(ax, groups, methods, data, colors, width=0.78, seed=0, points=True):
    rng = np.random.default_rng(seed)
    k = len(methods)
    w = width / k
    for gi, g in enumerate(groups):
        for mi, m in enumerate(methods):
            x = gi + (mi - (k - 1) / 2) * w
            v = np.asarray(data[(g, m)], dtype=float)
            v = v[np.isfinite(v)]
            bp = ax.boxplot(v, positions=[x], widths=w * 0.8, patch_artist=True, showfliers=not points,
                            manage_ticks=False, medianprops=dict(color="black", lw=1.0),
                            whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8), boxprops=dict(lw=0.6),
                            flierprops=dict(marker="o", ms=2, mfc=colors[mi], mec="none"))
            bp["boxes"][0].set_facecolor(colors[mi])
            bp["boxes"][0].set_alpha(0.55 if points else 0.9)
            if points:
                ax.plot(x + rng.uniform(-w * 0.28, w * 0.28, len(v)), v, "o", ms=1.8, color="black",
                        alpha=0.45, mew=0, zorder=3)
    ax.set_xticks(range(len(groups)))


def build_fig_longterm():
    mo = pd.read_csv(RES / "e4/e4_monthly_alerts.csv")
    mo = mo[(mo.dataset == "subject_b") & (mo.threshold == 3.0) & (mo.n_periods >= MIN_MONTH_PERIODS)]
    st = pd.read_csv(RES / "e4/e4_steps.csv")
    st = st[(st.dataset == "subject_b") & (st.kind == "step") & (st.magnitude == 4)]
    inds = ["resting_hr_bpm", "rmssd_median_ms"]
    names = ["Resting HR", "RMSSD"]
    da = {(i, m): mo[(mo.indicator == i) & (mo.method == m)].rate_per_30.to_numpy() for i in inds for m, *_ in LT_METHODS}
    db = {(i, m): st[(st.indicator == i) & (st.method == m)].rate_after_rest.to_numpy() for i in inds for m, *_ in STEP_METHODS}
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W - 0.25, 3.0), gridspec_kw=dict(wspace=0.38))
    vboxes(a, inds, [m for m, *_ in LT_METHODS], da, [c for *_, c in LT_METHODS], seed=1)
    a.set_xticklabels([f"{n}\n({len(da[(i, LT_METHODS[0][0])])} months)" for i, n in zip(inds, names)])
    a.axhline(1.0, color="black", lw=0.8, ls="--")
    a.set_ylabel("Alerts per 30 days, per month")
    a.set_ylim(-0.4, None)
    a.legend(handles=[Patch(facecolor=c, alpha=0.55, edgecolor="black", lw=0.5, label=l) for _, l, c in LT_METHODS],
             loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handlelength=1.4, columnspacing=1.0)
    panel_letter(a, "a", dx=-0.12)

    vboxes(b, inds, [m for m, *_ in STEP_METHODS], db, [c for *_, c in STEP_METHODS], seed=2, points=False)
    nrep = len(db[(inds[0], STEP_METHODS[0][0])])
    b.set_xticklabels([f"{n}\n({nrep} steps)" for n in names])
    b.set_yscale("symlog", linthresh=1, linscale=0.8)
    b.set_ylim(-0.05, 40)
    b.set_yticks([0, 0.5, 1, 2, 5, 10, 30])
    b.set_yticklabels(["0", "0.5", "1", "2", "5", "10", "30"])
    b.set_ylabel("Alerts per 30 periods after\nthe first 30 post-step periods")
    b.legend(handles=[Patch(facecolor=c, edgecolor="black", lw=0.5, label=l) for _, l, c in STEP_METHODS],
             loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handlelength=1.4, columnspacing=1.0)
    panel_letter(b, "b", dx=-0.16)
    return fig


# ---------------------------------------------------------------------------------------------------------
# Figures 7 to 9. Smartphone camera (Welltory and BUT PPG), same style as figures 1 to 6
# ---------------------------------------------------------------------------------------------------------
def _ba(ax, mean, diff, passed, title, unit, show_failed=True, letter=""):
    """Bland-Altman panel. Filled = passed the quality gate, open = failed. Lines from the points drawn."""
    mean, diff, passed = np.asarray(mean, float), np.asarray(diff, float), np.asarray(passed, bool)
    if show_failed and (~passed).any():
        ax.plot(mean[~passed], diff[~passed], "o", ms=3.2, mfc="none", mec=OI["vermillion"], mew=0.7,
                alpha=0.8, label="failed quality gate")
    ax.plot(mean[passed], diff[passed], "o", ms=3.2, color=OI["blue"], mec="none", alpha=0.7,
            label="passed quality gate")
    bias, sd = diff.mean(), diff.std(ddof=1)
    ax.axhline(bias, color="black", lw=1.0)
    for v in (bias - 1.96 * sd, bias + 1.96 * sd):
        ax.axhline(v, color="black", lw=0.9, ls="--")
    ax.axhline(0, color=OI["grey"], lw=0.6, ls=":")
    fmt = lambda v: f"{v:.1f}".replace("-0.0", "0.0").replace("-", "\u2212")
    lead = (r"$\bf{" + letter + "}$  ") if letter else ""
    ax.set_title(f"{lead}{title}\nbias {fmt(bias)}, limits of agreement {fmt(bias - 1.96 * sd)} to "
                 f"{fmt(bias + 1.96 * sd)} {unit}", fontsize=8)


def build_fig_welltory_ba():
    d = pd.read_csv(RES / "e7_welltory" / "per_recording.csv", dtype={"duration": str})
    f = d[(d.variant == "raw") & (d.duration == "full")]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.7))
    for ax, ind, unit, lab in ((axes[0], "hr", "bpm", "HR"), (axes[1], "rmssd", "ms", "RMSSD")):
        ref, err = f[f"ref_nominal_{ind}"], f[f"err_nominal_{ind}"]
        cam = ref + err
        _ba(ax, (cam + ref) / 2, err, f.gate_pass, f"{lab}, full recording (n = {len(f)})", unit,
            letter="a" if ind == "hr" else "b")
        ax.set_xlabel(f"Mean of camera and chest strap {lab} ({unit})")
        ax.set_ylabel(f"Camera minus chest strap {lab} ({unit})")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def build_fig_welltory_duration():
    d = pd.read_csv(RES / "e7_welltory" / "per_recording.csv", dtype={"duration": str})
    d = d[d.variant == "raw"].copy()
    durs = ["20", "30", "45", "60", "full"]
    ok = d.groupby("recording").gate_pass.all()
    ok_ids = set(ok[ok].index)
    fig, ax = plt.subplots(figsize=(FULL_W, 2.8))
    rng = np.random.default_rng(0)
    cols = (OI["sky"], OI["orange"])
    for i, du in enumerate(durs):
        x = d[d.duration == du]
        for j, sub in enumerate((x, x[x.recording.isin(ok_ids)])):
            v = sub.err_nominal_rmssd.abs().dropna().to_numpy()
            pos = i + (j - 0.5) * 0.36
            bp = ax.boxplot(v, positions=[pos], widths=0.3, patch_artist=True, showfliers=False,
                            manage_ticks=False, medianprops=dict(color="black", lw=1.0),
                            whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8), boxprops=dict(lw=0.6))
            bp["boxes"][0].set_facecolor(cols[j])
            ax.plot(pos + rng.uniform(-0.08, 0.08, len(v)), v, "o", ms=2.0, color="black", alpha=0.45, mew=0)
    ax.set_xticks(range(len(durs)))
    ax.set_xticklabels(["20 s", "30 s", "45 s", "60 s", "Full\n(68 to 112 s)"])
    ax.set_xlabel("Capture duration (first seconds of the recording)")
    ax.set_ylabel("|Camera minus chest strap RMSSD| (ms)")
    ax.legend(handles=[Patch(fc=cols[0], ec="black", lw=0.6, label=f"All recordings (n = {d.recording.nunique()})"),
                       Patch(fc=cols[1], ec="black", lw=0.6,
                             label=f"Passed the quality gate at every duration (n = {len(ok_ids)})")],
              loc="upper right")
    return fig


def build_fig_butppg_ba():
    d = pd.read_csv(RES / "e7_butppg" / "per_record.csv")
    est = d[d.cam_hr.notna()]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.9))
    _ba(axes[0], (est.cam_hr + est.ref_hr) / 2, est.err_hr, est.gate_pass,
        f"All records with a camera HR (n = {len(est)})", "bpm", letter="a")
    p = est[est.gate_pass]
    _ba(axes[1], (p.cam_hr + p.ref_hr) / 2, p.err_hr, p.gate_pass,
        f"Records that passed the quality gate (n = {len(p)})", "bpm", show_failed=False, letter="b")
    for ax in axes:
        ax.set_xlabel("Mean of camera and ECG HR (bpm)")
    axes[0].set_ylabel("Camera minus ECG HR (bpm)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


BUILDERS = {
    "fig_null_rate.png": build_fig_null_rate,
    "fig_variability.png": build_fig_variability,
    "fig_false_alarms.png": build_fig_false_alarms,
    "fig_detection.png": build_fig_detection,
    "fig_history.png": build_fig_history,
    "fig_longterm.png": build_fig_longterm,
    "fig_welltory_bland_altman.png": build_fig_welltory_ba,
    "fig_welltory_rmssd_by_duration.png": build_fig_welltory_duration,
    "fig_butppg_bland_altman.png": build_fig_butppg_ba,
}


def main():
    for name, build in BUILDERS.items():
        save(build(), name)
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
