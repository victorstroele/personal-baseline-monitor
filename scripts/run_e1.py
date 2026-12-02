#!/usr/bin/env python3
"""E1: within-person versus between-person variability of each indicator and data type.

For every dataset and indicator, people with at least --min-periods valid periods are kept. Per person:
number of valid periods, median, MAD, 1.4826 * MAD (the detector scale, in the indicator unit), relative
MAD (MAD / median), mean, SD and within-person CV. Per dataset and indicator: ICC(1,1) (one-way random
effects, unbalanced), median within-person CV, between-person CV of the person means and median relative
MAD, each with a 95% percentile bootstrap CI obtained by resampling people. Single-person datasets
(subjects A and B) have no between-person quantities (NaN).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import pbdata  # noqa: E402
from pbdata import evaluation as E, plots as P, runner  # noqa: E402
from pbdetect import MAD_SCALE, metrics  # noqa: E402

SCRIPT = Path(__file__).name


def _median_stat(fn):
    return lambda groups: float(np.nanmedian(fn(groups).to_numpy())) if groups else float("nan")


def per_person_rows(ds, ind, series):
    rows = []
    for pid, s in series.items():
        v = s.dropna().to_numpy(dtype=float)
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med)))
        mean = float(v.mean())
        sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        rows.append({"dataset": ds, "indicator": ind, "unit": pbdata.INDICATOR_UNITS.get(ind, ""),
                     "person_id": pid, "n_valid_periods": len(v), "median": med, "mad": mad,
                     "scaled_mad": MAD_SCALE * mad, "relative_mad": mad / abs(med) if med else float("nan"),
                     "mean": mean, "sd": sd, "within_cv": sd / abs(mean) if mean else float("nan")})
    return rows


def summary_row(ds, ind, series, n_boot, seed):
    groups = {pid: s.dropna().to_numpy(dtype=float) for pid, s in series.items()}
    row = {"dataset": ds, "indicator": ind, "unit": pbdata.INDICATOR_UNITS.get(ind, ""),
           "n_people": len(groups), "n_periods": int(sum(len(v) for v in groups.values()))}
    stats = {
        "icc": lambda g: metrics.icc_oneway(g)["icc"],
        "within_cv_median": _median_stat(metrics.within_person_cv),
        "between_cv": metrics.between_person_cv,
        "relative_mad_median": _median_stat(metrics.relative_mad),
        "scaled_mad_median": lambda g: float(np.median([MAD_SCALE * np.median(np.abs(v - np.median(v)))
                                                        for v in g.values()])),
        "between_sd_of_medians": lambda g: float(np.std([np.median(v) for v in g.values()], ddof=1))
        if len(g) > 1 else float("nan"),
    }
    for name, fn in stats.items():
        b = n_boot if len(groups) > 1 else 0
        est, lo, hi = E.boot_groups_stat(groups, fn, n_boot=min(b, 1000) if name == "icc" else b,
                                         seed=E.derive_seed(seed, ds, ind, name))
        row[name], row[f"{name}_ci_low"], row[f"{name}_ci_high"] = est, lo, hi
    row["ratio_within_scaled_mad_to_between_sd"] = (row["scaled_mad_median"] / row["between_sd_of_medians"]
                                                    if row["between_sd_of_medians"] else float("nan"))
    return row


def fig_values_per_person(ds, ind, series, path, max_people=80):
    order = sorted(series, key=lambda p: float(series[p].median()))
    if len(order) > max_people:  # keep the figure readable: evenly spaced people along the ranking
        order = [order[i] for i in np.linspace(0, len(order) - 1, max_people).round().astype(int)]
    fig, ax = P.plt.subplots(figsize=(max(4.0, 0.13 * len(order) + 1.5), 3.2))
    P.boxplot(ax, [series[p].dropna().to_numpy() for p in order], [""] * len(order), points=False, widths=0.7)
    ax.set_xticklabels([])
    ax.set_xlabel(f"Person (n = {len(order)}, sorted by median)")
    ax.set_ylabel(f"{ind} ({pbdata.INDICATOR_UNITS.get(ind, '')})")
    ax.set_title(f"E1: values per person, {ds}")
    return P.save(fig, path)


def fig_relative_spread(per: pd.DataFrame, path):
    keys = list(per.groupby(["dataset", "indicator"], sort=False).groups)
    fig, axes = P.plt.subplots(2, 1, figsize=(max(5.5, 0.9 * len(keys) + 2.0), 6.4), sharex=True)
    for ax, col, lab in ((axes[0], "relative_mad", "Within-person MAD / median"),
                         (axes[1], "within_cv", "Within-person CV")):
        data = [per[(per.dataset == d) & (per.indicator == i)][col].to_numpy() for d, i in keys]
        P.boxplot(ax, data, [f"{d} | {i}" for d, i in keys], rotate=35)
        ax.set_ylabel(lab)
    fig.suptitle("E1: within-person spread, one point per person", fontsize=9, fontweight="bold")
    return P.save(fig, path)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    p = runner.base_parser(__doc__.splitlines()[0])
    a = p.parse_args(argv)
    ctx = runner.start_run(SCRIPT, argv, a)
    tidy = runner.load_all(ctx)
    seed = a.seeds[0]

    per, summ, figs = [], [], {}
    for ds, ind, series in runner.iter_series(tidy, a.min_periods):
        per += per_person_rows(ds, ind, series)
        summ.append(summary_row(ds, ind, series, a.n_boot, seed))
        if not a.no_figures:
            name = f"e1_values_per_person_{ds}_{ind}.png"
            fig_values_per_person(ds, ind, series, ctx.out_dir / name)
            figs[name] = f"boxplot of the per-period values of each person ({ds}, {ind}), people sorted by median"
    per, summ = pd.DataFrame(per), pd.DataFrame(summ)
    if per.empty:
        raise SystemExit(f"No person has at least {a.min_periods} valid periods in the selected datasets.")
    if not a.no_figures:
        fig_relative_spread(per, ctx.out_dir / "e1_within_person_spread.png")
        figs["e1_within_person_spread.png"] = ("boxplots across people of the within-person relative MAD and CV, "
                                               "one box per dataset and indicator")
    outputs = {runner.save_csv(ctx, per, "e1_per_person.csv"): "per-person variability (one row per dataset, "
               "indicator and person)",
               runner.save_csv(ctx, summ, "e1_summary.csv"): "ICC(1,1), median within-person CV, between-person "
               "CV, median relative MAD, median scaled MAD (indicator unit) and SD of the person medians, each with "
               "a 95% bootstrap CI over people (columns *_ci_low, *_ci_high)", **figs}
    print(summ[["dataset", "indicator", "n_people", "icc", "within_cv_median", "between_cv"]].to_string(index=False))
    runner.write_readme(ctx, "E1: within-person and between-person variability", __doc__.split("\n", 2)[2].strip(),
                        outputs, notes=[f"Bootstrap: {a.n_boot} resamples of people (at most 1000 for the ICC), "
                                        f"seed {seed} (first value of --seeds).",
                                        "ICC(1,1) from pbdetect.metrics.icc_oneway; CV uses the sample SD (ddof 1)."])
    return summ


if __name__ == "__main__":
    main()
