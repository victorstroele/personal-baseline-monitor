#!/usr/bin/env python3
"""E3: how many periods of history the personal baseline needs before it becomes useful.

For each history length k (--histories, 7 to 60 valid periods), a single SIMULATED episode is added to a
person's real series right after the k-th valid period (it starts on the (k+1)-th valid period), once
upwards and once downwards, for each magnitude (robust SD units, 1.4826 * MAD of the person's whole
series) and duration. The detection of that episode measures performance when the baseline has exactly k
periods of history. The false-alert rate as a function of history comes from the ORIGINAL series: each
period is binned by the number of valid periods before it, and alerts per 30 operating periods are
computed per bin. Methods: the personal-baseline detector with windows 14, 30 and 60 (n_min 7, CUSUM
defaults) and the cumulative baseline, all at tau = --tau. People enter a history bin only if their series
reaches it, so the number of people per bin is reported. Default datasets: lifesnaps and baigutanova.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import pbdata  # noqa: E402
from pbdata import evaluation as E, plots as P, runner  # noqa: E402

SCRIPT = Path(__file__).name
HISTORIES = [7, 10, 14, 21, 28, 35, 45, 60]


def history_bins(histories):
    edges = sorted(set(histories))
    labels = [f"{lo}-{hi - 1}" for lo, hi in zip(edges[:-1], edges[1:])] + [f">={edges[-1]}"]
    return edges, labels


def person_rows(ds, ind, pid, x, a, methods):
    x = np.asarray(x, dtype=float)
    vp = E.valid_positions(x)
    prior = np.cumsum(np.isfinite(x)) - np.isfinite(x)  # valid periods strictly before each period
    edges, labels = history_bins(a.histories)
    det, fa = [], []
    unit = E.mad_unit(x, "scaled_mad")
    for m in methods:
        clean = E.run_method(m, x, [a.tau])[a.tau]
        b = np.digitize(prior, edges) - 1  # -1 = fewer than the smallest history
        for j, lab in enumerate(labels):
            sel = (b == j) & clean.operating
            if sel.sum() == 0:
                continue
            fa.append({"dataset": ds, "indicator": ind, "person_id": pid, "method": m.name, "history_bin": lab,
                       "history_from": edges[j], "n_operating": int(sel.sum()),
                       "fa30": float(clean.alert[sel].sum()) * 30.0 / sel.sum()})
        if not unit > 0:
            continue
        for k in a.histories:
            for dur in a.durations:
                if len(vp) <= k or vp[k] + dur > len(x):
                    continue
                s = int(vp[k])
                for mag in a.magnitudes:
                    hits = []
                    for sign in (1, -1):
                        y, mask = E.inject_at(x, s, dur, mag, unit, sign)
                        r = E.run_method(m, y, [a.tau])[a.tau]
                        _, d, _ = E.episode_stats(r.alert, mask, r.operating)
                        hits.append(d)
                    det.append({"dataset": ds, "indicator": ind, "person_id": pid, "method": m.name,
                                "history": k, "duration": dur, "magnitude": mag,
                                "detection_rate": float(np.nanmean(hits)) if np.isfinite(hits).any() else np.nan,
                                "detected_up": hits[0], "detected_down": hits[1]})
    return det, fa


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    p = runner.base_parser(__doc__.splitlines()[0], default_datasets=list(pbdata.PUBLIC_COHORTS))
    p.add_argument("--histories", type=int, nargs="+", default=HISTORIES)
    p.add_argument("--magnitudes", type=float, nargs="+", default=[2.0, 3.0, 4.0])
    p.add_argument("--durations", type=int, nargs="+", default=[1, 3])
    p.add_argument("--windows", type=int, nargs="+", default=[14, 30, 60])
    p.add_argument("--tau", type=float, default=3.0)
    p.add_argument("--n-min", type=int, default=7)
    p.set_defaults(min_periods=8)
    a = p.parse_args(argv)
    ctx = runner.start_run(SCRIPT, argv, a)
    tidy = runner.load_all(ctx)
    methods = [E.personal(w, "cusum", a.n_min, c, p) for w in a.windows for c, p in [(False, False), (True, False), (True, True)]] + \
              [E.Method("cumulative_baseline", "cumulative", n_min=a.n_min),
               E.Method("cumulative_baseline_cal", "cumulative", n_min=a.n_min, calibrate=True)]

    det, fa = [], []
    for ds, ind, series in runner.iter_series(tidy, a.min_periods):
        for pid, s in series.items():
            d, f = person_rows(ds, ind, pid, s.to_numpy(dtype=float), a, methods)
            det += d
            fa += f
    det, fa = pd.DataFrame(det), pd.DataFrame(fa)
    if det.empty:
        raise SystemExit("No series is long enough for the smallest history length.")
    det_s = E.summarize_people(det, ["dataset", "indicator", "method", "history", "duration", "magnitude"],
                               ["detection_rate"], a.n_boot, a.seeds[0])
    fa_s = E.summarize_people(fa, ["dataset", "indicator", "method", "history_bin", "history_from"], ["fa30"],
                              a.n_boot, a.seeds[0])
    outputs = {
        runner.save_csv(ctx, det, "e3_detection_person.csv"): "per person, method, history k, duration and magnitude: "
        "detection of one simulated episode starting after k valid periods (mean of the up and down episode)",
        runner.save_csv(ctx, det_s, "e3_detection_summary.csv"): "mean over people with 95% bootstrap CI and median",
        runner.save_csv(ctx, fa, "e3_false_alerts_person.csv"): "per person, method and history bin: false alerts per "
        "30 operating periods on the original series",
        runner.save_csv(ctx, fa_s, "e3_false_alerts_summary.csv"): "mean over people with 95% bootstrap CI and median",
    }
    if not a.no_figures:
        for (ds, ind), g in det_s.groupby(["dataset", "indicator"], sort=False):
            mag = a.magnitudes[len(a.magnitudes) // 2]
            fig, axes = P.plt.subplots(1, 2, figsize=(8.6, 3.9))
            for i, (meth, gm) in enumerate(g[(g.magnitude == mag) & (g.duration == a.durations[0])]
                                           .groupby("method", sort=False)):
                gm = gm.sort_values("history")
                dodge = (i - (len(methods) - 1) / 2) * 0.35  # small offset so equal curves stay visible
                P.line_ci(axes[0], gm["history"] + dodge, gm["detection_rate_mean"], gm["detection_rate_ci_low"],
                          gm["detection_rate_ci_high"], i=i, label=meth)
            axes[0].set_xlabel("Valid periods of history before the episode")
            axes[0].set_ylabel("Mean detection rate (95% CI)")
            axes[0].set_ylim(-0.03, 1.03)
            axes[0].set_title(f"Simulated episode, {mag:g} robust SD, {a.durations[0]} period(s)")
            fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(methods), fontsize=7)
            fd = fa[(fa.dataset == ds) & (fa.indicator == ind)]
            meth0 = E.personal(30 if 30 in a.windows else a.windows[0], "cusum", a.n_min).name
            fd = fd[fd.method == meth0]
            bins = list(dict.fromkeys(fd.sort_values("history_from")["history_bin"]))
            P.boxplot(axes[1], [fd[fd.history_bin == b]["fa30"].to_numpy() for b in bins], bins, rotate=30)
            axes[1].set_xlabel("Valid periods of history (bin)")
            axes[1].set_ylabel("False alerts per 30 periods")
            axes[1].set_title(f"Original series, {meth0}")
            fig.suptitle(f"E3: {ds} / {ind}, tau = {a.tau:g}", fontsize=9, fontweight="bold")
            name = f"e3_history_{ds}_{ind}.png"
            P.save(fig, ctx.out_dir / name, rect=(0, 0.07, 1, 1))
            outputs[name] = (f"left: detection of a simulated episode against history length per method; right: "
                             f"false alerts per person by history bin ({ds} / {ind})")
    print(det_s[(det_s.duration == a.durations[0])][["dataset", "indicator", "method", "history", "magnitude",
                                                     "detection_rate_mean"]].head(30).to_string(index=False))
    runner.write_readme(ctx, "E3: history needed by the personal baseline", __doc__.split("\n", 2)[2].strip(),
                        outputs, notes=[runner.SIMULATION_NOTE,
                                        "E3 has no random draw (fixed positions, both signs); --seeds only sets the "
                                        f"bootstrap seed ({a.seeds[0]})."])
    return det_s


if __name__ == "__main__":
    main()
