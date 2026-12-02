#!/usr/bin/env python3
"""E4: alert rate month by month on the long-term series and adaptation to SIMULATED steps and ramps.

Part 1 uses the ORIGINAL series of subjects A and B. Every baseline form runs on each person-indicator
series and the alerts (point deviations or detected regime changes) are counted per calendar month as
alerts per 30 operating periods (pbdetect.metrics.alert_rate_per_block). The regime changes detected on the
original series are listed with their dates. Part 2 adds a SIMULATED sustained step or a linear ramp
(--ramp-length periods) to the original series at seeded random positions after --step-history valid
periods, with --horizon periods left after it, for each magnitude (robust SD units, 1.4826 * MAD of the
whole series) and both signs. For each run it records whether and when the baseline re-anchored (first
regime change at or after the step), the delay to the first alert, and the alert rate before the step,
in the first 30 periods after it and in the rest of the horizon (minus the same window of the original
series). Part 3 adds SIMULATED point episodes of 1, 3 and 7 periods and counts how often each regime test
declared a regime change during an episode or in the --guard periods after it (a point deviation mistaken
for a change of regime). Methods: personal-baseline detector with windows 14, 30, 60 and regime test none,
cusum or page_hinkley (other parameters at their defaults), fixed baseline (first 30 valid periods),
cumulative baseline and, for heart rate, the persistence residual rule (delta 15 bpm). With one person per
dataset, the confidence intervals are bootstrap intervals over repetitions (positions x seeds), not over
people.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import pbdata  # noqa: E402
from pbdata import evaluation as E, plots as P, runner  # noqa: E402
from pbdetect import inject, metrics  # noqa: E402

SCRIPT = Path(__file__).name
MAIN = "personal_w30_cusum"


def build_methods(a):
    ms = [E.personal(w, r, a.n_min) for w in a.windows for r in a.regimes]
    ms += [E.personal(w, r, a.n_min, c, p) for w in a.windows for r in a.regimes for c, p in [(False, False), (True, False), (True, True)][1:]
           if not (p and r in (None, 'none'))]
    return ms + E.comparison_methods(n_ref=a.fixed_ref, n_min=a.n_min, delta=a.delta, population=False)


def rate(flags, operating, lo, hi):
    lo, hi = max(0, lo), min(len(flags), hi)
    sel = operating[lo:hi]
    return float(flags[lo:hi][sel].sum()) * 30.0 / sel.sum() if sel.sum() else float("nan")


def monthly(ds, ind, pid, s, methods, a):
    x = s.to_numpy(dtype=float)
    months = np.array([d.strftime("%Y-%m") for d in s.index])
    rows, cps = [], []
    for m in methods:
        for thr, r in E.run_method(m, x, [a.tau]).items():
            b = metrics.alert_rate_per_block(r.alert, months, evaluable=r.operating)
            for _, row in b.iterrows():
                rows.append({"dataset": ds, "indicator": ind, "person_id": pid, "method": m.name, "threshold": thr,
                             "month": row["block"], "n_periods": int(row["n_periods"]),
                             "n_alerts": int(row["n_alerts"]), "rate_per_30": row["rate"]})
            for cp in r.change_points:
                cps.append({"dataset": ds, "indicator": ind, "person_id": pid, "method": m.name,
                            "detected_at": s.index[cp["detected_at"]].isoformat(),
                            "estimated_start": s.index[cp["estimated_start"]].isoformat()})
    return rows, cps


def steps(ds, ind, pid, x, methods, a):
    vp = E.valid_positions(x)
    if len(vp) <= a.step_history + 1 or len(x) - vp[a.step_history] < a.horizon:
        return [], f"{ds}/{ind}/{pid}: too short for steps ({len(vp)} valid periods)"
    unit = E.mad_unit(x, "scaled_mad")
    if not unit > 0:
        return [], f"{ds}/{ind}/{pid}: MAD is zero"
    clean = {m.name: next(iter(E.run_method(m, x, [a.tau]).values())) for m in methods}
    rows = []
    for seed in a.seeds:
        for rep in range(a.n_positions):
            _, mk = inject.inject_step(x, 0.0, seed=E.derive_seed(seed, ds, ind, pid, rep),
                                       min_start=int(vp[a.step_history]), min_tail=a.horizon, unit=unit)
            pos = int(mk.argmax())
            for kind in ("step", "ramp"):
                for mag in a.magnitudes:
                    for sign in (1, -1):
                        if kind == "step":
                            y, _ = inject.inject_step(x, sign * mag, position=pos, unit=unit)
                        else:
                            y, _ = inject.inject_ramp(x, sign * mag, a.ramp_length, position=pos, unit=unit)
                        for m in methods:
                            r = next(iter(E.run_method(m, y, [a.tau]).values()))
                            c = clean[m.name]
                            late_lo = pos + 30
                            rows.append({
                                "dataset": ds, "indicator": ind, "person_id": pid, "method": m.name, "kind": kind,
                                "magnitude": mag, "sign": sign, "seed": seed, "rep": rep, "position": pos,
                                "reanchored": bool(r.regime[pos:pos + a.horizon].any()),
                                "delay_reanchor": metrics.detection_delay(r.regime, pos, a.horizon),
                                "delay_first_alert": metrics.detection_delay(r.alert, pos, a.horizon),
                                "rate_before": rate(r.alert, r.operating, pos - 30, pos),
                                "rate_after_first30": rate(r.alert, r.operating, pos, pos + 30),
                                "rate_after_rest": rate(r.alert, r.operating, late_lo, pos + a.horizon),
                                "rate_after_rest_original": rate(c.alert, c.operating, late_lo, pos + a.horizon),
                            })
    out = pd.DataFrame(rows)
    out["excess_rate_after_rest"] = out["rate_after_rest"] - out["rate_after_rest_original"]
    return out.to_dict("records"), None


def point_vs_regime(ds, ind, pid, x, methods, a):
    vp = E.valid_positions(x)
    if len(vp) <= a.step_history:
        return []
    unit = E.mad_unit(x, "scaled_mad")
    if not unit > 0:
        return []
    rows = []
    reg = [m for m in methods if m.kind == "personal" and m.regime is not None]
    for dur in a.point_durations:
        for seed in a.seeds:
            k = max(1, (len(vp) - a.step_history) // 30)
            sd = E.derive_seed(seed, ds, ind, pid, "point", dur)
            while k >= 1:
                try:
                    inject.inject_point_deviations(x, k, 1.0, dur, seed=sd, direction="random",
                                                   min_start=int(vp[a.step_history]), min_gap=max(dur, 30), unit=unit)
                    break
                except ValueError:
                    k -= 1
            if k == 0:
                continue
            for mag in a.point_magnitudes:
                y, mask = inject.inject_point_deviations(x, k, mag, dur, seed=sd, direction="random",
                                                         min_start=int(vp[a.step_history]), min_gap=max(dur, 30),
                                                         unit=unit)
                eps = metrics.episodes_from_mask(mask)
                for m in reg:
                    r = next(iter(E.run_method(m, y, [a.tau]).values()))
                    n_eval, det, _ = E.episode_stats(r.alert, mask, r.operating)
                    false_re = [bool(r.regime[s:e + a.guard].any()) for s, e in eps if r.operating[s:e].any()]
                    rows.append({"dataset": ds, "indicator": ind, "person_id": pid, "method": m.name,
                                 "duration": dur, "magnitude": mag, "seed": seed, "n_episodes": n_eval,
                                 "detection_rate": det,
                                 "regime_change_fraction": float(np.mean(false_re)) if false_re else np.nan})
    return rows


def summarize_reps(df, by, cols, n_boot, seed):
    return E.summarize_people(df, by, cols, n_boot, seed, unit="reps")  # resampled units are repetitions


def figures(ctx, mon, stp, a):
    figs = {}
    show = [f"personal_w30_{t}" for t in ("cusum", "none", "ph")] + ["fixed_baseline", "cumulative_baseline"]
    for (ds, ind), g in mon.groupby(["dataset", "indicator"], sort=False):
        g = g[g.n_periods >= a.min_month_periods]
        months = sorted(g["month"].unique())
        if not months:
            continue
        fig, ax = P.plt.subplots(figsize=(max(6.5, 0.12 * len(months) + 3.5), 3.8))
        shown = [m for m in show if m in set(g.method)]
        for i, meth in enumerate(shown):
            gm = g[g.method == meth].set_index("month").reindex(months)
            dodge = (i - (len(shown) - 1) / 2) * 0.06  # small offset so equal values stay visible
            P.line_ci(ax, np.arange(len(months)) + dodge, gm["rate_per_30"], i=i, label=meth,
                      marker=len(months) < 40)
        step = max(1, len(months) // 12)
        ax.set_xticks(np.arange(len(months))[::step])
        ax.set_xticklabels(months[::step], rotation=45, ha="right")
        ax.set_ylabel("Alerts per 30 periods")
        ax.set_title(f"E4: {ds} / {ind}, original series (tau = {a.tau:g})")
        fig.legend(loc="lower center", ncol=3, fontsize=7)
        name = f"e4_monthly_{ds}_{ind}.png"
        P.save(fig, ctx.out_dir / name, rect=(0, 0.1, 1, 1))
        figs[name] = f"monthly alert rate of the main baseline forms on the original series, {ds} / {ind}"
        meths = list(dict.fromkeys(g["method"]))
        fig, ax = P.plt.subplots(figsize=(0.55 * len(meths) + 2.0, 3.4))
        P.boxplot(ax, [g[g.method == m]["rate_per_30"].to_numpy() for m in meths], meths, rotate=40)
        ax.set_ylabel("Alerts per 30 periods (one point per month)")
        ax.set_title(f"E4: {ds} / {ind}, dispersion of the monthly alert rate")
        name = f"e4_monthly_box_{ds}_{ind}.png"
        P.save(fig, ctx.out_dir / name)
        figs[name] = f"boxplots of the monthly alert rate per baseline form (one point per month), {ds} / {ind}"
    if stp is not None and len(stp):
        for (ds, ind), g in stp.groupby(["dataset", "indicator"], sort=False):
            g = g[g.kind == "step"]
            mags = sorted(g["magnitude"].unique())
            fig, axes = P.plt.subplots(2, 1, figsize=(7.5, 6.6))
            regs = [m for m in dict.fromkeys(g["method"]) if m.startswith("personal_w30_") and not m.endswith("none")]
            for i, meth in enumerate(regs):
                gm = g[g.method == meth]
                data = [gm[gm.magnitude == mg]["delay_reanchor"].to_numpy() for mg in mags]
                pos = np.arange(1, len(mags) + 1) + (i - (len(regs) - 1) / 2) * 0.3
                for j, d in enumerate(data):
                    d = d[np.isfinite(d)]
                    if len(d):
                        bp = axes[0].boxplot([d], positions=[pos[j]], widths=0.25, patch_artist=True, showfliers=True,
                                             medianprops={"color": P.TEXT},
                                             flierprops={"markersize": 3, "markeredgecolor": P.TEXT_2})
                        bp["boxes"][0].set_facecolor(P.color(i))
                        bp["boxes"][0].set_alpha(0.4)
                axes[0].plot([], [], color=P.color(i), linewidth=6, alpha=0.4, label=meth)
            axes[0].set_xticks(np.arange(1, len(mags) + 1))
            axes[0].set_xticklabels([f"{m:g}" for m in mags])
            axes[0].set_xlabel("Simulated step (robust SD, both signs)")
            axes[0].set_ylabel("Periods until re-anchoring")
            axes[0].legend(loc="upper right")
            mg = mags[len(mags) // 2]
            meths = list(dict.fromkeys(g["method"]))
            P.boxplot(axes[1], [g[(g.method == m) & (g.magnitude == mg)]["excess_rate_after_rest"].to_numpy()
                                for m in meths], meths, rotate=40)
            axes[1].set_ylabel("Excess alerts per 30 periods")
            axes[1].set_title(f"Alerts after the first 30 periods of a {mg:g} robust SD step, minus the original series")
            axes[0].set_title("Delay until the regime test re-anchors the baseline")
            fig.suptitle(f"E4: {ds} / {ind}, simulated steps", fontsize=9, fontweight="bold")
            name = f"e4_steps_{ds}_{ind}.png"
            P.save(fig, ctx.out_dir / name)
            figs[name] = (f"left: delay until the regime test re-anchors after a simulated step; right: alerts per 30 "
                          f"periods after the first 30 periods of the step minus the original series, {ds} / {ind}")
    return figs


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    p = runner.base_parser(__doc__.splitlines()[0], default_datasets=list(pbdata.LONG_TERM))
    p.add_argument("--windows", type=int, nargs="+", default=[14, 30, 60])
    p.add_argument("--regimes", nargs="+", default=["none", "cusum", "page_hinkley"])
    p.add_argument("--tau", type=float, default=3.0)
    p.add_argument("--n-min", type=int, default=7)
    p.add_argument("--fixed-ref", type=int, default=30)
    p.add_argument("--delta", type=float, default=15.0)
    p.add_argument("--magnitudes", type=float, nargs="+", default=[1.0, 2.0, 3.0, 4.0])
    p.add_argument("--ramp-length", type=int, default=30)
    p.add_argument("--n-positions", type=int, default=10, help="step positions per seed")
    p.add_argument("--step-history", type=int, default=60, help="valid periods before a step may start")
    p.add_argument("--horizon", type=int, default=90, help="periods observed after the step")
    p.add_argument("--point-durations", type=int, nargs="+", default=[1, 3, 7])
    p.add_argument("--point-magnitudes", type=float, nargs="+", default=[3.0, 4.0, 6.0])
    p.add_argument("--guard", type=int, default=7)
    p.add_argument("--min-month-periods", type=int, default=10, help="months with fewer operating periods are "
                   "left out of the monthly summary and figures")
    p.add_argument("--skip-simulation", action="store_true", help="only part 1 (original series)")
    a = p.parse_args(argv)
    a.regimes = [None if r in ("none", "None") else r for r in a.regimes]
    ctx = runner.start_run(SCRIPT, argv, a)
    tidy = runner.load_all(ctx)
    methods = build_methods(a)

    mon, cps, stp, pvr = [], [], [], []
    for ds, ind, series in runner.iter_series(tidy, a.min_periods):
        ms = [m for m in methods if m.applies_to(ind, pbdata.HR_INDICATORS)]
        for pid, s in series.items():
            r, c = monthly(ds, ind, pid, s, ms, a)
            mon += r
            cps += c
            if not a.skip_simulation:
                x = s.to_numpy(dtype=float)
                rows, note = steps(ds, ind, pid, x, ms, a)
                if note:
                    ctx.warn(note)
                stp += rows
                pvr += point_vs_regime(ds, ind, pid, x, ms, a)
    mon, cps = pd.DataFrame(mon), pd.DataFrame(cps)
    if mon.empty:
        raise SystemExit("No series to analyse.")
    ok = mon[mon.n_periods >= a.min_month_periods]
    msum = ok.groupby(["dataset", "indicator", "person_id", "method"], sort=False)["rate_per_30"].agg(
        n_months="count", mean="mean", median="median", q1=lambda v: v.quantile(0.25),
        q3=lambda v: v.quantile(0.75), max="max", sd="std").reset_index()
    msum["cv"] = msum["sd"] / msum["mean"].where(msum["mean"] > 0)
    msum["fraction_months_above_1"] = ok.groupby(["dataset", "indicator", "person_id", "method"], sort=False)[
        "rate_per_30"].apply(lambda v: float((v > 1.0).mean())).to_numpy()
    outputs = {
        runner.save_csv(ctx, mon, "e4_monthly_alerts.csv"): "alerts per 30 operating periods per calendar month, "
        "method and person-indicator series (original series)",
        runner.save_csv(ctx, msum, "e4_monthly_summary.csv"): f"per method: months with at least "
        f"{a.min_month_periods} operating periods, mean, median, quartiles, max, SD and CV of the monthly rate, "
        "fraction of months above 1 alert per 30 periods",
        runner.save_csv(ctx, cps, "e4_change_points.csv"): "regime changes detected on the original series "
        "(date of detection and estimated start)",
    }
    stp_df = None
    if not a.skip_simulation and stp:
        stp_df = pd.DataFrame(stp)
        ssum = summarize_reps(stp_df, ["dataset", "indicator", "method", "kind", "magnitude"],
                              ["reanchored", "delay_reanchor", "delay_first_alert", "rate_after_first30",
                               "rate_after_rest", "excess_rate_after_rest"], a.n_boot, a.seeds[0])
        outputs[runner.save_csv(ctx, stp_df, "e4_steps.csv")] = "one row per simulated step or ramp and method"
        outputs[runner.save_csv(ctx, ssum, "e4_steps_summary.csv")] = ("mean over repetitions (both signs, positions, "
                                                                        "seeds) with 95% bootstrap CI over repetitions")
    if pvr:
        pvr = pd.DataFrame(pvr)
        psum = summarize_reps(pvr, ["dataset", "indicator", "method", "duration", "magnitude"],
                              ["detection_rate", "regime_change_fraction"], a.n_boot, a.seeds[0])
        outputs[runner.save_csv(ctx, pvr, "e4_point_vs_regime.csv")] = ("per seed: detection of simulated point "
                                                                        "episodes and fraction of episodes that "
                                                                        "triggered a regime change")
        outputs[runner.save_csv(ctx, psum, "e4_point_vs_regime_summary.csv")] = "mean over seeds with bootstrap CI"
    if not a.no_figures:
        outputs.update(figures(ctx, mon, stp_df, a))
    print(msum[msum.method.str.contains("w30")].to_string(index=False))
    runner.write_readme(ctx, "E4: stability of the alert rate and adaptation to regime changes",
                        __doc__.split("\n", 2)[2].strip(), outputs,
                        notes=[runner.SIMULATION_NOTE, f"Seeds {a.seeds}, {a.n_positions} positions per seed.",
                               "Part 1 uses no simulation."])
    return msum


if __name__ == "__main__":
    main()
