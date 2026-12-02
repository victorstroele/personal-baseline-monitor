#!/usr/bin/env python3
"""E2: detection of SIMULATED deviations by magnitude and duration, against false alerts per 30 periods.

For each dataset, indicator and person, episodes of 1, 3 or 7 periods are added to the person's real
series at seeded random positions (pbdetect.inject.inject_point_deviations). Magnitudes are in units of
the person's robust SD (1.4826 * MAD of the whole series, scale="scaled_mad", the scale of the detector's
z). Positions start after --min-history valid periods, about one episode per
--episode-spacing valid periods, separated by at least max(duration, --min-gap) untouched periods. The
same positions and signs are used for every magnitude of a given seed and duration.

Every method runs on the injected series and on the original series. An alert is a point deviation or a
detected regime change. Detection rate = fraction of evaluable episodes (method operating in at least one
period of the episode) with at least one alert inside the episode. Delay = periods from the episode start to
the first alert inside it. False alerts per 30 periods are counted on the ORIGINAL series over the periods
where the method operates (working hypothesis: the original periods are the person's usual pattern), and
also on the injected series outside the episodes and a guard interval. Person values are averaged over
seeds, then summarised across people (mean with 95% bootstrap CI over people, and median).

Methods: personal-baseline detector (window --windows, default 30, n_min 7, CUSUM k=0.5 h=8 z_clip 3,
suppress 7), fixed baseline (first 30 valid periods), cumulative baseline, leave-one-person-out population
threshold (needs at least two people), and the persistence residual rule with delta = 15 bpm for heart-rate
indicators only. The threshold tau is varied (--taus) for every method except the persistence rule.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import pbdata  # noqa: E402
from pbdata import evaluation as E, plots as P, runner  # noqa: E402
from pbdetect import baselines, inject, metrics  # noqa: E402

SCRIPT = Path(__file__).name
MAGNITUDES = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
DURATIONS = [1, 3, 7]
TAUS = [2.0, 2.5, 3.0, 3.5, 4.0]
KEYS = ["dataset", "indicator", "method", "threshold_kind", "threshold"]


def build_methods(a):
    ms = [E.personal(w, a.regime, a.n_min, c, p) for w in a.windows for c, p in [(False, False), (True, False), (True, True)]]
    ms += E.comparison_methods(n_ref=a.fixed_ref, n_min=a.n_min, delta=a.delta)
    return ms


def _inject(x, k, mag, dur, sd, p, min_start, unit):
    direction = {"random": "random", "up": 1, "down": -1}[p["direction"]]
    return inject.inject_point_deviations(x, k, mag, duration=dur, seed=sd, direction=direction,
                                          min_start=min_start, min_gap=max(dur, p["min_gap"]), unit=unit)


def person_task(job):
    ds, ind, pid, x, pop_stat, p = job
    x = np.asarray(x, dtype=float)
    methods = [m for m in p["methods"] if m.applies_to(ind, pbdata.HR_INDICATORS)]
    base = {"dataset": ds, "indicator": ind, "person_id": pid}
    clean, inj, notes = [], [], []
    for m in methods:
        for thr, r in E.run_method(m, x, p["taus"], pop_stat).items():
            clean.append({**base, "method": m.name, "threshold_kind": m.threshold_kind, "threshold": thr,
                          "fa30_clean": metrics.false_alerts_per_30(r.alert, evaluable=r.operating),
                          "fa30_clean_point": metrics.false_alerts_per_30(r.point, evaluable=r.operating),
                          "n_operating_clean": int(r.operating.sum())})
    vp = E.valid_positions(x)
    if len(vp) <= p["min_history"]:
        return clean, inj, [f"{ds}/{ind}/{pid}: {len(vp)} valid periods, none left after the history"]
    unit = E.mad_unit(x, p["scale"])
    if not unit > 0:
        return clean, inj, [f"{ds}/{ind}/{pid}: MAD is zero, no injection"]
    min_start = int(vp[p["min_history"]])
    n_avail = len(vp) - p["min_history"]
    for dur in p["durations"]:
        for seed in p["seeds"]:
            sd = E.derive_seed(seed, ds, ind, pid, dur)
            k = max(1, n_avail // p["spacing"])
            while k >= 1:
                try:
                    _inject(x, k, 1.0, dur, sd, p, min_start, unit)
                    break
                except ValueError:
                    k -= 1
            if k == 0:
                notes.append(f"{ds}/{ind}/{pid}: no episode of {dur} periods fits")
                break
            for mag in p["magnitudes"]:
                y, mask = _inject(x, k, mag, dur, sd, p, min_start, unit)
                for m in methods:
                    for thr, r in E.run_method(m, y, p["taus"], pop_stat).items():
                        n_eval, det, delay = E.episode_stats(r.alert, mask, r.operating)
                        _, det_p, _ = E.episode_stats(r.point, mask, r.operating)
                        inj.append({**base, "method": m.name, "threshold_kind": m.threshold_kind, "threshold": thr,
                                    "magnitude": mag, "duration": dur, "seed": seed, "n_episodes": k,
                                    "n_evaluable": n_eval, "detection_rate": det, "detection_rate_point": det_p,
                                    "mean_delay": delay,
                                    "fa30_injected": metrics.false_alerts_per_30(r.alert, mask, evaluable=r.operating,
                                                                                 guard=p["guard"]),
                                    "unit_scaled_mad": unit})
    return clean, inj, notes


def min_detectable(summ: pd.DataFrame, clean_summ: pd.DataFrame, units: pd.DataFrame, a) -> pd.DataFrame:
    rows = []
    m = summ.merge(clean_summ[KEYS + ["fa30_clean_mean", "fa30_clean_ci_high"]], on=KEYS, how="left")
    for key, g in m.groupby(KEYS + ["duration"], sort=False):
        g = g.sort_values("magnitude")
        ok = g[g["detection_rate_mean"] >= a.det_target]
        mdd = float(ok["magnitude"].iloc[0]) if len(ok) else float("nan")
        u = units[(units.dataset == key[0]) & (units.indicator == key[1])]["unit_scaled_mad"]
        rows.append({**dict(zip(KEYS + ["duration"], key)), "fa30_clean_mean": g["fa30_clean_mean"].iloc[0],
                     "fa30_clean_ci_high": g["fa30_clean_ci_high"].iloc[0],
                     "min_detectable_scaled_mad": mdd,
                     "detected_at_largest_magnitude": bool(len(ok)),
                     "unit_scaled_mad_median": float(u.median()) if len(u) else float("nan"),
                     "unit_scaled_mad_q1": float(u.quantile(0.25)) if len(u) else float("nan"),
                     "unit_scaled_mad_q3": float(u.quantile(0.75)) if len(u) else float("nan"),
                     "min_detectable_in_unit_median": mdd * float(u.median()) if len(u) else float("nan")})
    out = pd.DataFrame(rows)
    out["within_fa_budget"] = out["fa30_clean_mean"] <= a.fa_budget
    # most sensitive threshold within the false-alert budget, per method and duration
    out["selected_for_budget"] = False
    for _, g in out[out["within_fa_budget"]].groupby(["dataset", "indicator", "method", "duration"]):
        out.loc[g["threshold"].idxmin(), "selected_for_budget"] = True
    out.insert(len(out.columns), "unit", out["indicator"].map(pbdata.INDICATOR_UNITS))
    return out


def figures(ctx, summ, clean_summ, person, clean, a, main_method):
    figs = {}

    def put(fig, name, desc, rect=None):
        P.save(fig, ctx.out_dir / name, rect=rect)
        figs[name] = desc
    for (ds, ind), g in summ.groupby(["dataset", "indicator"], sort=False):
        unit = pbdata.INDICATOR_UNITS.get(ind, "")
        # 1. detection by magnitude, boxplots over people, main method and tau
        sel = person[(person.dataset == ds) & (person.indicator == ind) & (person.method == main_method)
                     & np.isclose(person.threshold, a.main_tau)]
        if len(sel):
            fig, axes = P.plt.subplots(1, len(a.durations), figsize=(3.0 * len(a.durations) + 0.6, 3.1), sharey=True)
            axes = np.atleast_1d(axes)
            for ax, dur in zip(axes, a.durations):
                sd = sel[sel.duration == dur]
                mags = sorted(sd["magnitude"].unique())
                P.boxplot(ax, [sd[sd.magnitude == mg]["detection_rate"].to_numpy() for mg in mags],
                          [f"{mg:g}" for mg in mags])
                sm = g[(g.method == main_method) & np.isclose(g.threshold, a.main_tau) & (g.duration == dur)]
                sm = sm.set_index("magnitude").reindex(mags)
                P.errorbar(ax, np.arange(1, len(mags) + 1) + 0.32, sm["detection_rate_mean"], sm["detection_rate_ci_low"],
                           sm["detection_rate_ci_high"], i=1, label="mean, 95% CI" if dur == a.durations[0] else None)
                ax.set_title(f"duration {dur} period(s)")
                ax.set_xlabel("Simulated deviation (robust SD)")
                ax.set_ylim(-0.03, 1.03)
            axes[0].set_ylabel("Detection rate per person")
            axes[0].legend(loc="upper left")
            fig.suptitle(f"E2: {ds} / {ind}, {main_method}, tau = {a.main_tau:g} (simulated deviations)",
                         fontsize=9, fontweight="bold")
            put(fig, f"e2_detection_{ds}_{ind}.png",
                f"detection rate per person (boxplots) by simulated magnitude and duration, with the mean and its "
                f"95% bootstrap CI, {ds} / {ind}")
        # 2. trade-off detection vs false alerts, one line per method
        cs = clean_summ[(clean_summ.dataset == ds) & (clean_summ.indicator == ind)]
        mags_all = np.array(sorted(g["magnitude"].unique()))
        t_mag = float(mags_all[np.argmin(np.abs(mags_all - a.tradeoff_magnitude))])  # closest magnitude in the grid
        tm = g[np.isclose(g.magnitude, t_mag)].merge(cs, on=KEYS, how="left")
        if len(tm):
            fig, axes = P.plt.subplots(1, len(a.durations), figsize=(3.2 * len(a.durations) + 0.6, 3.7), sharey=True)
            axes = np.atleast_1d(axes)
            for ax, dur in zip(axes, a.durations):
                td = tm[tm.duration == dur]
                for i, (meth, gm) in enumerate(td.groupby("method", sort=False)):
                    gm = gm.sort_values("threshold", ascending=False)
                    ax.plot(gm["fa30_clean_mean"], gm["detection_rate_mean"], color=P.color(i), linewidth=1.0, alpha=0.8)
                    P.errorbar(ax, gm["fa30_clean_mean"], gm["detection_rate_mean"], gm["detection_rate_ci_low"],
                               gm["detection_rate_ci_high"], i=i, label=meth if dur == a.durations[0] else None)
                ax.set_title(f"duration {dur} period(s)")
                ax.set_xlabel("False alerts per 30 periods")
                ax.set_ylim(-0.03, 1.03)
            axes[0].set_ylabel(f"Detection rate (magnitude {t_mag:g} robust SD)")
            fig.legend(loc="lower center", ncol=min(5, len(tm["method"].unique())), fontsize=7)
            fig.suptitle(f"E2: {ds} / {ind}, detection against false alerts across thresholds", fontsize=9,
                         fontweight="bold")
            put(fig, f"e2_tradeoff_{ds}_{ind}.png",
                f"mean detection rate (95% CI over people) against mean false alerts per 30 periods, one point per "
                f"threshold (false alerts counted on the original series), magnitude {t_mag:g}, {ds} / {ind}",
                rect=(0, 0.08, 1, 1))
        # 3. false alerts per person, each method at the main threshold
        cl = clean[(clean.dataset == ds) & (clean.indicator == ind)]
        cl = cl[np.isclose(cl.threshold, a.main_tau) | (cl.threshold_kind == "delta_bpm")]
        if len(cl):
            meths = list(dict.fromkeys(cl["method"]))
            fig, ax = P.plt.subplots(figsize=(1.0 * len(meths) + 2.0, 3.2))
            P.boxplot(ax, [cl[cl.method == m]["fa30_clean"].to_numpy() for m in meths], meths, rotate=30)
            ax.set_ylabel("False alerts per 30 periods")
            ax.set_title(f"E2: {ds} / {ind}, original series, tau = {a.main_tau:g}")
            put(fig, f"e2_false_alerts_{ds}_{ind}.png",
                f"false alerts per 30 periods per person on the original series, each method at tau "
                f"{a.main_tau:g} (persistence rule at delta {a.delta:g} bpm), {ds} / {ind}")
    # 4. detection by magnitude across data types, main method, duration 1
    sm = summ[(summ.method == main_method) & np.isclose(summ.threshold, a.main_tau)
              & (summ.duration == a.durations[0])]
    if len(sm):
        fig, ax = P.plt.subplots(figsize=(5.2, 3.4))
        for i, ((ds, ind), gg) in enumerate(sm.groupby(["dataset", "indicator"], sort=False)):
            gg = gg.sort_values("magnitude")
            P.line_ci(ax, gg["magnitude"], gg["detection_rate_mean"], gg["detection_rate_ci_low"],
                      gg["detection_rate_ci_high"], i=i, label=f"{ds} / {ind}")
        ax.set_xlabel("Simulated deviation (robust SD of the person)")
        ax.set_ylabel("Mean detection rate (95% CI)")
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"E2: {main_method}, tau = {a.main_tau:g}, duration {a.durations[0]}")
        ax.legend(loc="upper left")
        put(fig, "e2_detection_by_source.png",
            "mean detection rate (95% CI band) against simulated magnitude for every dataset and indicator, main "
            "method and tau, shortest duration")
    return figs


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    p = runner.base_parser(__doc__.splitlines()[0])
    p.add_argument("--magnitudes", type=float, nargs="+", default=MAGNITUDES)
    p.add_argument("--durations", type=int, nargs="+", default=DURATIONS)
    p.add_argument("--taus", type=float, nargs="+", default=TAUS)
    p.add_argument("--windows", type=int, nargs="+", default=[30])
    p.add_argument("--regime", default="cusum", choices=["cusum", "page_hinkley", "none"])
    p.add_argument("--n-min", type=int, default=7)
    p.add_argument("--fixed-ref", type=int, default=30)
    p.add_argument("--delta", type=float, default=15.0, help="persistence rule threshold (bpm)")
    p.add_argument("--direction", default="random", choices=["random", "up", "down"])
    p.add_argument("--scale", default="scaled_mad", choices=["scaled_mad", "mad"])
    p.add_argument("--min-history", type=int, default=14, help="valid periods before the first episode")
    p.add_argument("--episode-spacing", type=int, default=30, help="about one episode per this many valid periods")
    p.add_argument("--min-gap", type=int, default=7)
    p.add_argument("--guard", type=int, default=7, help="periods after an episode left out of fa30_injected")
    p.add_argument("--fa-budget", type=float, default=1.0, help="tolerated false alerts per 30 periods")
    p.add_argument("--det-target", type=float, default=0.8, help="detection rate defining the detectable deviation")
    p.add_argument("--main-tau", type=float, default=3.0)
    p.add_argument("--tradeoff-magnitude", type=float, default=3.0)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--save-per-seed", action="store_true")
    a = p.parse_args(argv)
    ctx = runner.start_run(SCRIPT, argv, a)
    tidy = runner.load_all(ctx)
    methods = build_methods(a)
    main_method = E.personal(30 if 30 in a.windows else a.windows[0], a.regime, a.n_min).name
    params = {"methods": methods, "taus": a.taus, "magnitudes": a.magnitudes, "durations": a.durations,
              "seeds": a.seeds, "direction": a.direction, "scale": a.scale, "min_history": a.min_history,
              "spacing": a.episode_spacing, "min_gap": a.min_gap, "guard": a.guard}

    jobs = []
    for ds, ind, series in runner.iter_series(tidy, a.min_periods):
        arrays = {pid: s.to_numpy(dtype=float) for pid, s in series.items()}
        pop = baselines.leave_one_out_population_stats(arrays) if len(arrays) > 1 else {}
        jobs += [(ds, ind, pid, x, pop.get(pid), params) for pid, x in arrays.items()]
    if not jobs:
        raise SystemExit(f"No person has at least {a.min_periods} valid periods.")
    print(f"[{SCRIPT}] {len(jobs)} person-indicator series", file=sys.stderr)
    if a.jobs > 1:
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            results = list(ex.map(person_task, jobs, chunksize=1))
    else:
        results = [person_task(j) for j in jobs]
    clean = pd.DataFrame([r for c, _, _ in results for r in c])
    inj = pd.DataFrame([r for _, i, _ in results for r in i])
    for _, _, notes in results:
        for n in notes:
            ctx.warn(n)
    if inj.empty:
        raise SystemExit("No episode could be injected in any series (series too short?).")

    gcols = KEYS + ["magnitude", "duration", "person_id"]
    person = inj.groupby(gcols, sort=False).agg(
        detection_rate=("detection_rate", "mean"), detection_rate_point=("detection_rate_point", "mean"),
        mean_delay=("mean_delay", "mean"), fa30_injected=("fa30_injected", "mean"),
        n_episodes=("n_episodes", "sum"), n_evaluable=("n_evaluable", "sum"), n_seeds=("seed", "nunique"),
        unit_scaled_mad=("unit_scaled_mad", "first")).reset_index()
    summ = E.summarize_people(person, KEYS + ["magnitude", "duration"],
                              ["detection_rate", "detection_rate_point", "mean_delay", "fa30_injected"],
                              a.n_boot, a.seeds[0])
    clean_summ = E.summarize_people(clean, KEYS, ["fa30_clean", "fa30_clean_point"], a.n_boot, a.seeds[0])
    units = person.drop_duplicates(["dataset", "indicator", "person_id"])[["dataset", "indicator", "person_id",
                                                                             "unit_scaled_mad"]]
    mdd = min_detectable(summ, clean_summ, units, a)

    outputs = {
        runner.save_csv(ctx, person, "e2_person_level.csv"): "one row per dataset, indicator, method, threshold, "
        "magnitude, duration and person (averaged over seeds): detection rate (any alert and point alerts only), "
        "mean delay, false alerts per 30 on the injected series, episodes, injection unit in the indicator unit",
        runner.save_csv(ctx, clean, "e2_false_alerts_clean.csv"): "false alerts per 30 periods of each method and "
        "threshold on the ORIGINAL series of each person",
        runner.save_csv(ctx, summ, "e2_summary.csv"): "per method, threshold, magnitude and duration: mean over "
        "people with 95% bootstrap CI and median",
        runner.save_csv(ctx, clean_summ, "e2_false_alerts_summary.csv"): "false alerts on the original series, "
        "mean over people with 95% bootstrap CI and median",
        runner.save_csv(ctx, mdd, "e2_min_detectable.csv"): f"smallest simulated magnitude with mean detection "
        f">= {a.det_target:g}, per method, threshold and duration, with the false-alert rate and the value in the "
        f"indicator unit (magnitude x median robust SD of the people); selected_for_budget marks the most sensitive "
        f"threshold with mean false alerts <= {a.fa_budget:g} per 30 periods",
    }
    if a.save_per_seed:
        outputs[runner.save_csv(ctx, inj, "e2_per_seed.csv")] = "unaggregated rows, one per seed"
    if not a.no_figures:
        outputs.update(figures(ctx, summ, clean_summ, person, clean, a, main_method))
    print(mdd[mdd["selected_for_budget"]].to_string(index=False))
    runner.write_readme(ctx, "E2: detection of simulated deviations against false alerts",
                        __doc__.split("\n", 2)[2].strip(), outputs,
                        notes=[runner.SIMULATION_NOTE,
                               f"Seeds {a.seeds}; bootstrap {a.n_boot} resamples of people, seed {a.seeds[0]}.",
                               "fa30_clean is the false-alert rate used for the trade-off and for the budget."])
    return summ


if __name__ == "__main__":
    main()
