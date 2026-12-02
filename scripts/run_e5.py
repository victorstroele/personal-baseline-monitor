#!/usr/bin/env python3
"""E5 (support): association between flagged periods and self-reports. It measures association, not accuracy.

The personal-baseline detector (window --window, tau --tau, other parameters at their defaults) runs on the
ORIGINAL series of each person. Each operating period gets its z score and an alert flag (point deviation
or regime change). Self-reports come from the Baigutanova sleep diary (one entry per day, numeric columns
only) and from LifeSnaps (SEMA moods as 0/1 per day, weekly S-STAI score). Daily items are joined to the
period at lags 0 and +1 (item date = period date + lag). For LifeSnaps a night carries the date of the
morning, so lag 0 pairs a night with the moods of the following day. For Baigutanova a period is the
daytime window of a date and the diary of a date describes the night that ended that morning, so lag 0
pairs a day with the previous night and lag +1 with the following night. Weekly items are related to the
mean z and mean |z| of the 7 periods ending on the report date, and such a report counts as alerted when at
least one of those periods raised an alert.

Per person (at least --min-pairs pairs): Spearman correlation of the item with z (signed) and with |z|,
and the difference of the within-person standardised item between alerted and non-alerted periods (needs
at least one of each). Across people: mean of the per-person values with a 95% bootstrap CI over people.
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


def detector_table(ds, ind, series, a):
    rows = []
    for pid, s in series.items():
        r = E.run_personal(s.to_numpy(dtype=float), window=a.window, n_min=a.n_min, tau=a.tau,
                           calibrate=not a.no_calibrate, prewhiten=not a.no_calibrate)
        for d, z, al, op in zip(s.index, r.z, r.alert, r.operating):
            if op:
                rows.append({"person_id": pid, "period": d, "z": z, "abs_z": abs(z), "alert": bool(al)})
    t = pd.DataFrame(rows)
    if len(t):
        t.insert(0, "indicator", ind)
        t.insert(0, "dataset", ds)
    return t


def _spearman(a, b):
    if len(a) < 3 or np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return np.nan
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


def pairs_daily(det, rep, item, lag):
    r = rep[rep["item"] == item][["person_id", "period", "value"]].copy()
    r["period"] = (pd.to_datetime(r["period"]) - pd.Timedelta(days=lag)).dt.date
    return det.merge(r, on=["person_id", "period"], how="inner")


def pairs_weekly(det, rep, item, window=7):
    r = rep[rep["item"] == item]
    out = []
    for pid, g in r.groupby("person_id"):
        d = det[det.person_id == pid]
        if d.empty:
            continue
        per = pd.to_datetime(d["period"])
        for day, v in zip(pd.to_datetime(g["period"]), g["value"]):
            sel = (per > day - pd.Timedelta(days=window)) & (per <= day)
            if sel.sum() == 0:
                continue
            out.append({"person_id": pid, "period": day.date(), "value": v,
                        "z": float(d.loc[sel.to_numpy(), "z"].mean()),
                        "abs_z": float(d.loc[sel.to_numpy(), "abs_z"].mean()),
                        "alert": float(d.loc[sel.to_numpy(), "alert"].mean())})
    return pd.DataFrame(out)


def person_assoc(pairs, min_pairs):
    rows = []
    for pid, g in pairs.groupby("person_id"):
        if len(g) < min_pairs:
            continue
        v = g["value"].to_numpy(dtype=float)
        sd = v.std(ddof=1) if len(v) > 1 else 0.0
        vz = (v - v.mean()) / sd if sd > 0 else np.full(len(v), np.nan)
        al = g["alert"].to_numpy(dtype=float) > 0
        diff = (float(np.nanmean(vz[al]) - np.nanmean(vz[~al])) if al.any() and (~al).any() and sd > 0 else np.nan)
        raw = float(v[al].mean() - v[~al].mean()) if al.any() and (~al).any() else np.nan
        rows.append({"person_id": pid, "n_pairs": len(g), "n_alerted": int(al.sum()),
                     "rho_z": _spearman(g["z"].to_numpy(), v), "rho_abs_z": _spearman(g["abs_z"].to_numpy(), v),
                     "std_diff_alerted": diff, "raw_diff_alerted": raw})
    return pd.DataFrame(rows)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    p = runner.base_parser(__doc__.splitlines()[0], default_datasets=list(pbdata.HAS_SELF_REPORTS))
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--n-min", type=int, default=7)
    p.add_argument("--tau", type=float, default=3.0)
    p.add_argument("--no-calibrate", action="store_true", help="fixed tau and no AR(1) prewhitening")
    p.add_argument("--lags", type=int, nargs="+", default=[0, 1])
    p.add_argument("--min-pairs", type=int, default=7, help="pairs needed per person and item")
    a = p.parse_args(argv)
    ctx = runner.start_run(SCRIPT, argv, a)
    tidy, reports = runner.load_all(ctx, required=pbdata.HAS_SELF_REPORTS, self_reports=True)

    per, dets = [], []
    for ds, ind, series in runner.iter_series(tidy, a.min_periods):
        det = detector_table(ds, ind, series, a)
        if det.empty:
            continue
        dets.append(det)
        rep = reports[ds]
        weekly = set(pbdata.weekly_items(ds))
        for item in sorted(rep["item"].unique()):
            variants = [("week", None)] if item in weekly else [("lag", l) for l in a.lags]
            for kind, lag in variants:
                pairs = pairs_weekly(det, rep, item) if kind == "week" else pairs_daily(det, rep, item, lag)
                if pairs.empty:
                    continue
                pa = person_assoc(pairs, a.min_pairs)
                if pa.empty:
                    continue
                pa.insert(0, "pairing", "7_periods_to_report" if kind == "week" else f"lag_{lag:+d}")
                pa.insert(0, "item", item)
                pa.insert(0, "indicator", ind)
                pa.insert(0, "dataset", ds)
                per.append(pa)
    if not per:
        raise SystemExit("No person has enough detector periods paired with self-reports. Check the id and date "
                         "assumptions of the self-report loaders (ASSUMPTION lines in src/pbdata).")
    per = pd.concat(per, ignore_index=True)
    summ = E.summarize_people(per, ["dataset", "indicator", "item", "pairing"],
                              ["rho_z", "rho_abs_z", "std_diff_alerted"], a.n_boot, a.seeds[0])
    counts = per.groupby(["dataset", "indicator", "item", "pairing"], sort=False).agg(
        n_pairs=("n_pairs", "sum"), n_alerted=("n_alerted", "sum")).reset_index()
    summ = summ.merge(counts, on=["dataset", "indicator", "item", "pairing"], how="left")
    dets = pd.concat(dets, ignore_index=True)
    alert_rate = dets.groupby(["dataset", "indicator"]).agg(n_periods=("alert", "size"),
                                                           n_alerts=("alert", "sum")).reset_index()
    outputs = {
        runner.save_csv(ctx, per, "e5_person_level.csv"): "per person, indicator, item and pairing: pairs, alerted "
        "pairs, Spearman rho of the item with z and |z|, standardised and raw item difference alerted minus not",
        runner.save_csv(ctx, summ, "e5_summary.csv"): "mean over people with 95% bootstrap CI over people and median",
        runner.save_csv(ctx, alert_rate, "e5_alert_counts.csv"): "operating periods and alerts per dataset and indicator",
    }
    if not a.no_figures:
        for ds, g in summ.groupby("dataset", sort=False):
            g = g.reset_index(drop=True)
            labels = [f"{r.indicator} | {r.item} | {r.pairing}" for r in g.itertuples()]
            fig, ax = P.plt.subplots(figsize=(6.8, 0.22 * len(g) + 1.4))
            y = np.arange(len(g))
            P.errorbar(ax, y, g["rho_z_mean"], g["rho_z_ci_low"], g["rho_z_ci_high"], i=0, horizontal=True)
            ax.axvline(0, color=P.TEXT_2, linewidth=0.8)
            ax.set_yticks(y)
            ax.set_yticklabels(labels, fontsize=6.5)
            ax.invert_yaxis()
            ax.set_xlabel("Within-person Spearman rho, item vs z\n(mean over people, 95% bootstrap CI)")
            ax.set_title(f"E5: {ds}, association only (not accuracy)")
            name = f"e5_association_{ds}.png"
            P.save(fig, ctx.out_dir / name)
            outputs[name] = f"mean within-person Spearman correlation between z and each self-report item, {ds}"
            pg = per[(per.dataset == ds)]
            inds = list(dict.fromkeys(pg["indicator"]))
            n_items = max(len(pg[pg.indicator == i].groupby(["item", "pairing"])) for i in inds)
            fig, axes = P.plt.subplots(len(inds), 1, figsize=(max(5.0, 0.38 * n_items + 2), 2.6 * len(inds) + 1.2),
                                       squeeze=False)
            for ax, ind_ in zip(axes[:, 0], inds):
                pi = pg[pg.indicator == ind_]
                keys = list(pi.groupby(["item", "pairing"], sort=False).groups)
                P.boxplot(ax, [pi[(pi.item == k[0]) & (pi.pairing == k[1])]["std_diff_alerted"].to_numpy()
                               for k in keys], [f"{k[0]} {k[1]}" for k in keys], rotate=50)
                ax.axhline(0, color=P.TEXT_2, linewidth=0.8)
                ax.set_ylabel("Std. item difference")
                ax.set_title(f"{ind_}: standardised item, alerted minus not alerted periods", fontsize=8)
                ax.tick_params(axis="x", labelsize=6.5)
            fig.suptitle(f"E5: {ds}, one point per person (association only)", fontsize=9, fontweight="bold")
            name = f"e5_alerted_difference_{ds}.png"
            P.save(fig, ctx.out_dir / name)
            outputs[name] = f"per-person difference of the standardised item between alerted and other periods, {ds}"
    print(summ[["dataset", "indicator", "item", "pairing", "rho_z_mean", "n_people_rho_z"]].to_string(index=False))
    runner.write_readme(ctx, "E5: association between alerts and self-reports", __doc__.split("\n", 2)[2].strip(),
                        outputs, notes=["Self-reports are not labels of deviation. The numbers describe association.",
                                        f"Bootstrap {a.n_boot} resamples of people, seed {a.seeds[0]}; the detector "
                                        "itself is deterministic."])
    return summ


if __name__ == "__main__":
    main()
