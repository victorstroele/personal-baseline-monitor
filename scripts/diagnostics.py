"""Per-series diagnostics on the real data: lag-1 autocorrelation, tail fractions and null comparisons.

For every person and indicator with at least 14 valid periods: lag-1 autocorrelation on consecutive calendar
days, fraction of periods beyond 3 robust deviations of the person's own median, and alerts per 30 operating
periods of the conventional monitor (W = 30, fixed tau 3, CUSUM) on the real series and on three surrogate
series with the same length and missing periods (i.i.d. Gaussian, shuffled real values, Gaussian AR(1) with
the series' lag-1 coefficient; 5 replicates each, seed 20261202). Also compares raw and log RMSSD and writes
the night table of subject A. Output: results/diagnostic/.

Further outputs:
- diag_autocorr.csv and diag_autocorr_summary.csv: lag-1 and lag-7 autocorrelation per person (pairs of
  calendar days k apart, both valid, at least 6 pairs), and median and quartiles per source and indicator.
- diag_mad_floor_person.csv and diag_mad_floor_summary.csv: in every scored period (z computed) of the
  detector at tau 3 (W 30, CUSUM), conventional rule and calibrated rule with AR(1) innovations, whether the
  floor of the MAD (1 % of the baseline median) replaced the MAD (raw MAD < floor), and the effective MAD
  (the floor) in those periods, unscaled and times 1.4826.
- diag_ar1_surrogate_lifesnaps_hr_person.csv and diag_ar1_surrogate_lifesnaps_hr.csv: LifeSnaps resting HR,
  alerts per 30 operating periods of the conventional monitor (W 30, tau 3, CUSUM) on the real series and on
  Gaussian AR(1) and i.i.d. surrogates with each person's length, missing periods, mean, SD and lag-1
  coefficient (--surrogate-reps replicates per person, default 50, seed 20261216). Mean over people with a
  95 % bootstrap CI over people (2000 resamples, seed 20261216), and the paired difference real - AR(1).
- diag_subject_a_night_classes.csv, diag_subject_a_hourly_profile.csv, diag_subject_a_weekend_test.csv:
  night classes of subject A with the definition below, hourly HR profile and weekend test.
  Complete night: at least 360 distinct minutes with a sample in the fixed window 23:00 to 07:00 (75 %).
  Lowest 3 h block: over the 24 h period the night belongs to (18:00 to 18:00, morning date), the 180 min
  rolling mean of minute HR with at least 120 samples, minimum taken, block identified by its end time.
  Awake night: complete night with (a) the lowest 3 h block ending after 08:30, so that more than half of the
  block lies outside the fixed window, and (b) the window median HR at least 10 bpm above the mean of that
  block. Normal night: every other complete night. Weekend night: morning date on Saturday or Sunday.
  Fisher exact test (two-sided) of weekend by class. "Block in 00-08" = block between 00:00 and 08:00. Alternative definitions are reported as sensitivity
  rows (timing only, HR gap only, and the 5th percentile above 53 bpm).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pbdata  # noqa: E402
from pbdata import common as C, evaluation as E, generic_hr_csv as G  # noqa: E402
from pbdata.runner import series_table  # noqa: E402
import pbdetect.detector as D  # noqa: E402
from scipy.stats import fisher_exact  # noqa: E402

FLOOR_FRAC = 0.01


def lagk(x, k):
    a, b = x[:-k], x[k:]
    m = np.isfinite(a) & np.isfinite(b)
    return (np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 5 else np.nan), int(m.sum())


def floor_run(x, calibrate, prewhiten):
    """Run the detector and record, per scored period, the raw MAD and the floor."""
    rec = {}
    orig = D.robust_center_and_spread

    def wrapped(history, mad_floor_frac=0.01, mad_floor_abs=1e-6):
        arr = np.asarray(history, dtype=float)
        med = float(np.median(arr))
        raw = float(np.median(np.abs(arr - med)))
        rec["last"] = (med, raw, max(mad_floor_frac * abs(med), mad_floor_abs))
        return orig(history, mad_floor_frac, mad_floor_abs)
    D.robust_center_and_spread = wrapped
    try:
        det = D.PersonalBaselineDetector(D.DetectorConfig(window=30, tau=3.0, regime="cusum",
                                                          calibrate=calibrate, prewhiten=prewhiten))
        det.reset()
        rows = []
        for v in x:
            rec.pop("last", None)
            r = det.step(v, bool(np.isfinite(v)))
            if "last" in rec and np.isfinite(r["z"]):
                rows.append(rec["last"])
    finally:
        D.robust_center_and_spread = orig
    return np.asarray(rows, float).reshape(-1, 3)


def boot_mean(v, rng, n_boot=2000):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    b = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(v)


def ar1_surrogate(rng, x, ok, med, sd, r1):
    ph = float(np.clip(0 if np.isnan(r1) else r1, -0.95, 0.95))
    e = rng.normal(0, 1, len(x))
    w = np.zeros(len(x))
    w[0] = e[0]
    for i in range(1, len(x)):
        w[i] = ph * w[i - 1] + np.sqrt(1 - ph * ph) * e[i]
    y = np.full(len(x), np.nan)
    y[ok] = med + sd * w[ok]
    return y


def series_diagnostics(tidy, out, reps):
    ac, fl = [], []
    for ds, t in tidy.items():
        for ind in sorted(t.indicator.unique()):
            for pid, s in series_table(t, ind, 14).items():
                x = s.to_numpy(float)
                r1, n1 = lagk(x, 1)
                r7, n7 = lagk(x, 7)
                ac.append(dict(dataset=ds, indicator=ind, person=pid, n=int(np.isfinite(x).sum()), lag1=r1,
                               n_pairs_lag1=n1, lag7=r7, n_pairs_lag7=n7, lag7_ar1_implied=r1 ** 7 if r1 > 0
                               else np.nan))
                for meth, cal, pw in (("personal_w30_cusum", False, False),
                                      ("personal_w30_cusum_cal_pw", True, True)):
                    a = floor_run(x, cal, pw)
                    bind = a[:, 1] < a[:, 2] if len(a) else np.zeros(0, bool)
                    fl.append(dict(dataset=ds, indicator=ind, person=pid, method=meth, n_scored=len(a),
                                   n_floor=int(bind.sum()), frac_floor=bind.mean() if len(a) else np.nan,
                                   floor_mad_median=float(np.median(a[bind, 2])) if bind.any() else np.nan,
                                   raw_mad_median_in_floor=float(np.median(a[bind, 1])) if bind.any() else np.nan,
                                   mad_median_no_floor=float(np.median(a[~bind, 1])) if (~bind).any() else np.nan))
    ac = pd.DataFrame(ac)
    ac.to_csv(out / "diag_autocorr.csv", index=False)
    rows = []
    for (ds, ind), g in ac.groupby(["dataset", "indicator"], sort=False):
        r = dict(dataset=ds, indicator=ind, n_people=len(g))
        for c in ("lag1", "lag7", "lag7_ar1_implied"):
            v = g[c].dropna()
            r.update({f"{c}_median": v.median(), f"{c}_q1": v.quantile(.25), f"{c}_q3": v.quantile(.75)})
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / "diag_autocorr_summary.csv", index=False)
    fl = pd.DataFrame(fl)
    fl.to_csv(out / "diag_mad_floor_person.csv", index=False)
    rows = []
    for (ds, ind, m), g in fl.groupby(["dataset", "indicator", "method"], sort=False):
        w = g[g.n_floor > 0]
        rows.append(dict(dataset=ds, indicator=ind, method=m, n_people=len(g), n_scored=int(g.n_scored.sum()),
                         n_floor=int(g.n_floor.sum()), frac_floor_pooled=g.n_floor.sum() / g.n_scored.sum(),
                         frac_floor_person_mean=g.frac_floor.mean(), frac_floor_person_median=g.frac_floor.median(),
                         n_people_floor_gt_20pct=int((g.frac_floor > 0.2).sum()),
                         floor_mad_median=float(np.average(w.floor_mad_median, weights=w.n_floor)) if len(w)
                         else np.nan,
                         floor_robust_sd_median=1.4826 * float(np.average(w.floor_mad_median, weights=w.n_floor))
                         if len(w) else np.nan,
                         raw_mad_median_in_floor=float(np.average(w.raw_mad_median_in_floor, weights=w.n_floor))
                         if len(w) else np.nan))
    s = pd.DataFrame(rows)
    s.attrs = {}
    s.to_csv(out / "diag_mad_floor_summary.csv", index=False)
    # AR(1) surrogates, LifeSnaps resting HR, conventional monitor
    rng = np.random.default_rng(20261216)
    t = tidy["lifesnaps"]
    pr = []
    for pid, s_ in series_table(t, "resting_hr_bpm", 14).items():
        x = s_.to_numpy(float)
        ok = np.isfinite(x)
        v = x[ok]
        med, sd = np.median(v), v.std(ddof=1)
        r1, _ = lagk(x, 1)
        real = fa(x)
        ar = np.nanmean([fa(ar1_surrogate(rng, x, ok, med, sd, r1)) for _ in range(reps)], axis=0)
        ii = []
        for _ in range(reps):
            y = np.full(len(x), np.nan)
            y[ok] = rng.normal(med, sd, ok.sum())
            ii.append(fa(y))
        ii = np.nanmean(ii, axis=0)
        pr.append(dict(person=pid, n=int(ok.sum()), lag1=r1, reps=reps, real_total=real[0], real_point=real[1],
                       real_regime=real[2], ar1_total=ar[0], ar1_point=ar[1], ar1_regime=ar[2], iid_total=ii[0],
                       iid_point=ii[1], iid_regime=ii[2]))
    pr = pd.DataFrame(pr)
    pr.to_csv(out / "diag_ar1_surrogate_lifesnaps_hr_person.csv", index=False)
    brng = np.random.default_rng(20261216)
    rows = []
    for c in ("real_regime", "ar1_regime", "iid_regime", "real_point", "ar1_point", "iid_point", "real_total",
              "ar1_total", "iid_total"):
        m, lo, hi, n = boot_mean(pr[c], brng)
        rows.append(dict(quantity=c, mean=m, ci_low=lo, ci_high=hi, median=pr[c].median(), n_people=n))
    for a_, b_ in (("real_regime", "ar1_regime"), ("real_point", "ar1_point")):
        m, lo, hi, n = boot_mean(pr[a_] - pr[b_], brng)
        rows.append(dict(quantity=f"{a_} - {b_}", mean=m, ci_low=lo, ci_high=hi,
                         median=(pr[a_] - pr[b_]).median(), n_people=n))
    pd.DataFrame(rows).to_csv(out / "diag_ar1_surrogate_lifesnaps_hr.csv", index=False)


def subject_a_classes(root, out):
    sa = G.read_samples(root / "subject_a", False)
    sa = sa[sa.hr.between(25, 220)].copy()
    sa["period"] = C.night_period(sa["local"])
    sa = sa.sort_values("local")
    w = sa[C.in_clock_window(sa["local"], G.NIGHT_START, G.NIGHT_END)]
    q = w.groupby("period").hr.agg(n="size", p05=lambda z: z.quantile(.05), med="median")
    q["n_minutes"] = w.assign(m=w["local"].dt.floor("min")).groupby("period").m.nunique()
    blk = {}
    for per, g in sa.groupby("period"):
        r = g.set_index("local").hr.rolling("180min").agg(["mean", "count"])
        r = r[r["count"] >= 120]
        if len(r):
            i = r["mean"].idxmin()
            blk[per] = (i, float(r["mean"].min()))
    b = pd.DataFrame.from_dict(blk, orient="index", columns=["block_end", "block_mean"])
    q = q.join(b)
    q["block_end_hour"] = [(x.hour + x.minute / 60) if pd.notna(x) else np.nan for x in q.block_end]
    # hours after 18:00 of the evening before, so that the order follows the night
    q["block_end_after_18h"] = (q.block_end_hour - 18) % 24
    q["window_median_minus_block"] = q.med - q.block_mean
    q["complete"] = q.n_minutes >= 360
    late = q.block_end_after_18h > 14.5  # ends after 08:30
    gap = q.window_median_minus_block >= 10
    q["awake"] = q.complete & late & gap
    q["weekend"] = [pd.Timestamp(d).dayofweek >= 5 for d in q.index]
    q["class"] = np.where(~q.complete, "incomplete", np.where(q.awake, "awake", "normal"))
    q.index.name = "period"
    q.drop(columns=["block_end"]).to_csv(out / "diag_subject_a_night_classes.csv")
    # hourly profile: per night and clock hour the median HR, then mean and median over nights
    c = q[q.complete]
    s2 = sa[sa.period.isin(c.index)].copy()
    s2["hour"] = s2["local"].dt.hour
    s2["class"] = s2.period.map(c["class"])
    ph = s2.groupby(["class", "period", "hour"]).hr.median().reset_index()
    prof = ph.groupby(["class", "hour"]).hr.agg(mean_of_night_medians="mean", median_of_night_medians="median",
                                                  n_nights="size").reset_index()
    order = {h: (h - 18) % 24 for h in range(24)}
    prof["order_from_18h"] = prof.hour.map(order)
    prof.sort_values(["class", "order_from_18h"]).to_csv(out / "diag_subject_a_hourly_profile.csv", index=False)
    # weekend test, main definition and sensitivity definitions
    rows = []
    defs = {"main: block ends after 08:30 and window median >= block mean + 10 bpm": c.awake,
            "timing only: block ends after 08:30": late[c.index],
            "HR only: window median >= block mean + 10 bpm": gap[c.index],
            "5th percentile above 53 bpm": c.p05 > 53}
    for name, flag in defs.items():
        flag = flag.astype(bool)
        a_w, a_n = int((flag & c.weekend).sum()), int((flag & ~c.weekend).sum())
        n_w, n_n = int((~flag & c.weekend).sum()), int((~flag & ~c.weekend).sum())
        odds, p = fisher_exact([[a_w, a_n], [n_w, n_n]], alternative="two-sided")
        be = c.block_end_after_18h
        rows.append(dict(definition=name, n_complete=len(c), n_awake=int(flag.sum()), n_normal=int((~flag).sum()),
                         awake_weekend=a_w, normal_weekend=n_w, frac_weekend_awake=a_w / max(flag.sum(), 1),
                         frac_weekend_normal=n_w / max((~flag).sum(), 1), odds_ratio=odds, fisher_p=p,
                         window_median_awake=c.med[flag].median(), window_median_normal=c.med[~flag].median(),
                         p05_median_awake=c.p05[flag].median(), p05_median_normal=c.p05[~flag].median(),
                         block_end_median_awake=(be[flag].median() + 18) % 24,
                         block_end_median_normal=(be[~flag].median() + 18) % 24,
                         frac_block_in_00_08_awake=float(((be[flag] >= 9) & (be[flag] <= 14)).mean()),
                         frac_block_in_00_08_normal=float(((be[~flag] >= 9) & (be[~flag] <= 14)).mean()),
                         block_mean_median_awake=c.block_mean[flag].median(),
                         block_mean_median_normal=c.block_mean[~flag].median()))
    pd.DataFrame(rows).to_csv(out / "diag_subject_a_weekend_test.csv", index=False)


def fa(x, **kw):
    r = E.run_personal(np.asarray(x, float), window=30, tau=3.0, regime="cusum", **kw)
    n = r.operating.sum()
    if n == 0:
        return (np.nan,) * 3
    return (r.alert[r.operating].sum() * 30 / n, r.point[r.operating].sum() * 30 / n,
            r.regime[r.operating].sum() * 30 / n)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", default="results/diagnostic")
    p.add_argument("--loader-args", default="{}")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--surrogate-reps", type=int, default=50)
    p.add_argument("--skip-per-series", action="store_true",
                   help="skip diag_per_series.csv, diag_log_rmssd.csv and diag_subject_a_nights.csv")
    a = p.parse_args()
    root, out = Path(a.data_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    la = json.loads(a.loader_args)
    tidy = {n: pbdata.load_dataset(n, root, **la.get(n, {})) for n in pbdata.available(root)}
    if a.skip_per_series:
        series_diagnostics(tidy, out, a.surrogate_reps)
        if (root / "subject_a").is_dir():
            subject_a_classes(root, out)
        print("wrote", out)
        return
    rng = np.random.default_rng(20261202)
    rows, logs = [], []
    for ds, t in tidy.items():
        for ind in sorted(t.indicator.unique()):
            for pid, s in series_table(t, ind, 14).items():
                x = s.to_numpy(float)
                ok = np.isfinite(x)
                v = x[ok]
                med = np.median(v)
                sm = 1.4826 * np.median(np.abs(v - med))
                sd = v.std(ddof=1)
                u = (v - med) / sm if sm > 0 else v * np.nan
                k = np.isfinite(x[:-1]) & np.isfinite(x[1:])
                r1 = np.corrcoef(x[:-1][k], x[1:][k])[0, 1] if k.sum() > 5 else np.nan

                def sim(kind):
                    res = []
                    for _ in range(a.reps):
                        y = np.full(len(x), np.nan)
                        if kind == "gauss":
                            y[ok] = rng.normal(med, sd, ok.sum())
                        elif kind == "shuffle":
                            y[ok] = rng.permutation(v)
                        else:
                            ph = float(np.clip(0 if np.isnan(r1) else r1, -0.95, 0.95))
                            e = rng.normal(0, 1, len(x))
                            w = np.zeros(len(x))
                            w[0] = e[0]
                            for i in range(1, len(x)):
                                w[i] = ph * w[i - 1] + np.sqrt(1 - ph * ph) * e[i]
                            y[ok] = med + sd * w[ok]
                        res.append(fa(y))
                    return np.nanmean(res, axis=0)

                real, g, sh, ar = fa(x), sim("gauss"), sim("shuffle"), sim("ar1")
                rows.append(dict(dataset=ds, indicator=ind, person=pid, n=int(ok.sum()),
                                 fa_real=real[0], fa_real_point=real[1], fa_real_regime=real[2],
                                 fa_gauss=g[0], fa_gauss_point=g[1], fa_gauss_regime=g[2],
                                 fa_shuffle=sh[0], fa_shuffle_point=sh[1], fa_shuffle_regime=sh[2],
                                 fa_ar1=ar[0], fa_ar1_point=ar[1], fa_ar1_regime=ar[2], lag1=r1,
                                 frac_gt3=np.mean(np.abs(u) > 3), frac_gt3_hi=np.mean(u > 3),
                                 frac_gt3_lo=np.mean(u < -3), sd_over_smad=sd / sm if sm > 0 else np.nan))
                if "rmssd" in ind:
                    b = fa(np.log(x))
                    logs.append(dict(dataset=ds, indicator=ind, person=pid, fa_raw=real[0], fa_raw_point=real[1],
                                     fa_log=b[0], fa_log_point=b[1]))
    pd.DataFrame(rows).to_csv(out / "diag_per_series.csv", index=False)
    pd.DataFrame(logs).to_csv(out / "diag_log_rmssd.csv", index=False)
    if (root / "subject_a").is_dir():
        sa = G.read_samples(root / "subject_a", False)
        sa = sa[sa.hr.between(25, 220)]
        w = sa[C.in_clock_window(sa["local"], G.NIGHT_START, G.NIGHT_END)].copy()
        w["period"] = C.night_period(w["local"])
        q = w.groupby("period").hr.agg(n="size", p05=lambda z: z.quantile(.05), med="median", mn="min", sd="std")
        q.to_csv(out / "diag_subject_a_nights.csv")
    series_diagnostics(tidy, out, a.surrogate_reps)
    if (root / "subject_a").is_dir():
        subject_a_classes(root, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
