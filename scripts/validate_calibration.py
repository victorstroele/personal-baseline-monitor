"""Null false-alarm rates of the monitor on synthetic noise (no real data).

Part 1: point rule with fixed tau 3 on i.i.d. Gaussian noise, by number of values in the baseline (window 60,
300 series of 120 periods, seed 7). Part 2: alerts per 30 periods (point, regime) on Gaussian AR(1) noise for
phi in {0, 0.3, 0.6, 0.84}, W = 30, 200 series of 150 periods per cell (seed 11), for the fixed threshold,
the calibrated threshold and the calibrated threshold with AR(1) innovations in the regime test.
Parts 1 and 2 write null_rate_by_history_fixed_tau.csv and null_rates_ar1.csv.

Part 3 (exact history size): point rule without regime test on i.i.d. N(0, 1), fixed tau 3 and calibrated
tau with nominal 3, rate per scored period for every history size h = 7..60 (window 60, 100,000 series of
200 periods per rule, seed 20261211) and in steady state with a full window of 30 (100,000 series of 150
periods, seed 20261212) and of 60 (h = 60 in the window-60 run). Uses the vectorised engine in
scripts/nullsim.py. Writes null_rate_by_exact_history.csv, null_rate_by_history_bins.csv,
null_rate_steady_state.csv.
Part 4 (phi estimator): the detector's own lag-1 estimator (DetectorConfig.prewhiten, window 30, at least 10
pairs, clipped to [0, 0.9]), recorded at every period where the regime test uses it, on Gaussian AR(1) with
true phi 0, 0.3, 0.6, 0.84 (300 series of 150 periods per phi, seed 20261213, calibrated threshold, CUSUM).
Writes phi_estimator.csv.
Part 5 (in-control ARL): run length in scored periods from the start of a series (empty history, n_min 7)
to the first regime alarm of the two-sided CUSUM (k 0.5, h 8, clip 3) on the score, i.i.d. and AR(1) noise
with phi 0.3, 0.6, 0.84, for the conventional rule, the calibrated rule and the calibrated rule with AR(1)
innovations (2,000 series per cell, capped at 40,000 periods, seed 20261214). Writes cusum_arl.csv.
Part 6: zero-divergence check of the vectorised engine against the detector. Writes engine_check.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pbdata import evaluation as E  # noqa: E402
from pbdetect.detector import DetectorConfig, PersonalBaselineDetector  # noqa: E402
from scipy.stats import norm  # noqa: E402
import nullsim  # noqa: E402

P_NOMINAL = 2 * (1 - norm.cdf(3.0))
FIG_BINS = [(7, 9), (10, 13), (14, 20), (21, 27), (28, 34), (35, 44), (45, 59), (60, 60)]


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(c - hw, 0.0), c + hw


def _count_by_h(window, n, R, seed, calibrate, chunk=25000):
    """Scores and flags per history size h, point rule only (regime test off)."""
    rng = np.random.default_rng(seed)
    ns = np.zeros(window + 1, np.int64)
    ks = np.zeros(window + 1, np.int64)
    done = 0
    while done < R:
        r = min(chunk, R - done)
        eng = nullsim.Engine(r, window=window, tau=3.0, calibrate=calibrate)
        for t in range(n):
            o = eng.step(rng.standard_normal(r), t)
            s = o["scored"]
            np.add.at(ns, o["h"][s], 1)
            np.add.at(ks, o["h"][s], o["flag"][s].astype(np.int64))
        done += r
    return ns, ks


def exact_history(R=100_000):
    rows, steady = [], []
    for rule, cal in (("fixed_tau3", False), ("calibrated_nominal3", True)):
        ns, ks = _count_by_h(60, 200, R, 20261211, cal)
        for h in range(7, 61):
            lo, hi = wilson(ks[h], ns[h])
            rows.append(dict(rule=rule, window=60, history=h, n_scores=int(ns[h]), n_flags=int(ks[h]),
                             p_flag=ks[h] / ns[h], p_ci_low=lo, p_ci_high=hi, per_30=30 * ks[h] / ns[h],
                             per_30_ci_low=30 * lo, per_30_ci_high=30 * hi, ratio_to_nominal=ks[h] / ns[h] / P_NOMINAL))
        lo, hi = wilson(ks[60], ns[60])
        steady.append(dict(rule=rule, window=60, n_series=R, length=200, n_scores=int(ns[60]),
                           n_flags=int(ks[60]), p_flag=ks[60] / ns[60], per_30=30 * ks[60] / ns[60],
                           per_30_ci_low=30 * lo, per_30_ci_high=30 * hi,
                           ratio_to_nominal=ks[60] / ns[60] / P_NOMINAL))
        ns30, ks30 = _count_by_h(30, 150, R, 20261212, cal)
        lo, hi = wilson(ks30[30], ns30[30])
        steady.append(dict(rule=rule, window=30, n_series=R, length=150, n_scores=int(ns30[30]),
                           n_flags=int(ks30[30]), p_flag=ks30[30] / ns30[30], per_30=30 * ks30[30] / ns30[30],
                           per_30_ci_low=30 * lo, per_30_ci_high=30 * hi,
                           ratio_to_nominal=ks30[30] / ns30[30] / P_NOMINAL))
    ex = pd.DataFrame(rows)
    bins = []
    for rule, g in ex.groupby("rule", sort=False):
        for lo_h, hi_h in FIG_BINS:
            b = g[(g.history >= lo_h) & (g.history <= hi_h)]
            n, k = int(b.n_scores.sum()), int(b.n_flags.sum())
            lo, hi = wilson(k, n)
            bins.append(dict(rule=rule, h_low=lo_h, h_high=hi_h, n_scores=n, n_flags=k, p_flag=k / n,
                             per_30=30 * k / n, per_30_ci_low=30 * lo, per_30_ci_high=30 * hi,
                             ratio_to_nominal=k / n / P_NOMINAL))
    st = pd.DataFrame(steady)
    st["nominal_per_30"] = 30 * P_NOMINAL
    return ex, pd.DataFrame(bins), st


def phi_estimator(reps=300, n=150, seed=20261213):
    rng = np.random.default_rng(seed)
    rec = []
    for phi in (0.0, 0.3, 0.6, 0.84):
        for _ in range(reps):
            y = nullsim.ar1_noise(rng, 1, n, phi)[0]
            det = PersonalBaselineDetector(DetectorConfig(window=30, tau=3.0, regime="cusum", calibrate=True,
                                                          prewhiten=True))
            orig = det._lag1

            def wrapped(cfg, _orig=orig, _det=det, _phi=phi):
                v, p = _det._accepted, _det._accepted_t
                pairs = [i for i in range(len(v) - 1) if p[i + 1] == p[i] + 1]
                a = np.asarray([v[i] for i in pairs])
                b = np.asarray([v[i + 1] for i in pairs])
                raw = (float(np.corrcoef(a, b)[0, 1]) if len(pairs) >= 3 and a.std() > 0 and b.std() > 0
                       else np.nan)
                used = _orig(cfg)
                rec.append((_phi, len(pairs), raw, used))
                return used
            det._lag1 = wrapped
            det.reset()
            for v in y:
                det.step(v)
    d = pd.DataFrame(rec, columns=["phi_true", "n_pairs", "phi_raw", "phi_used"])
    rows = []
    for phi, g in d.groupby("phi_true"):
        for scope, s in (("all periods where the test uses phi", g),
                         ("periods with >= 10 pairs", g[g.n_pairs >= 10]),
                         ("periods with full window (29 pairs)", g[g.n_pairs == 29])):
            for est in ("phi_used", "phi_raw"):
                v = s[est].dropna().to_numpy()
                q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
                rows.append(dict(phi_true=phi, scope=scope, estimator=est, n_periods=len(v),
                                 mean_n_pairs=float(s.n_pairs.mean()), mean=v.mean(), sd=v.std(ddof=1),
                                 bias=v.mean() - phi, q05=q[0], q25=q[1], median=q[2], q75=q[3], q95=q[4],
                                 frac_zero=float(np.mean(v == 0.0)) if est == "phi_used" else np.nan,
                                 frac_below_10_pairs=float(np.mean(g.n_pairs < 10)) if scope.startswith("all")
                                 else np.nan))
    return pd.DataFrame(rows)


def cusum_arl(R=2000, cap=40_000, seed=20261214):
    rng = np.random.default_rng(seed)
    rows = []
    for phi in (0.0, 0.3, 0.6, 0.84):
        for name, cal, pw in (("conventional", False, False), ("calibrated", True, False),
                              ("calibrated_ar1", True, True)):
            eng = nullsim.Engine(R, window=30, tau=3.0, calibrate=cal, regime=True, prewhiten=pw)
            rl = np.zeros(R, np.int64)
            y = rng.standard_normal(R)
            c = np.sqrt(1 - phi * phi)
            t = 0
            while eng.alive.any() and t < cap:
                if t > 0:
                    y = phi * y + c * rng.standard_normal(R)
                o = eng.step(y, t)
                rl += o["scored"]
                t += 1
            cens = eng.alive.copy()
            q = np.quantile(rl, [0.1, 0.5, 0.9])
            arl = rl.mean()
            rows.append(dict(phi=phi, version=name, n_series=R, cap_periods=cap, n_censored=int(cens.sum()),
                             arl_scored_periods=arl, arl_se=rl.std(ddof=1) / np.sqrt(R),
                             arl_is_lower_bound=bool(cens.any()), rl_q10=q[0], rl_median=q[1], rl_q90=q[2],
                             alarms_per_30_equiv=30 / arl))
    return pd.DataFrame(rows)


def engine_check(R=200, n=200, seed=20261215):
    rng = np.random.default_rng(seed)
    rows = []
    for W, cal, reg, pw, phi in [(60, False, False, False, 0.0), (60, True, False, False, 0.0),
                                 (30, False, True, False, 0.6), (30, True, True, False, 0.84),
                                 (30, True, True, True, 0.84), (30, True, True, True, 0.3)]:
        Y = 60 + 3 * nullsim.ar1_noise(rng, R, n, phi)
        Y[rng.random((R, n)) < 0.1] = np.nan
        eng = nullsim.Engine(R, window=W, calibrate=cal, regime=reg, prewhiten=pw)
        F = np.zeros((R, n), bool)
        A = np.full(R, -1)
        for t in range(n):
            o = eng.step(Y[:, t], t)
            F[:, t] = o["flag"]
            A[o["alarm"]] = t
        div = adiv = per = 0
        for i in range(R):
            r = E.run_personal(Y[i], window=W, tau=3.0, regime="cusum" if reg else None, calibrate=cal,
                               prewhiten=pw)
            ra = np.flatnonzero(r.regime)
            ra = int(ra[0]) if len(ra) else -1
            end = ra if ra >= 0 else n
            div += int((r.point[:end] != F[i, :end]).sum())
            adiv += int(ra != A[i])
            per += end
        rows.append(dict(window=W, calibrate=cal, regime_test=reg, prewhiten=pw, phi=phi, n_series=R,
                         n_periods_compared=per, point_flag_divergences=div, first_alarm_divergences=adiv))
    return pd.DataFrame(rows)


def by_history(seed=7, reps=300, n=120, window=60):
    rng = np.random.default_rng(seed)
    cnt = {}
    for _ in range(reps):
        y = rng.normal(0, 1, n)
        r = E.run_personal(y, window=window, tau=3.0, regime=None)
        h = 0
        for i in range(n):
            if r.operating[i]:
                c = cnt.setdefault(min(h, window), [0, 0])
                c[0] += 1
                c[1] += int(abs(r.z[i]) > 3)
            if not r.point[i]:
                h += 1
    t = pd.DataFrame([(k, v[0], v[1]) for k, v in sorted(cnt.items())], columns=["history", "n", "flags"])
    t["bin"] = pd.cut(t["history"], [6, 9, 13, 20, 29, 44, 60]).astype(str)
    g = t.groupby("bin", sort=False)[["n", "flags"]].sum().reset_index()
    g["p_flag"] = g["flags"] / g["n"]
    g["per_30"] = 30 * g["p_flag"]
    return g


def ar1_rates(seed=11, reps=200, n=150, window=30):
    rng = np.random.default_rng(seed)
    rows = []
    for phi in (0.0, 0.3, 0.6, 0.84):
        for name, cal, pw in (("fixed", False, False), ("calibrated", True, False), ("calibrated_ar1", True, True)):
            p = r = o = 0
            for _ in range(reps):
                e = rng.normal(0, 1, n)
                y = np.zeros(n)
                y[0] = e[0]
                for i in range(1, n):
                    y[i] = phi * y[i - 1] + np.sqrt(1 - phi * phi) * e[i]
                run = E.run_personal(y, window=window, tau=3.0, regime="cusum", calibrate=cal, prewhiten=pw)
                o += run.operating.sum()
                p += run.point[run.operating].sum()
                r += run.regime[run.operating].sum()
            rows.append({"phi": phi, "version": name, "point_per_30": 30 * p / o, "regime_per_30": 30 * r / o})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", default="results/calibration")
    p.add_argument("--parts", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    a = p.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if 1 in a.parts:
        g = by_history()
        g.to_csv(out / "null_rate_by_history_fixed_tau.csv", index=False)
        print(g.round(4).to_string(index=False))
    if 2 in a.parts:
        v = ar1_rates()
        v.to_csv(out / "null_rates_ar1.csv", index=False)
        print(v.round(3).to_string(index=False))
    if 6 in a.parts:
        c = engine_check()
        c.to_csv(out / "engine_check.csv", index=False)
        print(c.to_string(index=False))
        if (c.point_flag_divergences.sum() + c.first_alarm_divergences.sum()) > 0:
            raise SystemExit("vectorised engine diverges from the detector")
    if 3 in a.parts:
        ex, bins, st = exact_history()
        ex.to_csv(out / "null_rate_by_exact_history.csv", index=False)
        bins.to_csv(out / "null_rate_by_history_bins.csv", index=False)
        st.to_csv(out / "null_rate_steady_state.csv", index=False)
        print(bins.round(4).to_string(index=False))
        print(st.round(4).to_string(index=False))
    if 4 in a.parts:
        ph = phi_estimator()
        ph.to_csv(out / "phi_estimator.csv", index=False)
        print(ph.round(3).to_string(index=False))
    if 5 in a.parts:
        arl = cusum_arl()
        arl.to_csv(out / "cusum_arl.csv", index=False)
        print(arl.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
