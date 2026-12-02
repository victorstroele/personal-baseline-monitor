"""Supplementary numbers quoted in the article, read from existing CSVs, no new computation.

Block "history_rmssd": E3 (results/e3/e3_detection_summary.csv), detection of a simulated deviation of 4 robust
SD lasting 3 periods, by number of values in the history (7 to 60), LifeSnaps RMSSD indicators, rolling
window 30 and 60 calibrated with AR(1) innovations, rolling 30 calibrated, cumulative calibrated and the
conventional rolling 30. Block "population_vs_personal": E2 (results/e2/e2_summary.csv,
e2_false_alerts_summary.csv, e2_min_detectable.csv), Baigutanova, leave-one-out population threshold against
the rolling baseline calibrated with AR(1) innovations, tau 3, duration 3, magnitudes 3, 4 and 6, detection
and false alerts per 30 periods on the original series, and the smallest detectable deviation within the
budget. Writes results/extra_numbers.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def main():
    rows = []
    e3 = pd.read_csv(RES / "e3/e3_detection_summary.csv")
    meths = ["personal_w30_cusum_cal_pw", "personal_w60_cusum_cal_pw", "personal_w30_cusum_cal",
             "cumulative_baseline_cal", "personal_w30_cusum"]
    s = e3[(e3.dataset == "lifesnaps") & e3.indicator.isin(["rmssd_median_ms", "rmssd_daily_ms"])
           & (e3.magnitude == 4) & (e3.duration == 3) & e3.method.isin(meths)]
    for _, r in s.sort_values(["indicator", "method", "history"]).iterrows():
        rows.append(dict(block="history_rmssd", source="results/e3/e3_detection_summary.csv", dataset=r.dataset,
                         indicator=r.indicator, method=r.method, threshold=3.0, magnitude=4.0, duration=3,
                         history=int(r.history), quantity="detection_rate", value=r.detection_rate_mean,
                         ci_low=r.detection_rate_ci_low, ci_high=r.detection_rate_ci_high,
                         n_people=int(r.n_people_detection_rate)))
    e2 = pd.read_csv(RES / "e2/e2_summary.csv")
    fa = pd.read_csv(RES / "e2/e2_false_alerts_summary.csv")
    md = pd.read_csv(RES / "e2/e2_min_detectable.csv")
    pm = ["population_threshold", "personal_w30_cusum_cal_pw"]
    for ind in ("hr_low_daytime_bpm", "rmssd_median_ms"):
        for m in pm:
            for mag in (3.0, 4.0, 6.0):
                r = e2[(e2.dataset == "baigutanova") & (e2.indicator == ind) & (e2.method == m)
                       & np.isclose(e2.threshold, 3.0) & (e2.duration == 3) & np.isclose(e2.magnitude, mag)]
                if len(r):
                    r = r.iloc[0]
                    rows.append(dict(block="population_vs_personal", source="results/e2/e2_summary.csv",
                                     dataset="baigutanova", indicator=ind, method=m, threshold=3.0, magnitude=mag,
                                     duration=3, history=np.nan, quantity="detection_rate",
                                     value=r.detection_rate_mean, ci_low=r.detection_rate_ci_low,
                                     ci_high=r.detection_rate_ci_high, n_people=int(r.n_people_detection_rate)))
            r = fa[(fa.dataset == "baigutanova") & (fa.indicator == ind) & (fa.method == m)
                   & np.isclose(fa.threshold, 3.0)].iloc[0]
            rows.append(dict(block="population_vs_personal", source="results/e2/e2_false_alerts_summary.csv",
                             dataset="baigutanova", indicator=ind, method=m, threshold=3.0, magnitude=np.nan,
                             duration=np.nan, history=np.nan, quantity="false_alerts_per_30_mean",
                             value=r.fa30_clean_mean, ci_low=r.fa30_clean_ci_low, ci_high=r.fa30_clean_ci_high,
                             n_people=int(r.n_people_fa30_clean)))
            rows.append(dict(block="population_vs_personal", source="results/e2/e2_false_alerts_summary.csv",
                             dataset="baigutanova", indicator=ind, method=m, threshold=3.0, magnitude=np.nan,
                             duration=np.nan, history=np.nan, quantity="false_alerts_per_30_median",
                             value=r.fa30_clean_median, ci_low=np.nan, ci_high=np.nan,
                             n_people=int(r.n_people_fa30_clean)))
            r = md[(md.dataset == "baigutanova") & (md.indicator == ind) & (md.method == m) & (md.duration == 3)
                   & md.selected_for_budget]
            if len(r):
                r = r.iloc[0]
                for q, v in (("min_detectable_robust_sd", r.min_detectable_scaled_mad),
                             ("min_detectable_in_unit", r.min_detectable_in_unit_median),
                             ("selected_tau", r.threshold), ("false_alerts_per_30_at_selected_tau",
                                                             r.fa30_clean_mean)):
                    rows.append(dict(block="population_vs_personal", source="results/e2/e2_min_detectable.csv",
                                     dataset="baigutanova", indicator=ind, method=m, threshold=r.threshold,
                                     magnitude=np.nan, duration=3, history=np.nan, quantity=q, value=v,
                                     ci_low=np.nan, ci_high=np.nan, n_people=np.nan))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "extra_numbers.csv", index=False)
    print(out.drop(columns=["source"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
