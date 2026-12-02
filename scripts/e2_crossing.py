"""Magnitude at which the mean detection curve of E2 crosses 0.8, by linear interpolation.

Reads results/e2/e2_summary.csv and e2_min_detectable.csv. For every dataset, indicator, method, threshold and
duration, the mean detection rate over people is taken as a function of the simulated magnitude (robust SD
of the person) and the first magnitude where it reaches --target is found by linear interpolation between
the two grid points that bracket the first upward crossing. If the curve is already at or above the target
at the smallest magnitude, that magnitude is reported (flag at_grid_min); if it never reaches the target,
the value is empty (flag not_reached). The value in the indicator unit is the crossing times the median
robust SD of the people (same convention as e2_min_detectable.csv). The same crossing computed on the coarse
grid (0.5, 1, 1.5, 2, 3, 4, 6) is given for comparison, together with the false alerts on
the original series and the budget flags of e2_min_detectable.csv. Writes results/e2/e2_crossing_08.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["dataset", "indicator", "method", "threshold_kind", "threshold", "duration"]
COARSE = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def crossing(mag, det, target):
    mag, det = np.asarray(mag, float), np.asarray(det, float)
    ok = np.isfinite(det)
    mag, det = mag[ok], det[ok]
    if len(det) == 0:
        return np.nan, "no_data"
    if det[0] >= target:
        return float(mag[0]), "at_grid_min"
    for i in range(1, len(det)):
        if det[i] >= target > det[i - 1]:
            return float(mag[i - 1] + (target - det[i - 1]) * (mag[i] - mag[i - 1]) / (det[i] - det[i - 1])), "ok"
    return np.nan, "not_reached"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--e2-dir", default=str(ROOT / "results/e2"))
    p.add_argument("--target", type=float, default=0.8)
    a = p.parse_args()
    d = Path(a.e2_dir)
    s = pd.read_csv(d / "e2_summary.csv")
    md = pd.read_csv(d / "e2_min_detectable.csv")
    rows = []
    for key, g in s.groupby(KEYS, sort=False):
        g = g.sort_values("magnitude")
        x, f = crossing(g.magnitude, g.detection_rate_mean, a.target)
        gc = g[g.magnitude.round(3).isin(COARSE)]
        xc, fc = crossing(gc.magnitude, gc.detection_rate_mean, a.target)
        rows.append({**dict(zip(KEYS, key)), "crossing_robust_sd": x, "crossing_flag": f,
                     "crossing_robust_sd_coarse_grid": xc, "crossing_flag_coarse_grid": fc})
    out = pd.DataFrame(rows)
    keep = KEYS + ["fa30_clean_mean", "fa30_clean_ci_high", "within_fa_budget", "selected_for_budget",
                   "min_detectable_scaled_mad", "unit_scaled_mad_median", "unit_scaled_mad_q1", "unit_scaled_mad_q3",
                   "unit"]
    out = out.merge(md[keep], on=KEYS, how="left")
    out["crossing_in_unit"] = out.crossing_robust_sd * out.unit_scaled_mad_median
    out["crossing_in_unit_coarse_grid"] = out.crossing_robust_sd_coarse_grid * out.unit_scaled_mad_median
    out["min_detectable_in_unit"] = out.min_detectable_scaled_mad * out.unit_scaled_mad_median
    out.to_csv(d / "e2_crossing_08.csv", index=False)
    sel = out[out.selected_for_budget & (out.duration == 3)]
    print(sel[["dataset", "indicator", "method", "threshold", "fa30_clean_mean", "min_detectable_scaled_mad",
               "crossing_robust_sd", "crossing_robust_sd_coarse_grid", "crossing_in_unit", "unit"]]
          .round(2).to_string(index=False))


if __name__ == "__main__":
    main()
