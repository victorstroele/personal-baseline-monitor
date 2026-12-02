#!/usr/bin/env python3
"""Variance model of the effect of smartphone-camera RMSSD error on the smallest detectable deviation.

No new measurement: the model combines two numbers that are already in results/.

- sigma_bio, the day-to-day biological variation of nightly RMSSD, taken as the median over people of the
  robust SD (1.4826 * MAD) in results/e1/e1_summary.csv (column scaled_mad_median) for LifeSnaps
  ``rmssd_median_ms`` and subject B ``rmssd_median_ms``.
- sd_err, the SD of the camera-minus-strap RMSSD differences on the Welltory PPG recordings, from
  results/e7_welltory/summary.csv (variant ``dejitter``, window ``aligned``, duration ``full``, metric
  ``rmssd``), for all recordings, those that pass the quality gate, and those that pass it at every duration.

With n captures averaged per period, sigma_total = sqrt(sigma_bio^2 + sd_err^2 / n) and the inflation factor
of the smallest detectable deviation is sigma_total / sigma_bio. A deviation of 4 robust SD is reported in ms
with and without the camera error. Writes results/diagnostic/camera_variance_model.csv.

Usage (from the repository root): python3 scripts/camera_variance_model.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [("lifesnaps", "rmssd_median_ms", "LifeSnaps nightly RMSSD (median over people of the robust SD)"),
           ("subject_b", "rmssd_median_ms", "Subject B nightly RMSSD")]
SUBSETS = ["all", "gate_pass", "gate_pass_all_durations"]
N_CAPTURES = [1, 3, 7]
K_SD = 4.0


def main(argv=None) -> pd.DataFrame:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--e1-summary", default=str(ROOT / "results/e1/e1_summary.csv"))
    p.add_argument("--e7-summary", default=str(ROOT / "results/e7_welltory/summary.csv"))
    p.add_argument("--out", default=str(ROOT / "results/diagnostic/camera_variance_model.csv"))
    a = p.parse_args(argv)
    e1 = pd.read_csv(a.e1_summary)
    e7 = pd.read_csv(a.e7_summary, dtype={"duration": str})
    e7 = e7[(e7.variant == "dejitter") & (e7.window == "aligned") & (e7.duration == "full") & (e7.metric == "rmssd")]
    rows = []
    for ds, ind, label in SOURCES:
        sigma_bio = float(e1.loc[(e1.dataset == ds) & (e1.indicator == ind), "scaled_mad_median"].iloc[0])
        for subset in SUBSETS:
            sd_err = float(e7.loc[e7.subset == subset, "sd_diff"].iloc[0])
            for n in N_CAPTURES:
                total = float(np.sqrt(sigma_bio ** 2 + sd_err ** 2 / n))
                rows.append(dict(biological_variation=label, sigma_bio_ms=sigma_bio, camera_subset=subset,
                                 camera_error_sd_ms=sd_err, captures_averaged=n, sigma_total_ms=total,
                                 inflation_factor=total / sigma_bio,
                                 deviation_4sd_without_camera_ms=K_SD * sigma_bio,
                                 deviation_4sd_with_camera_ms=K_SD * total))
    out = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(out.round(3).to_string(index=False))
    return out


if __name__ == "__main__":
    main()
