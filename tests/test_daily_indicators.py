"""Reading the public per-night file of subject B (format of the Zenodo deposit) on a SYNTHETIC fixture."""
from __future__ import annotations

import numpy as np
import pandas as pd

import pbdata
from pbdata import samsung_health


def _write_synthetic_daily(folder, n=40, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n, freq="D").date.astype(str)
    hr = np.round(rng.normal(58, 2, n), 2)
    n_hr = rng.integers(3, 12, n)
    rmssd = np.round(rng.normal(45, 6, n), 2)
    n_hrv = rng.integers(5, 900, n)
    hr[5] = np.nan
    rmssd[:10] = np.nan
    d = pd.DataFrame({"date": dates, "resting_hr_bpm": hr, "n_hr_samples": n_hr,
                      "rmssd_median_ms": rmssd, "n_hrv_windows": n_hrv})
    folder.mkdir(parents=True)
    d.to_csv(folder / "daily_indicators.csv", index=False)
    return d


def test_daily_indicators_file_is_read(tmp_path):
    d = _write_synthetic_daily(tmp_path / "synthetic_root" / "subject_b")
    tidy = pbdata.load_dataset("subject_b", tmp_path / "synthetic_root", min_hr_samples=6)
    hr = tidy[tidy.indicator == "resting_hr_bpm"]
    rm = tidy[tidy.indicator == "rmssd_median_ms"]
    exp_hr = d[d.resting_hr_bpm.notna() & (d.n_hr_samples >= 6)]
    exp_rm = d[d.rmssd_median_ms.notna() & (d.n_hrv_windows >= 20)]
    assert len(hr) == len(exp_hr) and len(rm) == len(exp_rm)
    np.testing.assert_allclose(hr.value.to_numpy(), exp_hr.resting_hr_bpm.to_numpy())
    assert set(tidy.person_id) == {"B"}
    assert list(tidy.columns) == ["person_id", "period", "indicator", "value", "n_samples"]


def test_stricter_minimum_removes_nights(tmp_path):
    _write_synthetic_daily(tmp_path / "subject_b")
    a = samsung_health.load(tmp_path / "subject_b", min_hr_samples=6)
    b = samsung_health.load(tmp_path / "subject_b", min_hr_samples=10)
    assert (b.indicator == "resting_hr_bpm").sum() < (a.indicator == "resting_hr_bpm").sum()
