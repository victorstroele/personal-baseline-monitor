"""Tests of the history-size calibration and of the AR(1) prewhitening. Synthetic noise only."""
import numpy as np
import pytest

from pbdata import evaluation as E
from pbdetect import calibration as cal
from pbdetect.detector import DetectorConfig, PersonalBaselineDetector


def test_table_monotone_and_above_nominal():
    for tau in (2.0, 2.5, 3.0, 3.5, 4.0):
        v = [cal.calibrated_tau(tau, h) for h in range(7, 61)]
        assert all(a >= b for a, b in zip(v, v[1:]))
        assert v[-1] > tau
    assert cal.calibrated_tau(3.0, 500) == cal.calibrated_tau(3.0, 60)
    with pytest.raises(ValueError):
        cal.calibrated_tau(3.0, 6)
    with pytest.raises(ValueError):
        cal.calibrated_tau(5.0, 30)


def test_default_config_is_unchanged_by_new_options():
    rng = np.random.default_rng(0)
    x = rng.normal(60, 3, 200)
    a = PersonalBaselineDetector(DetectorConfig()).run(x)
    b = PersonalBaselineDetector(DetectorConfig(calibrate=False, prewhiten=False)).run(x)
    assert a.equals(b)


def _rates(calibrate, prewhiten, phi, seed, reps=120, n=150):
    rng = np.random.default_rng(seed)
    p = r = o = 0
    for _ in range(reps):
        e = rng.normal(0, 1, n)
        y = np.zeros(n)
        y[0] = e[0]
        for i in range(1, n):
            y[i] = phi * y[i - 1] + np.sqrt(1 - phi * phi) * e[i]
        run = E.run_personal(y, window=30, tau=3.0, regime="cusum", calibrate=calibrate, prewhiten=prewhiten)
        o += run.operating.sum()
        p += run.point[run.operating].sum()
        r += run.regime[run.operating].sum()
    return 30 * p / o, 30 * r / o


def test_calibration_restores_nominal_point_rate_on_gaussian_noise():
    raw_point, _ = _rates(False, False, 0.0, 1)
    cal_point, _ = _rates(True, False, 0.0, 1)
    assert raw_point > 0.4  # the uncalibrated rule is several times the nominal 0.081 per 30
    assert cal_point < 0.16


def test_prewhitening_removes_regime_alerts_caused_by_autocorrelation():
    _, reg_cal = _rates(True, False, 0.84, 2)
    _, reg_pw = _rates(True, True, 0.84, 2)
    assert reg_cal > 0.25
    assert reg_pw < 0.12


def test_method_names():
    assert E.personal(30, "cusum").name == "personal_w30_cusum"
    assert E.personal(30, "cusum", calibrate=True).name == "personal_w30_cusum_cal"
    assert E.personal(30, "cusum", calibrate=True, prewhiten=True).name == "personal_w30_cusum_cal_pw"
    assert E.personal(30, None, calibrate=True, prewhiten=True).name == "personal_w30_none_cal"


def test_equivalent_score_matches_calibrated_threshold():
    for h in (7, 20, 60):
        for tau in (2.0, 3.0, 4.0):
            c = cal.calibrated_tau(tau, h)
            assert abs(float(cal.equivalent_score(c * 1.001, h))) > tau
            assert abs(float(cal.equivalent_score(-c * 0.999, h))) < tau


def test_calibrated_cumulative_baseline_null_rate():
    from pbdetect import baselines
    rng = np.random.default_rng(3)
    raw = calb = n = 0
    for _ in range(150):
        y = rng.normal(0, 1, 60)
        a = baselines.cumulative_baseline(y, tau=3.0)
        b = baselines.cumulative_baseline(y, tau=3.0, calibrate=True)
        s = a["state"].isin(["normal", "point"])
        n += s.sum(); raw += a["point_flag"].sum(); calb += b["point_flag"].sum()
    assert 30 * raw / n > 0.3
    assert 30 * calb / n < 0.2
