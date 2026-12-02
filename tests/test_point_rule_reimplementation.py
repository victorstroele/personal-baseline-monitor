"""Software test: a second, minimal implementation of the point rule in plain numpy, written without the
detector's code, must flag exactly the same periods as ``PersonalBaselineDetector`` (no regime test).

Covers the fixed threshold and the threshold calibrated by history size (table read directly from the JSON
file), windows 30 and 60, missing periods, and series smooth enough for the MAD floor (1 % of the median) to
bind. Zero divergences are required.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from pbdetect.detector import DetectorConfig, PersonalBaselineDetector

TABLE = json.loads((Path(__file__).resolve().parents[1] / "src/pbdetect/tau_calibration.json").read_text())


def threshold(tau, h, calibrate):
    if not calibrate:
        return tau
    nom = np.asarray(TABLE["nominal_taus"], float)
    col = min(h, TABLE["h_max"]) - TABLE["h_min"]
    return float(np.interp(tau, nom, [TABLE["tau"][str(t)][col] for t in TABLE["nominal_taus"]]))


def point_rule_reference(x, window, tau=3.0, n_min=7, calibrate=False):
    """Flags and z of the point rule. History = last `window` accepted values, flagged values excluded."""
    hist, flags, zs = [], np.zeros(len(x), bool), np.full(len(x), np.nan)
    for t, v in enumerate(x):
        if not np.isfinite(v):
            continue
        if len(hist) < n_min:
            hist.append(v)
            continue
        h = np.asarray(hist[-window:])
        m = np.median(h)
        d = max(np.median(np.abs(h - m)), 0.01 * abs(m), 1e-6)
        z = (v - m) / (1.4826 * d)
        zs[t] = z
        if abs(z) > threshold(tau, len(h), calibrate):
            flags[t] = True
        else:
            hist.append(v)
    return flags, zs


def series(rng, kind, n=150):
    if kind == "iid":
        x = rng.normal(0, 1, n)
    elif kind == "level":
        x = rng.normal(60, 3, n)
    elif kind == "smooth":  # MAD floor binds often (sd 0.3 around 60)
        x = np.round(rng.normal(60, 0.3, n), 1)
    else:  # heavy tails
        x = 50 + 5 * rng.standard_t(3, n)
    x[rng.random(n) < 0.1] = np.nan
    return x


@pytest.mark.parametrize("window", [30, 60])
@pytest.mark.parametrize("calibrate", [False, True])
@pytest.mark.parametrize("tau", [2.5, 3.0])
def test_second_implementation_matches_detector(window, calibrate, tau):
    rng = np.random.default_rng(1000 + window + 10 * int(calibrate) + int(10 * tau))
    divergences = periods = 0
    for i in range(60):
        x = series(rng, ("iid", "level", "smooth", "heavy")[i % 4])
        cfg = DetectorConfig(window=window, tau=tau, regime=None, calibrate=calibrate)
        out = PersonalBaselineDetector(cfg).run(x)
        f_ref, z_ref = point_rule_reference(x, window, tau, calibrate=calibrate)
        divergences += int((out["point_flag"].to_numpy() != f_ref).sum())
        z_det = out["z"].to_numpy()
        assert np.array_equal(np.isnan(z_det), np.isnan(z_ref))
        assert np.allclose(z_det[~np.isnan(z_det)], z_ref[~np.isnan(z_ref)], rtol=0, atol=1e-12)
        periods += len(x)
    assert divergences == 0, f"{divergences} divergent flags in {periods} periods"
