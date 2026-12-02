"""Comparison methods with the same output schema as the detector.

* ``fixed_baseline``: median and MAD of the first valid periods, never updated.
* ``cumulative_baseline``: median and MAD of all past valid periods.
* ``population_threshold``: one median and MAD for everybody, computed from
  the other people of the data set (leave one person out).
* ``persistence_residual``: residual rule with a persistence forecast, meant
  for heart rate only.

None of these methods detects regime changes, so ``regime_change`` is always
False in their output.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .detector import (
    MAD_SCALE,
    STATE_NORMAL,
    STATE_POINT,
    STATE_WARMUP,
    as_values_and_valid,
    empty_output,
    point_rule,
    robust_center_and_spread,
)


def _finish(out, values):
    if isinstance(values, pd.Series):
        out.index = values.index
    out.attrs["change_points"] = []
    return out


def _score_against(out, x, rows, median, mad, tau, one_sided):
    """Fill the rows in ``rows`` (boolean array) using one median and MAD."""
    z = (x[rows] - median) / (MAD_SCALE * mad)
    flags = np.asarray(point_rule(z, tau, one_sided), dtype=bool)
    out.loc[rows, "baseline_median"] = median
    out.loc[rows, "baseline_mad"] = mad
    out.loc[rows, "z"] = z
    out.loc[rows, "point_flag"] = flags
    out.loc[rows, "state"] = np.where(flags, STATE_POINT, STATE_NORMAL)


def fixed_baseline(values, valid=None, n_ref=30, tau=3.0, one_sided=None,
                   mad_floor_frac=0.01, mad_floor_abs=1e-6, calibrate=False):
    """Baseline from the first ``n_ref`` valid periods, never updated.

    The reference periods themselves are reported as ``warmup`` and are not
    scored. If the series has fewer than ``n_ref`` valid periods, nothing is
    scored.
    """
    x, ok = as_values_and_valid(values, valid)
    out = empty_output(len(x))
    out.loc[ok, "value"] = x[ok]
    valid_pos = np.flatnonzero(ok)
    ref_pos = valid_pos[:n_ref]
    out.loc[ok, "state"] = STATE_WARMUP
    if len(ref_pos) < n_ref or n_ref < 1:
        return _finish(out, values)
    median, mad = robust_center_and_spread(x[ref_pos], mad_floor_frac, mad_floor_abs)
    rows = ok.copy()
    rows[: ref_pos[-1] + 1] = False
    _score_against(out, x, rows, median, mad, tau, one_sided)
    if calibrate:  # z becomes the history-size equivalent score (see pbdetect.calibration)
        from . import calibration
        zc = calibration.equivalent_score(out.loc[rows, "z"].to_numpy(dtype=float), n_ref)
        flags = np.asarray(point_rule(zc, tau, one_sided), dtype=bool)
        out.loc[rows, "z"] = zc
        out.loc[rows, "point_flag"] = flags
        out.loc[rows, "state"] = np.where(flags, STATE_POINT, STATE_NORMAL)
    return _finish(out, values)


def cumulative_baseline(values, valid=None, n_min=7, tau=3.0, one_sided=None,
                        mad_floor_frac=0.01, mad_floor_abs=1e-6, calibrate=False):
    """Baseline from all valid periods before t (expanding window).

    Every past valid period enters the baseline, flagged or not.
    """
    x, ok = as_values_and_valid(values, valid)
    out = empty_output(len(x))
    out.loc[ok, "value"] = x[ok]
    past = []
    medians = np.full(len(x), np.nan)
    mads = np.full(len(x), np.nan)
    hist = np.zeros(len(x), dtype=int)
    for t in np.flatnonzero(ok):
        if len(past) >= n_min:
            medians[t], mads[t] = robust_center_and_spread(past, mad_floor_frac, mad_floor_abs)
            hist[t] = len(past)
        past.append(x[t])
    scored = np.isfinite(medians)
    z = np.full(len(x), np.nan)
    z[scored] = (x[scored] - medians[scored]) / (MAD_SCALE * mads[scored])
    if calibrate:  # z becomes the history-size equivalent score (see pbdetect.calibration)
        from . import calibration
        for t in np.flatnonzero(scored):
            z[t] = float(calibration.equivalent_score(z[t], int(hist[t])))
    flags = np.zeros(len(x), dtype=bool)
    flags[scored] = point_rule(z[scored], tau, one_sided)
    out["baseline_median"] = medians
    out["baseline_mad"] = mads
    out["z"] = z
    out["point_flag"] = flags
    out.loc[ok & ~scored, "state"] = STATE_WARMUP
    out.loc[scored, "state"] = np.where(flags[scored], STATE_POINT, STATE_NORMAL)
    return _finish(out, values)


def population_threshold(values, pop_median, pop_mad, valid=None, tau=3.0,
                         one_sided=None, mad_floor_frac=0.01, mad_floor_abs=1e-6):
    """Single population threshold.

    ``pop_median`` and ``pop_mad`` (unscaled MAD) must come from the other
    people of the data set, see ``leave_one_out_population_stats``. Every
    valid period is scored, there is no warm-up.
    """
    x, ok = as_values_and_valid(values, valid)
    out = empty_output(len(x))
    out.loc[ok, "value"] = x[ok]
    pop_median = float(pop_median)
    mad = max(float(pop_mad), mad_floor_frac * abs(pop_median), mad_floor_abs)
    if not np.isfinite(pop_median) or not np.isfinite(mad):
        raise ValueError("pop_median and pop_mad must be finite")
    _score_against(out, x, ok, pop_median, mad, tau, one_sided)
    return _finish(out, values)


def leave_one_out_population_stats(series_by_person):
    """Median and unscaled MAD of the pooled values of all other people.

    Parameters
    ----------
    series_by_person : dict
        person id -> 1-D array of per-period values (NaN allowed).

    Returns
    -------
    dict
        person id -> (median, mad) computed without that person.

    Note: the other people's whole series are used, including periods that
    are in the future of the evaluated period. This favours the comparison
    method and does not affect the personal-baseline detector.
    """
    clean = {}
    for person, series in series_by_person.items():
        arr = np.asarray(series, dtype=float)
        clean[person] = arr[np.isfinite(arr)]
    stats = {}
    for person in clean:
        others = [v for p, v in clean.items() if p != person and len(v) > 0]
        if not others:
            raise ValueError("at least two people with valid values are required")
        pooled = np.concatenate(others)
        median = float(np.median(pooled))
        stats[person] = (median, float(np.median(np.abs(pooled - median))))
    return stats


def persistence_residual(values, valid=None, delta=15.0, k=1, w=1):
    """Residual rule with a persistence forecast (heart rate).

    The forecast for period t is the value of period t-1. A period exceeds
    when |x_t - x_{t-1}| > delta. The alert is raised at t when at least
    ``k`` of the last ``w`` periods (t included) exceed. A period whose
    predecessor is missing has no residual and does not exceed.

    Output mapping: ``baseline_median`` holds the forecast x_{t-1},
    ``baseline_mad`` is NaN and ``z`` is the residual divided by ``delta``
    (so the single-period rule is |z| > 1).
    """
    if delta <= 0 or not 1 <= k <= w:
        raise ValueError("delta must be positive and 1 <= k <= w")
    x, ok = as_values_and_valid(values, valid)
    n = len(x)
    out = empty_output(n)
    out.loc[ok, "value"] = x[ok]
    has_residual = np.zeros(n, dtype=bool)
    if n > 1:
        has_residual[1:] = ok[1:] & ok[:-1]
    forecast = np.full(n, np.nan)
    forecast[1:] = np.where(has_residual[1:], x[:-1], np.nan)
    residual = np.where(has_residual, x - forecast, np.nan)
    exceed = has_residual & (np.abs(np.where(has_residual, residual, 0.0)) > delta)
    counts = pd.Series(exceed.astype(int)).rolling(w, min_periods=1).sum().to_numpy()
    flags = has_residual & (counts >= k)
    out["baseline_median"] = forecast
    out["z"] = residual / delta
    out["point_flag"] = flags
    out.loc[ok & ~has_residual, "state"] = STATE_WARMUP
    out.loc[has_residual, "state"] = np.where(flags[has_residual], STATE_POINT, STATE_NORMAL)
    return _finish(out, values)
