"""Evaluation measures for the detector and for the variability analysis.

Detection measures work on boolean arrays aligned by period: ``flags`` (the
alerts of a method) and ``mask`` (ground truth of injected periods, from
``pbdetect.inject``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .detector import MAD_SCALE


def _bool(a):
    return np.asarray(a, dtype=bool)


def episodes_from_mask(mask):
    """List of (start, end_exclusive) for each run of True in ``mask``."""
    m = _bool(mask).astype(int)
    edges = np.diff(np.concatenate(([0], m, [0])))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def detection_rate(flags, mask):
    """Fraction of injected episodes with at least one flagged period inside.

    Returns NaN when the mask has no episode.
    """
    flags = _bool(flags)
    episodes = episodes_from_mask(mask)
    if not episodes:
        return float("nan")
    hit = sum(bool(flags[s:e].any()) for s, e in episodes)
    return hit / len(episodes)


def false_alerts_per_30(flags, mask=None, evaluable=None, guard=0, per=30):
    """False alerts per ``per`` periods, counted only on non-injected periods.

    Parameters
    ----------
    flags : boolean array
        Alerts of the method.
    mask : boolean array, optional
        Injected periods, which are left out. None means nothing was injected.
    evaluable : boolean array, optional
        Periods that count in the denominator, for example the periods where
        the method was operating (state not ``missing`` or ``warmup``). By
        default every non-injected period counts.
    guard : int
        Number of periods after each episode that are also left out.
    per : int
        Length of the reference interval (30 periods by default).

    Returns NaN when no period is left to evaluate.
    """
    flags = _bool(flags)
    keep = np.ones(len(flags), dtype=bool)
    if mask is not None:
        mask = _bool(mask)
        keep &= ~mask
        if guard > 0:
            for _, end in episodes_from_mask(mask):
                keep[end:end + guard] = False
    if evaluable is not None:
        keep &= _bool(evaluable)
    n = int(keep.sum())
    if n == 0:
        return float("nan")
    return float(flags[keep].sum()) * per / n


def detection_delay(flags, change_index, horizon=None):
    """Periods between a step change and the first alert at or after it.

    ``flags`` is usually the ``regime_change`` column. A flag at
    ``change_index`` itself gives a delay of 0. Returns NaN when there is no
    alert at or after the change, or none within ``horizon`` periods.
    """
    flags = _bool(flags)
    after = np.flatnonzero(flags[change_index:])
    if len(after) == 0:
        return float("nan")
    delay = int(after[0])
    if horizon is not None and delay > horizon:
        return float("nan")
    return float(delay)


def alert_rate_per_block(flags, blocks, evaluable=None, per=30):
    """Alert rate per calendar block.

    Parameters
    ----------
    flags : boolean array
        Alerts of the method.
    blocks : int or array-like
        Either a block length in periods (consecutive blocks 0, 1, 2, ...),
        or one label per period (for example "2025-03" for month by month).
    evaluable : boolean array, optional
        Periods that count. By default all periods count.
    per : int
        The rate is expressed per ``per`` periods.

    Returns
    -------
    pandas.DataFrame
        Columns block, n_periods, n_alerts, rate. Blocks keep their order of
        first appearance. ``rate`` is NaN for a block without periods.
    """
    flags = _bool(flags)
    n = len(flags)
    if np.isscalar(blocks):
        if int(blocks) < 1:
            raise ValueError("block length must be >= 1")
        labels = np.arange(n) // int(blocks)
    else:
        labels = np.asarray(blocks)
        if len(labels) != n:
            raise ValueError("blocks must have one label per period")
    keep = np.ones(n, dtype=bool) if evaluable is None else _bool(evaluable)
    frame = pd.DataFrame({"block": labels, "keep": keep, "alert": flags & keep})
    grouped = frame.groupby("block", sort=False).agg(
        n_periods=("keep", "sum"), n_alerts=("alert", "sum")
    ).reset_index()
    grouped["n_periods"] = grouped["n_periods"].astype(int)
    grouped["n_alerts"] = grouped["n_alerts"].astype(int)
    grouped["rate"] = np.where(
        grouped["n_periods"] > 0,
        grouped["n_alerts"] * per / grouped["n_periods"].where(grouped["n_periods"] > 0),
        np.nan,
    )
    return grouped


# Within-person and between-person variability -----------------------------

def _clean_groups(groups):
    """Dict person -> finite values, dropping people without valid values."""
    if not isinstance(groups, dict):
        groups = dict(enumerate(groups))
    clean = {}
    for person, series in groups.items():
        arr = np.asarray(series, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) > 0:
            clean[person] = arr
    return clean


def icc_oneway(groups):
    """ICC(1,1) from a one-way random-effects ANOVA with unbalanced groups.

    ICC = (MSB - MSW) / (MSB + (n0 - 1) * MSW), where
    n0 = (N - sum(n_i^2) / N) / (k - 1), k is the number of people and N the
    total number of valid periods.

    Parameters
    ----------
    groups : dict or sequence
        person id -> 1-D array of per-period values (NaN ignored).

    Returns
    -------
    dict with keys icc, msb, msw, n0, k, n_total. ``icc`` is NaN when there
    are fewer than two people or no within-person replication.
    """
    clean = _clean_groups(groups)
    k = len(clean)
    sizes = np.array([len(v) for v in clean.values()], dtype=float)
    n_total = float(sizes.sum()) if k else 0.0
    result = {"icc": float("nan"), "msb": float("nan"), "msw": float("nan"),
              "n0": float("nan"), "k": k, "n_total": int(n_total)}
    if k < 2 or n_total <= k:
        return result
    means = np.array([v.mean() for v in clean.values()])
    grand = sum(v.sum() for v in clean.values()) / n_total
    ss_between = float(np.sum(sizes * (means - grand) ** 2))
    ss_within = float(sum(np.sum((v - v.mean()) ** 2) for v in clean.values()))
    msb = ss_between / (k - 1)
    msw = ss_within / (n_total - k)
    n0 = (n_total - np.sum(sizes ** 2) / n_total) / (k - 1)
    denom = msb + (n0 - 1) * msw
    result.update(msb=msb, msw=msw, n0=float(n0))
    if denom > 0:
        result["icc"] = (msb - msw) / denom
    return result


def within_person_cv(groups):
    """Coefficient of variation of each person (sample SD / mean).

    Returns a pandas Series indexed by person. People with fewer than two
    valid values or a zero mean get NaN.
    """
    out = {}
    for person, v in _clean_groups(groups).items():
        mean = v.mean()
        out[person] = v.std(ddof=1) / abs(mean) if len(v) > 1 and mean != 0 else np.nan
    return pd.Series(out, dtype=float, name="within_cv")


def between_person_cv(groups):
    """CV of the person means (sample SD of the means / mean of the means)."""
    means = np.array([v.mean() for v in _clean_groups(groups).values()])
    if len(means) < 2 or means.mean() == 0:
        return float("nan")
    return float(means.std(ddof=1) / abs(means.mean()))


def relative_mad(groups, scaled=False):
    """Relative MAD of each person: MAD / |median|.

    With ``scaled=True`` the MAD is multiplied by 1.4826. Returns a pandas
    Series indexed by person, NaN for a zero median.
    """
    out = {}
    for person, v in _clean_groups(groups).items():
        median = np.median(v)
        mad = np.median(np.abs(v - median)) * (MAD_SCALE if scaled else 1.0)
        out[person] = mad / abs(median) if median != 0 else np.nan
    return pd.Series(out, dtype=float, name="relative_mad")


def variability_summary(groups):
    """Within-person versus between-person variability of one indicator.

    Returns a dict with the ICC(1,1), the number of people and periods, the
    median within-person CV, the between-person CV and the median relative
    MAD. Per-person values are available from the individual functions.
    """
    icc = icc_oneway(groups)
    return {
        "n_people": icc["k"],
        "n_periods": icc["n_total"],
        "icc": icc["icc"],
        "within_cv_median": float(within_person_cv(groups).median()),
        "between_cv": between_person_cv(groups),
        "relative_mad_median": float(relative_mad(groups).median()),
    }
