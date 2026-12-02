"""RR-interval cleaning and time-domain HRV metrics."""
from __future__ import annotations

import numpy as np


def _running_median(x, k=5):
    """Centred running median with windows that shrink at the edges."""
    x = np.asarray(x, float)
    h = k // 2
    return np.array([np.median(x[max(0, i - h):i + h + 1]) for i in range(len(x))])


def clean_rr(rr_ms, lo_ms=300.0, hi_ms=1500.0, max_dev=0.20, k=5):
    """Return a boolean mask of plausible RR intervals.

    An interval is rejected when it lies outside ``lo_ms``-``hi_ms`` or
    deviates by more than ``max_dev`` (20 %) from the running median of
    ``k`` neighbouring intervals. Out-of-range intervals are replaced by the
    global in-range median before the running median is taken.
    """
    rr = np.asarray(rr_ms, float)
    if len(rr) == 0:
        return np.zeros(0, bool)
    ok = np.isfinite(rr) & (rr > lo_ms) & (rr < hi_ms)
    fill = np.median(rr[ok]) if ok.any() else 800.0
    med = _running_median(np.where(ok, rr, fill), k)
    ok &= np.abs(rr - med) / med < max_dev
    return ok


def hrv_metrics(rr_ms, valid=None, min_rr=5):
    """Mean HR, mean RR, SDNN, RMSSD and pNN50 from RR intervals in ms.

    ``valid`` marks usable intervals. Successive differences (RMSSD, pNN50)
    are taken only between intervals that are adjacent in the original
    sequence and both valid, so removing an artefact never creates a spurious
    difference between two intervals that were not neighbours. Returns
    ``None`` when fewer than ``min_rr`` valid intervals remain.
    """
    rr = np.asarray(rr_ms, float)
    valid = np.ones(len(rr), bool) if valid is None else np.asarray(valid, bool)
    good = rr[valid]
    if len(good) < min_rr:
        return None
    d = np.diff(rr)[valid[1:] & valid[:-1]]
    return dict(
        n_rr=int(len(good)),
        n_diff=int(len(d)),
        hr=float(60000.0 / good.mean()),
        mean_rr=float(good.mean()),
        sdnn=float(good.std(ddof=1)),
        rmssd=float(np.sqrt(np.mean(d ** 2))) if len(d) >= 2 else float("nan"),
        pnn50=float(100.0 * np.mean(np.abs(d) > 50.0)) if len(d) >= 2 else float("nan"),
    )
