"""Agreement between camera-derived intervals and a reference RR series.

The reference (for example a chest strap) is given as RR intervals without
absolute timestamps. Two ways of choosing the reference intervals that
correspond to a camera capture are provided.

``nominal``: both series are assumed to start at the capture start, so the
first ``duration_s`` seconds of the reference (cumulative RR time) are
compared with the first ``duration_s`` seconds of the capture. This needs no
alignment but compares slightly different heartbeats.

``aligned``: the camera beats are aligned with the reference beats
(:func:`camppg.align.align_to_reference`). Reference intervals whose two
bounding beats fall inside the time span the camera searched for beats are
used. This compares the same heartbeats and needs a reliable alignment.
"""
from __future__ import annotations

import numpy as np

from .hrv import hrv_metrics


def reference_beat_times(rr_ms):
    """Beat times in seconds of a reference RR series, first beat at 0."""
    return np.concatenate([[0.0], np.cumsum(np.asarray(rr_ms, float))]) / 1000.0


def nominal_reference_window(rr_ms, duration_s):
    """Mask of reference intervals that end within ``duration_s`` of the start.

    ``duration_s=None`` or ``inf`` selects every interval.
    """
    rr = np.asarray(rr_ms, float)
    if duration_s is None or not np.isfinite(duration_s):
        return np.ones(len(rr), bool)
    end = np.cumsum(rr) / 1000.0
    return end <= duration_s + 1e-9


def aligned_reference_window(rr_ms, offset_s, span_s):
    """Mask of reference intervals inside a camera time span after alignment.

    ``offset_s`` is the camera time of the first reference beat, ``span_s``
    the (start, end) camera time span. Both beats that bound an interval
    must lie inside the span.
    """
    rb = reference_beat_times(rr_ms) + offset_s
    return (rb[:-1] >= span_s[0]) & (rb[1:] <= span_s[1])


def matched_intervals(alignment, cam_rr_ms, cam_valid, ref_rr_ms):
    """Pairs of camera and reference intervals that span the same two beats.

    A pair needs two consecutive camera beats matched to two consecutive
    reference beats. Returns a dict of arrays with the camera interval index,
    the reference interval index, both intervals, the camera validity flag
    and the error (camera minus reference) in ms.
    """
    ci, ri = alignment.cam_idx, alignment.ref_idx
    both = np.flatnonzero((np.diff(ci) == 1) & (np.diff(ri) == 1))
    cidx, ridx = ci[both], ri[both]
    cam = np.asarray(cam_rr_ms, float)[cidx]
    ref = np.asarray(ref_rr_ms, float)[ridx]
    return dict(cam_idx=cidx, ref_idx=ridx, cam_rr=cam, ref_rr=ref,
                cam_valid=np.asarray(cam_valid, bool)[cidx], err=cam - ref)


def matched_hrv(pairs):
    """HRV of camera and reference computed on the same matched beats.

    Only pairs whose camera interval is valid are used, and successive
    differences only between pairs that are neighbours in both series.
    Returns ``(camera_metrics, reference_metrics)`` or ``(None, None)``.
    """
    ok = pairs["cam_valid"]
    if ok.sum() < 5:
        return None, None
    cidx, ridx = pairs["cam_idx"], pairs["ref_idx"]
    # Rebuild contiguous sequences so that a gap in the matching breaks the
    # chain of successive differences.
    adj = np.concatenate([[False], (np.diff(cidx) == 1) & (np.diff(ridx) == 1)])
    cam_m = _metrics_with_breaks(pairs["cam_rr"], ok, adj)
    ref_m = _metrics_with_breaks(pairs["ref_rr"], ok, adj)
    return cam_m, ref_m


def _metrics_with_breaks(rr, valid, adjacent):
    """HRV metrics where successive differences require ``adjacent`` pairs."""
    rr = np.asarray(rr, float)
    good = rr[valid]
    d_ok = valid[1:] & valid[:-1] & adjacent[1:]
    d = np.diff(rr)[d_ok]
    if len(good) < 5:
        return None
    return dict(n_rr=int(len(good)), n_diff=int(len(d)),
                hr=float(60000.0 / good.mean()), mean_rr=float(good.mean()),
                sdnn=float(good.std(ddof=1)),
                rmssd=float(np.sqrt(np.mean(d ** 2))) if len(d) >= 2 else float("nan"),
                pnn50=float(100.0 * np.mean(np.abs(d) > 50.0)) if len(d) >= 2 else float("nan"))


def reference_metrics(rr_ms, mask=None):
    """HRV metrics of the reference intervals selected by ``mask``.

    The reference is used as recorded (no cleaning): successive differences
    are taken between selected intervals that are neighbours.
    """
    rr = np.asarray(rr_ms, float)
    mask = np.ones(len(rr), bool) if mask is None else np.asarray(mask, bool)
    return hrv_metrics(rr, mask)


def agreement(cam, ref):
    """Agreement statistics for paired values (camera minus reference).

    Returns n, mean error (equal to the Bland-Altman bias), SD of the
    differences, 95 % limits of agreement (bias +/- 1.96 SD), mean absolute
    error, median absolute error and the mean of the reference values.
    Pairs with a non-finite value are ignored.
    """
    cam = np.asarray(cam, float)
    ref = np.asarray(ref, float)
    ok = np.isfinite(cam) & np.isfinite(ref)
    d = cam[ok] - ref[ok]
    n = int(len(d))
    if n == 0:
        nan = float("nan")
        return dict(n=0, mean_error=nan, sd_diff=nan, loa_low=nan, loa_high=nan,
                    mae=nan, median_abs_error=nan, mean_ref=nan)
    sd = float(np.std(d, ddof=1)) if n > 1 else float("nan")
    bias = float(np.mean(d))
    return dict(n=n, mean_error=bias, sd_diff=sd, loa_low=bias - 1.96 * sd,
                loa_high=bias + 1.96 * sd, mae=float(np.mean(np.abs(d))),
                median_abs_error=float(np.median(np.abs(d))),
                mean_ref=float(np.mean(ref[ok])))


def bootstrap_ci(cam, ref, n_boot=2000, seed=0, level=0.95):
    """Percentile bootstrap CI of the bias and of the MAE, resampling pairs.

    Returns ``dict(bias_ci_low, bias_ci_high, mae_ci_low, mae_ci_high)``.
    Each pair is one recording, so the interval treats recordings as
    independent units.
    """
    cam = np.asarray(cam, float)
    ref = np.asarray(ref, float)
    ok = np.isfinite(cam) & np.isfinite(ref)
    d = cam[ok] - ref[ok]
    nan = float("nan")
    if len(d) < 3:
        return dict(bias_ci_low=nan, bias_ci_high=nan, mae_ci_low=nan, mae_ci_high=nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bs = d[idx]
    a = (1 - level) / 2 * 100
    b_lo, b_hi = np.percentile(bs.mean(axis=1), [a, 100 - a])
    m_lo, m_hi = np.percentile(np.abs(bs).mean(axis=1), [a, 100 - a])
    return dict(bias_ci_low=float(b_lo), bias_ci_high=float(b_hi),
                mae_ci_low=float(m_lo), mae_ci_high=float(m_hi))
