"""Timestamp handling, resampling and filtering of a camera PPG channel."""
from __future__ import annotations

import numpy as np
from scipy import interpolate, ndimage, signal


def sort_frames(t_s, channels):
    """Drop rows with a non-finite timestamp and sort frames by time.

    ``channels`` has shape (n_frames, n_channels). Non-finite channel values
    are kept here and handled per channel by :func:`sanitize_series`.
    """
    t = np.asarray(t_s, float).ravel()
    ch = np.asarray(channels, float)
    if ch.ndim == 1:
        ch = ch[:, None]
    if ch.shape[0] != t.shape[0]:
        raise ValueError("t_s and channels must have the same number of rows")
    keep = np.isfinite(t)
    t, ch = t[keep], ch[keep]
    order = np.argsort(t, kind="stable")
    return t[order], ch[order]


def dejitter_timestamps(t_s, window=9):
    """Estimate regular capture times from jittered frame timestamps.

    Some apps stamp a frame when it is delivered to the application rather
    than when the sensor exposed it. Delivery jitter then shows up as steps
    of 1 ms followed by steps of 60 ms although the sensor ran at a fixed
    rate. The function writes each timestamp as ``k * T + r_k``, with ``T``
    the median frame step and ``k`` the frame index, and replaces the
    residual ``r_k`` by its running median over ``window`` frames (odd,
    edges padded with the nearest value).

    A running median leaves any monotone sequence unchanged, so a clean
    timestamp series with a constant rate, a slow rate drift or dropped
    frames (upward steps of one period) passes through unchanged. Only
    isolated departures from the local trend, which is what delivery jitter
    looks like, are removed. Timestamps must be sorted. The function makes
    no use of any reference signal.
    """
    t = np.asarray(t_s, float).ravel()
    if len(t) < 3:
        return t.copy()
    if window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd integer >= 3")
    T = float(np.median(np.diff(t)))
    k = np.arange(len(t), dtype=float)
    r = t - k * T
    r_s = ndimage.median_filter(r, size=window, mode="nearest")
    return k * T + r_s


def timestamp_diagnostics(t_s, x=None, short_s=0.020, nominal_tol=0.15):
    """Describe the frame time base without using any reference signal.

    Returns a dict with the mean frame rate, the median step, the standard
    deviation of the step, the local jitter (SD of each timestamp minus the
    mean of its two neighbours) and the share of short steps (below
    ``short_s``, physically implausible as exposure-to-exposure times at
    about 30 fps). When a channel ``x`` is given, ``dx_ratio_short`` is the
    median absolute frame-to-frame change after a short step divided by the
    same quantity after a nominal step (within ``nominal_tol`` of the median
    step). If timestamps were true capture times the ratio would be well
    below 1, because the pulse changes less over 1 to 20 ms than over 33 ms.
    A ratio close to 1 indicates delivery jitter. ``dx_ratio_double`` is the
    analogous ratio for steps of about two periods, which is close to 2 when
    a long step really spans two frame periods. ``dx_ratio_lag2`` is the
    median absolute change over two frames divided by that over one frame,
    using frame indices only: about 2 when the frame-to-frame change is
    dominated by the pulse, about 1 when it is dominated by noise. A lag-2
    ratio near 2 together with ``dx_ratio_short`` near 1 means that the frame
    index is a better clock than the recorded timestamps. Ratios need at
    least 20 steps in each class and are NaN otherwise.
    """
    t = np.asarray(t_s, float).ravel()
    keep = np.isfinite(t)
    if x is not None:
        x = np.asarray(x, float).ravel()
        if x.shape != t.shape:
            raise ValueError("t_s and x must have the same length")
        keep &= np.isfinite(x)
    order = np.argsort(t[keep], kind="stable")
    t = t[keep][order]
    xs = x[keep][order] if x is not None else None
    dt = np.diff(t)
    out = dict(n_frames=int(len(t)), duration_s=float(t[-1] - t[0]) if len(t) else 0.0,
               fps_mean=float(len(dt) / (t[-1] - t[0])) if len(t) > 1 else float("nan"),
               dt_median_ms=float(np.median(dt) * 1000) if len(dt) else float("nan"),
               dt_sd_ms=float(np.std(dt) * 1000) if len(dt) else float("nan"),
               local_jitter_sd_ms=float(np.std(t[1:-1] - 0.5 * (t[:-2] + t[2:])) * 1000)
               if len(t) > 2 else float("nan"),
               short_step_frac=float(np.mean(dt < short_s)) if len(dt) else float("nan"),
               dx_ratio_short=float("nan"), dx_ratio_double=float("nan"),
               dx_ratio_lag2=float("nan"))
    if xs is not None and len(dt) > 0:
        dx = np.abs(np.diff(xs))
        T = np.median(dt)
        nominal = np.abs(dt - T) <= nominal_tol * T
        short = dt < short_s
        double = np.abs(dt - 2 * T) <= nominal_tol * T
        base = np.median(dx[nominal]) if nominal.sum() >= 20 else np.nan
        if short.sum() >= 20 and np.isfinite(base) and base > 0:
            out["dx_ratio_short"] = float(np.median(dx[short]) / base)
        if double.sum() >= 20 and np.isfinite(base) and base > 0:
            out["dx_ratio_double"] = float(np.median(dx[double]) / base)
        lag1 = np.median(dx) if len(dx) >= 20 else np.nan
        if len(xs) >= 22 and np.isfinite(lag1) and lag1 > 0:
            out["dx_ratio_lag2"] = float(np.median(np.abs(xs[2:] - xs[:-2])) / lag1)
    return out


def sanitize_series(t_s, x, min_dt_s=0.005):
    """Return a strictly increasing time base and the matching samples.

    Phone cameras deliver frames with jitter, occasional bursts (two frames
    1 ms apart) and dropped frames. Non-finite rows are removed, rows are
    sorted by time, and frames closer than ``min_dt_s`` to the previous kept
    frame are merged with it by averaging time and value. Merging avoids the
    overshoot a cubic spline produces between two almost coincident knots.
    """
    t = np.asarray(t_s, float).ravel()
    x = np.asarray(x, float).ravel()
    if t.shape != x.shape:
        raise ValueError("t_s and x must have the same length")
    keep = np.isfinite(t) & np.isfinite(x)
    t, x = t[keep], x[keep]
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    if len(t) == 0:
        return t, x
    # group id increases whenever the step from the previous frame is large enough
    new_group = np.concatenate([[True], np.diff(t) >= min_dt_s])
    gid = np.cumsum(new_group) - 1
    n = gid[-1] + 1
    cnt = np.bincount(gid, minlength=n)
    t_out = np.bincount(gid, weights=t, minlength=n) / cnt
    x_out = np.bincount(gid, weights=x, minlength=n) / cnt
    return t_out, x_out


def find_gaps(t_s, max_gap_s=0.15):
    """Return an (n, 2) array with start and end times of frame gaps.

    A gap is a step between consecutive frames longer than ``max_gap_s``
    (about four to five frames at 30 fps). Interpolated samples inside a gap
    are guesses, so beats and intervals that touch a gap are flagged invalid
    downstream.
    """
    t = np.asarray(t_s, float)
    idx = np.flatnonzero(np.diff(t) > max_gap_s)
    return np.column_stack([t[idx], t[idx + 1]]) if len(idx) else np.empty((0, 2))


def resample_uniform(t_s, x, fs=200.0):
    """Cubic-spline resampling of an irregular series onto a uniform grid.

    The grid starts at the first frame and has step ``1 / fs``. Upsampling to
    200 Hz gives 5 ms resolution for peak timing from a ~30 fps camera.
    """
    t = np.asarray(t_s, float)
    tu = np.arange(t[0], t[-1], 1.0 / fs)
    xu = interpolate.CubicSpline(t, np.asarray(x, float))(tu)
    return tu, xu


def bandpass(x, fs, lo=0.7, hi=3.5, order=3):
    """Zero-phase Butterworth band-pass (default 0.7-3.5 Hz, 42-210 bpm)."""
    sos = signal.butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def prepare_channel(t_s, x, fs=200.0, lo=0.7, hi=3.5, min_dt_s=0.005,
                    max_gap_s=0.15):
    """Sanitize, resample, detrend and band-pass one channel.

    Returns ``(tu, y, gaps)``: the uniform time base in seconds, the filtered
    signal and the frame gaps found in the (sanitized) timestamps. Raises
    ``ValueError`` when fewer than 16 frames or less than 5 s remain.
    """
    t, v = sanitize_series(t_s, x, min_dt_s=min_dt_s)
    if len(t) < 16 or (t[-1] - t[0]) < 5.0:
        raise ValueError("series too short for PPG analysis (need >= 5 s)")
    gaps = find_gaps(t, max_gap_s=max_gap_s)
    tu, xu = resample_uniform(t, v, fs=fs)
    y = bandpass(signal.detrend(xu), fs, lo=lo, hi=hi)
    return tu, y, gaps
