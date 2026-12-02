"""Beat detection on a band-passed camera PPG signal."""
from __future__ import annotations

import numpy as np
from scipy import signal


def detect_beats(y, fs, f0_hz, t0=0.0, invert=True, edge_s=2.0,
                 prominence_k=0.3):
    """Return beat times in seconds.

    With a fingertip on the lens, more blood means less transmitted light, so
    the systolic peak is a minimum of intensity and the signal is inverted by
    default. Peaks must be separated by at least the period of 1.6 times the
    dominant rate ``f0_hz`` (capped at 200 bpm) and have a prominence of at
    least ``prominence_k`` standard deviations. Peak times are refined by a
    parabola through the three samples around each maximum. Beats within
    ``edge_s`` of either end are dropped because the zero-phase filter is
    unreliable there.
    """
    y = np.asarray(y, float)
    s = -y if invert else y
    max_bpm = min(f0_hz * 60.0 * 1.6, 200.0)
    min_dist = max(1, int(fs * 60.0 / max_bpm))
    pk, _ = signal.find_peaks(s, distance=min_dist,
                              prominence=prominence_k * np.std(s))
    pk = pk[(pk > 0) & (pk < len(s) - 1)]
    a, b, c = s[pk - 1], s[pk], s[pk + 1]
    den = a - 2 * b + c
    off = np.where(np.abs(den) > 1e-12, 0.5 * (a - c) / np.where(den == 0, 1, den), 0.0)
    off = np.clip(off, -0.5, 0.5)
    tb = t0 + (pk + off) / fs
    dur = len(s) / fs
    keep = (tb - t0 > edge_s) & (tb - t0 < dur - edge_s)
    return tb[keep]
