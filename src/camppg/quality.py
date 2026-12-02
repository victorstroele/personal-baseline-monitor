"""Signal-quality indices for a band-passed PPG channel."""
from __future__ import annotations

import numpy as np
from scipy import signal


def clipping_fraction(x, full_scale=255.0, margin=1.0):
    """Fraction of frames whose channel mean sits at either end of the scale.

    A frame mean within ``margin`` of 0 or ``full_scale`` means that nearly
    every pixel is clipped, so the channel carries no pulsatile information
    in that frame.
    """
    x = np.asarray(x, float)
    if len(x) == 0:
        return 1.0
    return float(np.mean((x <= margin) | (x >= full_scale - margin)))


def spectral_snr_db(y, fs, lo=0.7, hi=3.5, half_width=0.15):
    """Spectral SNR in dB and dominant frequency in Hz.

    Power within ``half_width`` Hz of the dominant in-band frequency and of
    its second harmonic, divided by the remaining in-band power (Welch
    periodogram, 20 s segments when the signal allows).
    """
    y = np.asarray(y, float)
    nper = int(min(len(y), fs * 20))
    f, p = signal.welch(y, fs=fs, nperseg=nper, noverlap=nper // 2,
                        nfft=int(max(nper, fs * 60)))
    band = (f >= lo) & (f <= hi)
    fpk = float(f[band][np.argmax(p[band])])
    sig = ((np.abs(f - fpk) <= half_width) |
           (np.abs(f - 2 * fpk) <= half_width)) & (f <= 2 * hi)
    noise = p[band & ~sig].sum()
    snr = 10 * np.log10(p[sig].sum() / max(noise, 1e-300))
    return float(snr), fpk


def autocorr_sqi(y, fs, win_s=10.0, step_s=5.0, min_lag_s=0.3, max_lag_s=1.5):
    """Median height of the first-beat autocorrelation peak over windows.

    For each ``win_s`` window the normalised autocorrelation is computed and
    its largest local maximum for lags between ``min_lag_s`` and ``max_lag_s``
    (200 to 40 bpm) is taken. A clean pulse gives values close to 1, while
    band-limited noise or motion gives low values. Short windows keep the
    index meaningful when heart rate drifts along the recording.

    Returns ``(median_peak, per_window_peaks)``.
    """
    y = np.asarray(y, float)
    n_win = int(win_s * fs)
    if len(y) < n_win:
        n_win = len(y)
    step = max(1, int(step_s * fs))
    lo, hi = int(min_lag_s * fs), int(max_lag_s * fs)
    peaks = []
    for s in range(0, len(y) - n_win + 1, step):
        w = y[s:s + n_win] - np.mean(y[s:s + n_win])
        denom = float(np.dot(w, w))
        if denom <= 0 or n_win <= hi + 2:
            peaks.append(0.0)
            continue
        ac = signal.correlate(w, w, mode="full", method="fft")[n_win - 1:] / denom
        seg = ac[lo:hi + 1]
        loc, _ = signal.find_peaks(seg)
        peaks.append(float(seg[loc].max()) if len(loc) else 0.0)
    peaks = np.asarray(peaks, float)
    return (float(np.median(peaks)) if len(peaks) else 0.0), peaks
