"""End-to-end pipeline: frame means and timestamps to beats, HRV and quality.

Processing steps, in order (see the README of each result folder for the
values used in an experiment):

1. Frames with a non-finite timestamp are dropped and frames are sorted by
   time (:func:`camppg.preprocess.sort_frames`).
2. Optionally (``timestamps="dejitter"``) the timestamps are replaced by
   regular capture-time estimates (:func:`camppg.preprocess.dejitter_timestamps`).
   The default keeps the recorded timestamps (``"raw"``).
3. For every colour channel the clipped share of frames is measured. A
   channel that is flat or clipped in more than ``max_clip_frac`` of the
   frames is discarded. The remaining channels are sanitized (frames closer
   than ``min_dt_s`` merged), resampled by cubic spline to ``fs`` Hz,
   linearly detrended and band-passed (zero-phase Butterworth,
   ``band_lo``-``band_hi`` Hz).
4. Channel selection: the usable channel with the highest autocorrelation
   signal-quality index (SQI) is analysed. Ties keep the first channel.
5. Beats are the peaks of the inverted signal (systolic minima of light
   intensity), with a minimum distance tied to the dominant rate and a
   prominence threshold, refined by parabolic interpolation. Beats within
   ``edge_s`` of either end of the capture are dropped.
6. RR intervals are cleaned by range (``rr_lo_ms``-``rr_hi_ms``) and by
   deviation from a running median (``rr_max_dev``). Intervals that overlap
   a frame gap longer than ``max_gap_s`` are invalid.
7. HRV metrics use valid intervals only, and successive differences only
   between valid intervals that are neighbours in the original sequence.
8. Quality gate (pass/fail): SQI >= ``gate_min_sqi``, share of valid RR
   intervals >= ``gate_min_valid_frac`` and at least ``gate_min_valid_rr``
   valid intervals. The thresholds are fixed constants, not fitted to any
   reference sensor.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .beats import detect_beats
from .hrv import clean_rr, hrv_metrics
from .preprocess import dejitter_timestamps, prepare_channel, sort_frames
from .quality import autocorr_sqi, clipping_fraction, spectral_snr_db


@dataclass
class PipelineConfig:
    """Analysis parameters. Defaults are tuned for fingertip videos."""
    fs: float = 200.0            # resampling rate (Hz)
    band_lo: float = 0.7         # band-pass lower edge (Hz)
    band_hi: float = 3.5         # band-pass upper edge (Hz)
    timestamps: str = "raw"      # "raw" or "dejitter"
    dejitter_window: int = 9     # frames in the running median of dejitter
    min_dt_s: float = 0.005      # frames closer than this are merged
    max_gap_s: float = 0.15      # frame step treated as a gap
    edge_s: float = 2.0          # beats this close to the ends are dropped
    full_scale: float = 255.0    # channel full scale, used for clipping
    max_clip_frac: float = 0.5   # channel discarded above this clipped share
    min_std: float = 1e-3        # channel discarded below this variation
    rr_lo_ms: float = 300.0
    rr_hi_ms: float = 1500.0
    rr_max_dev: float = 0.20
    # quality gate (fixed a priori, not tuned against any reference sensor)
    gate_min_sqi: float = 0.5        # median windowed autocorrelation peak
    gate_min_valid_frac: float = 0.85  # share of RR intervals kept by cleaning
    gate_min_valid_rr: int = 10      # minimum number of valid intervals


@dataclass
class CameraPPGResult:
    channel: str
    channel_stats: dict            # per-channel sqi / snr / clipping
    sqi_autocorr: float
    snr_db: float
    f0_hz: float
    ac_dc_pct: float
    duration_s: float
    n_gaps: int
    beat_times_s: np.ndarray       # all detected beats
    rr_ms: np.ndarray              # all successive intervals
    rr_valid: np.ndarray           # mask from cleaning and gap check
    rr_valid_frac: float
    hrv: dict | None
    passed: bool
    fail_reasons: list = field(default_factory=list)
    span_s: tuple = (float("nan"), float("nan"))  # time span searched for beats
    timestamps: str = "raw"


def _channel_candidate(t_s, x, cfg):
    """Filter one channel and compute its quality indices, or None."""
    x = np.asarray(x, float)
    clip = clipping_fraction(x[np.isfinite(x)], cfg.full_scale)
    stats = dict(clip_frac=clip, std=float(np.nanstd(x)), mean=float(np.nanmean(x)),
                 sqi_autocorr=float("nan"), snr_db=float("nan"), usable=False)
    if not np.isfinite(stats["std"]) or stats["std"] < cfg.min_std or clip > cfg.max_clip_frac:
        return stats, None
    try:
        tu, y, gaps = prepare_channel(t_s, x, fs=cfg.fs, lo=cfg.band_lo, hi=cfg.band_hi,
                                      min_dt_s=cfg.min_dt_s, max_gap_s=cfg.max_gap_s)
    except ValueError:
        return stats, None
    sqi, _ = autocorr_sqi(y, cfg.fs)
    snr, f0 = spectral_snr_db(y, cfg.fs, cfg.band_lo, cfg.band_hi)
    stats.update(sqi_autocorr=sqi, snr_db=snr, usable=True)
    return stats, dict(tu=tu, y=y, gaps=gaps, f0=f0)


def analyze_rgb(t_s, channels, names=("R", "G", "B"), channel="auto", cfg=None):
    """Analyse a camera recording.

    Parameters
    ----------
    t_s : frame timestamps in seconds (may be irregular or unsorted).
    channels : array of shape (n_frames, n_channels) with per-frame means.
    names : channel labels, one per column.
    channel : ``"auto"`` picks the usable channel with the highest
        autocorrelation quality index. A name forces that channel.
    cfg : :class:`PipelineConfig`; defaults are used when ``None``.
    """
    cfg = cfg or PipelineConfig()
    if cfg.timestamps not in ("raw", "dejitter"):
        raise ValueError("cfg.timestamps must be 'raw' or 'dejitter'")
    t_s, ch = sort_frames(t_s, channels)
    if ch.shape[1] != len(names):
        names = tuple(names[:ch.shape[1]])
    if cfg.timestamps == "dejitter":
        t_s = dejitter_timestamps(t_s, window=cfg.dejitter_window)
    stats, prepared = {}, {}
    for i, nm in enumerate(names):
        if channel != "auto" and nm != channel:
            continue
        stats[nm], prepared[nm] = _channel_candidate(t_s, ch[:, i], cfg)
    usable = [nm for nm in stats if prepared[nm] is not None]
    dur = float(t_s[-1] - t_s[0]) if len(t_s) else 0.0
    if not usable:
        return CameraPPGResult(channel="", channel_stats=stats, sqi_autocorr=0.0,
                               snr_db=float("nan"), f0_hz=float("nan"), ac_dc_pct=0.0,
                               duration_s=dur, n_gaps=0, beat_times_s=np.zeros(0),
                               rr_ms=np.zeros(0), rr_valid=np.zeros(0, bool),
                               rr_valid_frac=0.0, hrv=None, passed=False,
                               fail_reasons=["no usable channel"],
                               timestamps=cfg.timestamps)
    best = max(usable, key=lambda nm: stats[nm]["sqi_autocorr"])
    p, s = prepared[best], stats[best]
    beats = detect_beats(p["y"], cfg.fs, p["f0"], t0=p["tu"][0], edge_s=cfg.edge_s)
    rr = np.diff(beats) * 1000.0
    valid = clean_rr(rr, cfg.rr_lo_ms, cfg.rr_hi_ms, cfg.rr_max_dev)
    for g0, g1 in p["gaps"]:  # intervals that overlap a frame gap are not trusted
        valid &= ~((beats[:-1] < g1) & (beats[1:] > g0))
    frac = float(valid.mean()) if len(rr) else 0.0
    hrv = hrv_metrics(rr, valid)
    reasons = []
    if s["sqi_autocorr"] < cfg.gate_min_sqi:
        reasons.append("low autocorrelation SQI")
    if frac < cfg.gate_min_valid_frac:
        reasons.append("low valid-RR fraction")
    if int(valid.sum()) < cfg.gate_min_valid_rr:
        reasons.append("too few valid RR")
    span = (float(p["tu"][0] + cfg.edge_s), float(p["tu"][-1] - cfg.edge_s))
    return CameraPPGResult(
        channel=best, channel_stats=stats, sqi_autocorr=s["sqi_autocorr"],
        snr_db=s["snr_db"], f0_hz=p["f0"],
        ac_dc_pct=100.0 * s["std"] / max(abs(s["mean"]), 1e-9),
        duration_s=dur, n_gaps=int(len(p["gaps"])), beat_times_s=beats, rr_ms=rr,
        rr_valid=valid, rr_valid_frac=frac, hrv=hrv, passed=not reasons,
        fail_reasons=reasons, span_s=span, timestamps=cfg.timestamps)


def analyze_channel(t_s, x, name="X", cfg=None):
    """Analyse a single-channel series (convenience wrapper)."""
    return analyze_rgb(t_s, np.asarray(x, float)[:, None], names=(name,),
                       channel=name, cfg=cfg)


def first_seconds(t_s, channels, duration_s):
    """Frames of the first ``duration_s`` seconds of a capture.

    Simulates a shorter capture by keeping frames with
    ``t - t_first <= duration_s``. The shortened capture is then analysed
    from scratch, edges included, as a real capture of that length would be.
    """
    t, ch = sort_frames(t_s, channels)
    keep = (t - t[0]) <= duration_s + 1e-9
    return t[keep], ch[keep]
