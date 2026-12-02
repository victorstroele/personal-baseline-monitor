"""Vectorised re-implementation of the monitor's scoring, for null simulations with many series.

Many series are processed in parallel (one row each), sequentially in time. The rule is the one of
``pbdetect.detector`` up to the first regime alarm: rolling median and floored MAD of the last ``window``
accepted values, point rule |z| > tau (fixed) or |z| > calibrated tau (table in
``src/pbdetect/tau_calibration.json``), flagged values kept out of the history, optional two-sided CUSUM
(k, h, clip +/-3) on the score z / inflation(h), optional AR(1) innovations of the score with phi from
the accepted values (Pearson on consecutive periods, at least ``min_pairs`` pairs, clipped to [0, 0.9]).
Nothing after the first regime alarm is simulated (re-anchoring and suppression are not implemented), so
the engine is exact for the point rule without regime test and for the run length to the first alarm.
``scripts/validate_calibration.py`` checks it against the detector and writes the number of divergences.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MAD_SCALE = 1.4826
TABLE = json.loads((Path(__file__).resolve().parents[1] / "src/pbdetect/tau_calibration.json").read_text())


def cal_tau_vector(nominal: float) -> np.ndarray:
    """Calibrated threshold indexed by h = 0..60 (NaN below h_min), for one nominal tau of the grid."""
    nom = np.asarray(TABLE["nominal_taus"], float)
    grid = np.asarray([TABLE["tau"][str(x)] for x in TABLE["nominal_taus"]], float)
    out = np.full(TABLE["h_max"] + 1, np.nan)
    for h in range(TABLE["h_min"], TABLE["h_max"] + 1):
        out[h] = float(np.interp(nominal, nom, grid[:, h - TABLE["h_min"]]))
    return out


def _row_median(sorted_vals: np.ndarray, k: np.ndarray) -> np.ndarray:
    i1 = ((k - 1) // 2)[:, None]
    i2 = (k // 2)[:, None]
    a = np.take_along_axis(sorted_vals, i1, axis=1)[:, 0]
    b = np.take_along_axis(sorted_vals, i2, axis=1)[:, 0]
    return (a + b) / 2


class Engine:
    """State of R parallel monitors. Call ``step(x, t)`` once per period with a vector of R values."""

    def __init__(self, R, window=30, n_min=7, tau=3.0, calibrate=False, regime=False, prewhiten=False,
                 k=0.5, h=8.0, z_clip=3.0, min_pairs=10, max_phi=0.9, floor_frac=0.01, floor_abs=1e-6):
        self.R, self.W, self.n_min, self.tau = R, window, n_min, tau
        self.calibrate, self.regime, self.prewhiten = calibrate, regime, prewhiten
        self.k, self.h, self.z_clip = k, h, z_clip
        self.min_pairs, self.max_phi = min_pairs, max_phi
        self.floor_frac, self.floor_abs = floor_frac, floor_abs
        self.buf = np.full((R, window), np.nan)
        self.tb = np.full((R, window), -10.0)
        self.cnt = np.zeros(R, dtype=int)
        self.pos = np.zeros(R)
        self.neg = np.zeros(R)
        self.prev_t = np.full(R, -10)
        self.prev_s = np.zeros(R)
        self.alive = np.ones(R, dtype=bool)  # False after the first regime alarm
        if calibrate:
            self.tau_h = cal_tau_vector(tau)
            self.infl_h = cal_tau_vector(3.0) / 3.0

    def _append(self, rows, x, t):
        self.buf[rows, :-1] = self.buf[rows, 1:]
        self.buf[rows, -1] = x
        self.tb[rows, :-1] = self.tb[rows, 1:]
        self.tb[rows, -1] = t
        self.cnt[rows] += 1

    def _phi(self, rows):
        v, p = self.buf[rows], self.tb[rows]
        m = (p[:, 1:] == p[:, :-1] + 1) & np.isfinite(v[:, 1:]) & np.isfinite(v[:, :-1])
        npair = m.sum(1)
        a = np.where(m, v[:, :-1], 0.0)
        b = np.where(m, v[:, 1:], 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ma = a.sum(1) / npair
            mb = b.sum(1) / npair
            da = np.where(m, v[:, :-1] - ma[:, None], 0.0)
            db = np.where(m, v[:, 1:] - mb[:, None], 0.0)
            sa = np.sqrt((da * da).sum(1) / npair)
            sb = np.sqrt((db * db).sum(1) / npair)
            r = (da * db).sum(1) / npair / (sa * sb)
        r = np.where((npair < self.min_pairs) | (sa == 0) | (sb == 0) | ~np.isfinite(r), 0.0, r)
        return np.clip(r, 0.0, self.max_phi), npair

    def step(self, x, t):
        """Process period t. Returns dict with arrays over the R rows: scored, h, z, flag, alarm."""
        R = self.R
        out = dict(scored=np.zeros(R, bool), h=np.zeros(R, int), z=np.full(R, np.nan),
                   flag=np.zeros(R, bool), alarm=np.zeros(R, bool))
        ok = np.isfinite(x) & self.alive
        warm = ok & (self.cnt < self.n_min)
        if warm.any():
            self._append(np.flatnonzero(warm), x[warm], t)
        rows = np.flatnonzero(ok & ~warm)
        if len(rows) == 0:
            return out
        hh = np.minimum(self.cnt[rows], self.W)
        srt = np.sort(self.buf[rows], axis=1)
        med = _row_median(srt, hh)
        dev = np.sort(np.abs(self.buf[rows] - med[:, None]), axis=1)
        mad = _row_median(dev, hh)
        floor = np.maximum(self.floor_frac * np.abs(med), self.floor_abs)
        mad = np.maximum(mad, floor)
        xr = x[rows]
        z = (xr - med) / (MAD_SCALE * mad)
        if self.calibrate:
            hc = np.minimum(hh, TABLE["h_max"])
            tau_eff = self.tau_h[hc]
            score = z / self.infl_h[hc]
        else:
            tau_eff = np.full(len(rows), self.tau)
            score = z
        alarm = np.zeros(len(rows), bool)
        if self.regime:
            ti = score.copy()
            if self.prewhiten:
                phi, _ = self._phi(rows)
                use = (phi > 0) & (self.prev_t[rows] == t - 1)
                ti = np.where(use, (score - phi * self.prev_s[rows]) / np.sqrt(1 - phi * phi), score)
            self.prev_t[rows] = t
            self.prev_s[rows] = score
            zc = np.clip(ti, -self.z_clip, self.z_clip)
            pos = np.maximum(0.0, self.pos[rows] + zc - self.k)
            neg = np.maximum(0.0, self.neg[rows] - zc - self.k)
            self.pos[rows], self.neg[rows] = pos, neg
            alarm = ((pos > self.h) & (pos >= neg)) | (neg > self.h)
            self.alive[rows[alarm]] = False
        flag = (np.abs(z) > tau_eff) & ~alarm
        acc = ~flag & ~alarm
        if acc.any():
            self._append(rows[acc], xr[acc], t)
        out["scored"][rows] = True
        out["h"][rows] = hh
        out["z"][rows] = z
        out["flag"][rows] = flag
        out["alarm"][rows] = alarm
        return out


def ar1_noise(rng, R, n, phi):
    """R Gaussian AR(1) series of length n with unit marginal variance (stationary start)."""
    e = rng.standard_normal((R, n))
    y = np.empty((R, n))
    y[:, 0] = e[:, 0]
    c = np.sqrt(1 - phi * phi)
    for i in range(1, n):
        y[:, i] = phi * y[:, i - 1] + c * e[:, i]
    return y
