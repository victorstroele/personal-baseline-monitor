"""History-size calibration of the point threshold.

With a baseline of h values the score z = (x - median) / (1.4826 * MAD) is heavier tailed than a standard
normal, because the median and the MAD are themselves estimated. A fixed tau therefore gives a false-alert
probability that grows as h shrinks. This module maps a NOMINAL tau to the threshold that restores, for a
baseline of h values, the false-alert probability 2 * (1 - Phi(tau)) on i.i.d. Gaussian noise.

The table ``tau_calibration.json`` was produced by simulation (i.i.d. standard normal histories, the
statistic is location and scale invariant, so the table is universal). It does not use any real data. It
does not account for the exclusion of flagged periods from the baseline nor for non-Gaussian tails.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

TABLE_PATH = Path(__file__).with_name("tau_calibration.json")


@lru_cache(maxsize=1)
def _table() -> dict:
    with open(TABLE_PATH) as fh:
        t = json.load(fh)
    t["_nominal"] = np.asarray(t["nominal_taus"], dtype=float)
    t["_grid"] = np.asarray([t["tau"][str(x)] for x in t["nominal_taus"]], dtype=float)  # (n_tau, n_h)
    return t


def _h_index(h: int) -> int:
    t = _table()
    if h < t["h_min"]:
        raise ValueError(f"calibration needs a baseline of at least {t['h_min']} values, got {h}")
    return min(int(h), t["h_max"]) - t["h_min"]  # beyond h_max the last column is used (conservative)


@lru_cache(maxsize=4096)
def calibrated_tau(nominal_tau: float, h: int) -> float:
    """Threshold on |z| for a baseline of h values that matches the nominal tau (linear interpolation in tau)."""
    t = _table()
    nom = t["_nominal"]
    if not nom[0] <= nominal_tau <= nom[-1]:
        raise ValueError(f"nominal tau must be within [{nom[0]}, {nom[-1]}], got {nominal_tau}")
    return float(np.interp(nominal_tau, nom, t["_grid"][:, _h_index(h)]))


@lru_cache(maxsize=256)
def inflation(h: int) -> float:
    """Factor by which z is divided before the sequential test: calibrated tau at nominal 3, over 3."""
    return calibrated_tau(3.0, h) / 3.0


def equivalent_score(z, h: int):
    """Map a raw z (baseline of h values) to the nominal scale: |result| > tau holds exactly when
    |z| > calibrated_tau(tau, h), for tau within the nominal grid. Outside the grid the map is linear."""
    t = _table()
    nom = t["_nominal"]
    cal = t["_grid"][:, _h_index(h)]
    a = np.abs(np.asarray(z, dtype=float))
    eq = np.interp(a, cal, nom)
    eq = np.where(a < cal[0], nom[0] * a / cal[0], eq)
    eq = np.where(a > cal[-1], nom[-1] * a / cal[-1], eq)
    return np.sign(z) * eq
