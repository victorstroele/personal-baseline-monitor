"""Personal-baseline detector.

For each period t with value x_t:

1. Baseline: median m_t and MAD d_t of the last W valid periods before t.
2. Score: z_t = (x_t - m_t) / (1.4826 * d_t), with a floor on d_t.
3. Point deviation: |z_t| > tau (or a one-sided version).
4. Regime change: sequential test on z_t (two-sided CUSUM or Page-Hinkley).
   When it fires, the baseline is re-anchored on the periods from the
   estimated change point onwards and point alerts are suppressed for a
   short interval.
5. Update: periods flagged as point deviations do not enter the baseline
   window. Missing periods (NaN) are tolerated.

The detector is strictly causal: the output for period t depends only on
periods 0..t, and the baseline for period t only on periods before t.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

#: Factor that makes the MAD a consistent estimator of the standard deviation
#: under a normal distribution.
MAD_SCALE = 1.4826

#: Column order of every output table in this package.
OUTPUT_COLUMNS = [
    "value",
    "baseline_median",
    "baseline_mad",
    "z",
    "point_flag",
    "regime_change",
    "state",
]

# Values of the ``state`` column.
STATE_MISSING = "missing"  # no valid value in this period
STATE_WARMUP = "warmup"  # fewer than n_min valid periods so far
STATE_NORMAL = "normal"  # scored, no alert
STATE_POINT = "point"  # point deviation alert
STATE_REGIME = "regime_change"  # the sequential test fired at this period
STATE_SUPPRESSED = "suppressed"  # scored, point alerts muted after a change
STATE_REANCHOR = "reanchor"  # rebuilding the baseline after a change

DEFAULT_REGIME_PARAMS = {
    # k: allowance (slack) per period, h: decision threshold, both in z units.
    "cusum": {"k": 0.5, "h": 8.0, "z_clip": 3.0},
    # delta: tolerated drift per period, lam: decision threshold, in z units.
    "page_hinkley": {"delta": 0.5, "lam": 8.0, "z_clip": 3.0},
}


@dataclass
class DetectorConfig:
    """Parameters of the personal-baseline detector.

    Attributes
    ----------
    window : int
        W, the number of most recent accepted periods used for the baseline.
    n_min : int
        Minimum number of accepted periods required before scoring starts.
    tau : float
        Threshold on the z score for a point deviation.
    one_sided : None, "high" or "low"
        None flags |z| > tau. "high" flags only z > tau, "low" only z < -tau.
    regime : None, "none", "cusum" or "page_hinkley"
        Sequential test applied to z for regime changes.
    regime_params : dict
        Overrides for the defaults in ``DEFAULT_REGIME_PARAMS[regime]``.
        ``z_clip`` bounds the contribution of a single period to the test
        (None disables clipping), so that one extreme period cannot trigger
        a regime change by itself.
    suppress : int
        Number of periods after a detected regime change during which point
        alerts are muted.
    mad_floor_frac : float
        Floor for the MAD as a fraction of |baseline median|.
    mad_floor_abs : float
        Absolute floor for the MAD (protects a baseline median of zero).
    exclude_flagged : bool
        If True (default), periods flagged as point deviations do not
        enter the baseline window.
    """

    window: int = 30
    n_min: int = 7
    tau: float = 3.0
    one_sided: Optional[str] = None
    regime: Optional[str] = "cusum"
    regime_params: dict = field(default_factory=dict)
    suppress: int = 7
    mad_floor_frac: float = 0.01
    mad_floor_abs: float = 1e-6
    exclude_flagged: bool = True
    #: If True, ``tau`` is a NOMINAL threshold. The threshold applied at each period is the value that
    #: gives, on i.i.d. Gaussian noise, the same false-alert probability as |z| > tau would give if the
    #: baseline were known exactly, for the number of values currently in the baseline window
    #: (table in ``tau_calibration.json``, see ``pbdetect.calibration``). The score fed to the
    #: sequential test is divided by the same inflation factor (taken at nominal tau = 3).
    calibrate: bool = False
    #: If True, the sequential test receives the innovations of an AR(1) model of the score. The
    #: coefficient is the lag-1 autocorrelation of the baseline values on consecutive periods
    #: (0 when fewer than ``prewhiten_min_pairs`` pairs exist), clipped to [0, ``prewhiten_max_phi``].
    prewhiten: bool = False
    prewhiten_min_pairs: int = 10
    prewhiten_max_phi: float = 0.9

    def __post_init__(self) -> None:
        if self.regime == "none":
            self.regime = None
        if self.window < 1:
            raise ValueError("window must be >= 1")
        if not 1 <= self.n_min <= self.window:
            raise ValueError("n_min must satisfy 1 <= n_min <= window")
        if self.tau <= 0:
            raise ValueError("tau must be positive")
        if self.one_sided not in (None, "high", "low"):
            raise ValueError("one_sided must be None, 'high' or 'low'")
        if self.regime not in (None, "cusum", "page_hinkley"):
            raise ValueError("regime must be None, 'cusum' or 'page_hinkley'")
        if self.suppress < 0:
            raise ValueError("suppress must be >= 0")
        if self.mad_floor_frac < 0 or self.mad_floor_abs <= 0:
            raise ValueError("mad_floor_frac must be >= 0 and mad_floor_abs > 0")
        if self.regime is not None:
            unknown = set(self.regime_params) - set(DEFAULT_REGIME_PARAMS[self.regime])
            if unknown:
                raise ValueError(f"unknown regime_params for {self.regime}: {sorted(unknown)}")

    def resolved_regime_params(self) -> dict:
        """Regime parameters with defaults filled in."""
        if self.regime is None:
            return {}
        params = dict(DEFAULT_REGIME_PARAMS[self.regime])
        params.update(self.regime_params)
        return params


def robust_center_and_spread(history, mad_floor_frac=0.01, mad_floor_abs=1e-6):
    """Median and floored (unscaled) MAD of a 1-D collection of values."""
    arr = np.asarray(history, dtype=float)
    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    floor = max(mad_floor_frac * abs(median), mad_floor_abs)
    return median, max(mad, floor)


def point_rule(z, tau, one_sided=None):
    """Point-deviation rule on a z score (scalar or array)."""
    if one_sided == "high":
        return z > tau
    if one_sided == "low":
        return z < -tau
    return np.abs(z) > tau


def as_values_and_valid(values, valid=None):
    """Return (float array, boolean validity array) for a 1-D input series."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1:
        raise ValueError("values must be one-dimensional")
    ok = np.isfinite(x)
    if valid is not None:
        v = np.asarray(valid, dtype=bool)
        if v.shape != x.shape:
            raise ValueError("valid must have the same shape as values")
        ok &= v
    return x, ok


def empty_output(n):
    """Output table with n periods and neutral content."""
    return pd.DataFrame(
        {
            "value": np.full(n, np.nan),
            "baseline_median": np.full(n, np.nan),
            "baseline_mad": np.full(n, np.nan),
            "z": np.full(n, np.nan),
            "point_flag": np.zeros(n, dtype=bool),
            "regime_change": np.zeros(n, dtype=bool),
            "state": np.full(n, STATE_MISSING, dtype=object),
        },
        columns=OUTPUT_COLUMNS,
    )


class _TwoSidedCusum:
    """Two-sided CUSUM on a standardised score with target mean zero."""

    def __init__(self, k=0.5, h=8.0, z_clip=3.0):
        self.k, self.h, self.z_clip = float(k), float(h), z_clip
        self.reset()

    def reset(self):
        self.pos = 0.0
        self.neg = 0.0
        self.pos_start = None  # period at which the current upward run began
        self.neg_start = None

    def update(self, z, t):
        """Feed z at period t. Returns the estimated change point or None."""
        if self.z_clip is not None:
            z = min(max(z, -self.z_clip), self.z_clip)
        if self.pos == 0.0:
            self.pos_start = t
        self.pos = max(0.0, self.pos + z - self.k)
        if self.neg == 0.0:
            self.neg_start = t
        self.neg = max(0.0, self.neg - z - self.k)
        if self.pos > self.h and self.pos >= self.neg:
            return self.pos_start
        if self.neg > self.h:
            return self.neg_start
        return None


class _TwoSidedPageHinkley:
    """Two-sided Page-Hinkley test with a running mean since the last reset."""

    def __init__(self, delta=0.5, lam=8.0, z_clip=3.0):
        self.delta, self.lam, self.z_clip = float(delta), float(lam), z_clip
        self.reset()

    def reset(self):
        self.n = 0
        self.mean = 0.0
        self.up = 0.0  # cumulative deviation for an upward change
        self.up_min = 0.0
        self.up_start = None  # period right after the minimum of ``up``
        self.down = 0.0  # cumulative deviation for a downward change
        self.down_max = 0.0
        self.down_start = None

    def update(self, z, t):
        """Feed z at period t. Returns the estimated change point or None."""
        if self.z_clip is not None:
            z = min(max(z, -self.z_clip), self.z_clip)
        if self.n == 0:
            self.up_start = t
            self.down_start = t
        self.n += 1
        self.mean += (z - self.mean) / self.n
        self.up += z - self.mean - self.delta
        self.down += z - self.mean + self.delta
        up_stat = self.up - self.up_min
        down_stat = self.down_max - self.down
        fired = None
        if up_stat > self.lam and up_stat >= down_stat:
            fired = self.up_start
        elif down_stat > self.lam:
            fired = self.down_start
        if self.up <= self.up_min:
            self.up_min = self.up
            self.up_start = t + 1
        if self.down >= self.down_max:
            self.down_max = self.down
            self.down_start = t + 1
        return fired


class PersonalBaselineDetector:
    """Rolling personal-baseline detector.

    Use ``run`` for a whole series, or ``reset`` followed by repeated calls
    to ``step`` for streaming use (one call per period, as on a device).
    """

    def __init__(self, config: Optional[DetectorConfig] = None):
        self.config = config if config is not None else DetectorConfig()
        self.reset()

    def reset(self) -> None:
        """Forget all history and start from an empty baseline."""
        cfg = self.config
        params = cfg.resolved_regime_params()
        if cfg.regime == "cusum":
            self._test = _TwoSidedCusum(**params)
        elif cfg.regime == "page_hinkley":
            self._test = _TwoSidedPageHinkley(**params)
        else:
            self._test = None
        self._t = 0  # index of the next period
        self._accepted = []  # values that feed the baseline, since the anchor
        self._accepted_t = []  # periods of those values (same length)
        self._prev_score = None  # (period, calibrated score) of the last scored period
        self._recent = []  # (period, value) of all valid periods since the anchor
        self._anchor = 0  # first period the current baseline may use
        self._suppress_until = -1  # last period with muted point alerts
        self._after_change = False  # True while rebuilding after a change
        self.change_points = []  # dicts: detected_at, estimated_start

    def step(self, value, valid: bool = True) -> dict:
        """Process one period and return its output row as a dict."""
        cfg = self.config
        t = self._t
        self._t += 1
        row = {
            "value": np.nan,
            "baseline_median": np.nan,
            "baseline_mad": np.nan,
            "z": np.nan,
            "point_flag": False,
            "regime_change": False,
            "state": STATE_MISSING,
        }
        if value is None or not valid:
            return row
        x = float(value)
        if not math.isfinite(x):
            return row
        row["value"] = x
        self._recent.append((t, x))
        # Bounded memory: a re-anchored baseline never needs more than W values.
        if len(self._recent) > 4 * cfg.window + 64:
            del self._recent[: len(self._recent) - 2 * cfg.window]

        if len(self._accepted) < cfg.n_min:
            row["state"] = STATE_REANCHOR if self._after_change else STATE_WARMUP
            self._accept(x, t)
            return row
        self._after_change = False

        history = self._accepted[-cfg.window:]
        median, mad = robust_center_and_spread(history, cfg.mad_floor_frac, cfg.mad_floor_abs)
        z = (x - median) / (MAD_SCALE * mad)
        row["baseline_median"] = median
        row["baseline_mad"] = mad
        row["z"] = z

        tau_eff, score = cfg.tau, z
        if cfg.calibrate:
            from . import calibration

            tau_eff = calibration.calibrated_tau(cfg.tau, len(history))
            score = z / calibration.inflation(len(history))
        test_input = score
        if cfg.prewhiten and self._test is not None:
            phi = self._lag1(cfg)
            if phi > 0.0 and self._prev_score is not None and self._prev_score[0] == t - 1:
                test_input = (score - phi * self._prev_score[1]) / math.sqrt(1.0 - phi * phi)
        self._prev_score = (t, score)

        change_start = self._test.update(test_input, t) if self._test is not None else None
        if change_start is not None:
            row["regime_change"] = True
            row["state"] = STATE_REGIME
            self._reanchor(max(change_start, self._anchor), t)
            return row

        if t <= self._suppress_until:
            row["state"] = STATE_SUPPRESSED
            self._accept(x, t)
            return row

        if bool(point_rule(z, tau_eff, cfg.one_sided)):
            row["point_flag"] = True
            row["state"] = STATE_POINT
            if not cfg.exclude_flagged:
                self._accept(x, t)
            return row

        row["state"] = STATE_NORMAL
        self._accept(x, t)
        return row

    def run(self, values, valid=None) -> pd.DataFrame:
        """Run the detector over a whole series, starting from scratch.

        Parameters
        ----------
        values : 1-D array-like
            One value per period. NaN marks a missing period.
        valid : 1-D boolean array-like, optional
            False marks a period to be treated as missing.

        Returns
        -------
        pandas.DataFrame
            One row per period with the columns in ``OUTPUT_COLUMNS``. If
            ``values`` is a pandas Series its index is kept. The list of
            detected regime changes (``detected_at``, ``estimated_start``,
            as positions) is stored in ``DataFrame.attrs["change_points"]``.
        """
        x, ok = as_values_and_valid(values, valid)
        self.reset()
        rows = [self.step(x[i], bool(ok[i])) for i in range(len(x))]
        out = pd.DataFrame(rows, columns=OUTPUT_COLUMNS) if rows else empty_output(0)
        out["point_flag"] = out["point_flag"].astype(bool)
        out["regime_change"] = out["regime_change"].astype(bool)
        if isinstance(values, pd.Series):
            out.index = values.index
        out.attrs["change_points"] = list(self.change_points)
        return out

    # internal helpers -----------------------------------------------------

    def _accept(self, x: float, t: int) -> None:
        """Add a value to the baseline history, keeping at most W values."""
        self._accepted.append(x)
        self._accepted_t.append(t)
        extra = len(self._accepted) - self.config.window
        if extra > 0:
            del self._accepted[:extra]
            del self._accepted_t[:extra]

    def _lag1(self, cfg) -> float:
        """Lag-1 autocorrelation of the baseline values on consecutive periods, clipped to [0, max]."""
        v, p = self._accepted, self._accepted_t
        a = [v[i] for i in range(len(v) - 1) if p[i + 1] == p[i] + 1]
        b = [v[i + 1] for i in range(len(v) - 1) if p[i + 1] == p[i] + 1]
        if len(a) < cfg.prewhiten_min_pairs:
            return 0.0
        a, b = np.asarray(a), np.asarray(b)
        sa, sb = a.std(), b.std()
        if sa == 0.0 or sb == 0.0:
            return 0.0
        r = float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))
        return min(max(r, 0.0), cfg.prewhiten_max_phi)

    def _reanchor(self, start: int, t: int) -> None:
        """Rebuild the baseline from the valid periods in [start, t]."""
        kept = [(p, v) for (p, v) in self._recent if p >= start]
        self._recent = kept
        self._accepted = [v for (_, v) in kept][-self.config.window:]
        self._accepted_t = [p for (p, _) in kept][-self.config.window:]
        self._prev_score = None
        self._anchor = start
        self._suppress_until = t + self.config.suppress
        self._after_change = True
        self._test.reset()
        self.change_points.append({"detected_at": t, "estimated_start": start})
