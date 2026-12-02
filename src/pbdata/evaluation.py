"""Evaluation helpers shared by the experiment runners (scripts/run_e1.py to run_e5.py).

Everything here works on one 1-D array per person (one value per period, NaN = missing) and uses only
the public API of ``pbdetect``. Deviations added with ``inject_*`` are SIMULATIONS.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from pbdetect import DetectorConfig, PersonalBaselineDetector, baselines, inject, metrics
from pbdetect.detector import point_rule

# Detector states in which the method is scoring periods (alerts are possible or deliberately muted).
OPERATING_STATES = frozenset({"normal", "point", "regime_change", "suppressed"})
REGIME_TAGS = {"cusum": "cusum", "page_hinkley": "ph", None: "none"}


@dataclass(frozen=True)
class Method:
    """One detection method. ``kind`` is personal, fixed, cumulative, population or persistence."""

    name: str
    kind: str
    window: int = 30
    regime: Optional[str] = "cusum"
    n_min: int = 7
    n_ref: int = 30
    delta: float = 15.0
    calibrate: bool = False
    prewhiten: bool = False

    @property
    def threshold_kind(self) -> str:
        return "delta_bpm" if self.kind == "persistence" else "tau"

    def applies_to(self, indicator: str, hr_indicators=()) -> bool:
        return self.kind != "persistence" or indicator in hr_indicators


def personal(window: int = 30, regime: Optional[str] = "cusum", n_min: int = 7, calibrate: bool = False,
             prewhiten: bool = False) -> Method:
    """calibrate: history-size calibrated threshold (suffix _cal). prewhiten: AR(1) innovations in the
    sequential test (suffix _pw). See pbdetect.calibration and DetectorConfig."""
    regime = None if regime in (None, "none", "None") else regime
    tag = ("_cal" if calibrate else "") + ("_pw" if prewhiten and regime is not None else "")
    return Method(f"personal_w{window}_{REGIME_TAGS[regime]}{tag}", "personal", window=window, regime=regime,
                  n_min=min(n_min, window), calibrate=calibrate, prewhiten=prewhiten and regime is not None)


def comparison_methods(n_ref: int = 30, n_min: int = 7, delta: float = 15.0, population: bool = True,
                       persistence: bool = True) -> list[Method]:
    out = [Method("fixed_baseline", "fixed", n_ref=n_ref),
           Method("cumulative_baseline", "cumulative", n_min=n_min),
           Method("fixed_baseline_cal", "fixed", n_ref=n_ref, calibrate=True),
           Method("cumulative_baseline_cal", "cumulative", n_min=n_min, calibrate=True)]
    if population:
        out.append(Method("population_threshold", "population"))
    if persistence:
        out.append(Method("persistence_residual", "persistence", delta=delta))
    return out


@dataclass
class Run:
    z: np.ndarray
    point: np.ndarray
    regime: np.ndarray
    operating: np.ndarray
    state: np.ndarray
    change_points: list = field(default_factory=list)

    @property
    def alert(self) -> np.ndarray:
        """Any alert raised to the user: a point deviation or a detected regime change."""
        return self.point | self.regime


def run_personal(x, window=30, n_min=7, tau=3.0, regime="cusum", regime_params=None, suppress=7,
                 one_sided=None, calibrate=False, prewhiten=False) -> Run:
    """Stream the series through the detector with ``reset``/``step`` (same result as ``run``)."""
    cfg = DetectorConfig(window=window, n_min=min(n_min, window), tau=tau, one_sided=one_sided,
                         regime=regime, regime_params=dict(regime_params or {}), suppress=suppress,
                         calibrate=calibrate, prewhiten=prewhiten)
    det = PersonalBaselineDetector(cfg)
    det.reset()
    n = len(x)
    z = np.full(n, np.nan)
    point = np.zeros(n, dtype=bool)
    reg = np.zeros(n, dtype=bool)
    state = np.empty(n, dtype=object)
    for i in range(n):
        v = x[i]
        r = det.step(v, bool(np.isfinite(v)))
        z[i] = r["z"]
        point[i] = r["point_flag"]
        reg[i] = r["regime_change"]
        state[i] = r["state"]
    operating = np.isin(state, list(OPERATING_STATES))
    return Run(z, point, reg, operating, state, list(det.change_points))


def _from_frame(out: pd.DataFrame) -> Run:
    state = out["state"].to_numpy(dtype=object)
    return Run(out["z"].to_numpy(dtype=float), out["point_flag"].to_numpy(dtype=bool),
               out["regime_change"].to_numpy(dtype=bool), np.isin(state, list(OPERATING_STATES)), state, [])


def _rethreshold(base: Run, tau: float, one_sided=None) -> Run:
    with np.errstate(invalid="ignore"):
        point = base.operating & np.asarray(point_rule(base.z, tau, one_sided), dtype=bool)
    return Run(base.z, point, base.regime, base.operating, base.state, [])


def run_method(method: Method, x, taus, pop_stat=None, one_sided=None, regime_params=None,
               suppress=7) -> dict:
    """Run a method at every threshold. Returns {threshold: Run} ({} when the method cannot run).

    For the fixed, cumulative and population methods z does not depend on tau, so they run once and are
    re-thresholded. The persistence rule has one threshold, ``delta`` in bpm.
    """
    x = np.asarray(x, dtype=float)
    taus = list(taus)
    if method.kind == "personal":
        return {t: run_personal(x, method.window, method.n_min, t, method.regime, regime_params, suppress,
                                one_sided, method.calibrate, method.prewhiten) for t in taus}
    if method.kind == "fixed":
        base = _from_frame(baselines.fixed_baseline(x, n_ref=method.n_ref, tau=taus[0], one_sided=one_sided,
                                                 calibrate=method.calibrate))
    elif method.kind == "cumulative":
        base = _from_frame(baselines.cumulative_baseline(x, n_min=method.n_min, tau=taus[0], one_sided=one_sided,
                                                      calibrate=method.calibrate))
    elif method.kind == "population":
        if pop_stat is None:
            return {}
        base = _from_frame(baselines.population_threshold(x, pop_stat[0], pop_stat[1], tau=taus[0],
                                                          one_sided=one_sided))
    elif method.kind == "persistence":
        return {method.delta: _from_frame(baselines.persistence_residual(x, delta=method.delta))}
    else:
        raise ValueError(method.kind)
    return {t: _rethreshold(base, t, one_sided) for t in taus}


def episode_stats(flags, mask, operating):
    """(n_evaluable, detection_rate, mean_delay) over the injected episodes.

    An episode is evaluable when the method operates in at least one of its periods. The delay is the
    number of periods from the episode start to the first alert inside the episode (0 = first period).
    """
    flags = np.asarray(flags, dtype=bool)
    operating = np.asarray(operating, dtype=bool)
    n_eval, hits, delays = 0, 0, []
    for s, e in metrics.episodes_from_mask(mask):
        if not operating[s:e].any():
            continue
        n_eval += 1
        idx = np.flatnonzero(flags[s:e])
        if len(idx):
            hits += 1
            delays.append(int(idx[0]))
    if n_eval == 0:
        return 0, float("nan"), float("nan")
    return n_eval, hits / n_eval, (float(np.mean(delays)) if delays else float("nan"))


def inject_at(x, start: int, duration: int, magnitude: float, unit: float, sign: int = 1):
    """SIMULATION: add sign * magnitude * unit to periods [start, start + duration). Returns (y, mask)."""
    y = np.array(x, dtype=float)
    mask = np.zeros(len(y), dtype=bool)
    y[start:start + duration] += sign * magnitude * unit
    mask[start:start + duration] = True
    return y, mask


def mad_unit(x, scale="scaled_mad") -> float:
    """Injection unit of a person's series (1.4826 * MAD by default, the scale of the detector's z)."""
    return float(inject.series_mad_unit(x, scale))


def derive_seed(*parts) -> int:
    """Stable integer seed from ints and strings (independent of PYTHONHASHSEED)."""
    ent = [p if isinstance(p, (int, np.integer)) else zlib.crc32(str(p).encode()) for p in parts]
    return int(np.random.SeedSequence([int(e) & 0xFFFFFFFF for e in ent]).generate_state(1)[0])


def valid_positions(x) -> np.ndarray:
    return np.flatnonzero(np.isfinite(np.asarray(x, dtype=float)))


# Statistics across people --------------------------------------------------------------------------

def boot_ci(values, stat: str = "mean", n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap over the units in ``values`` (people). Returns (estimate, low, high, n)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    f = {"mean": np.mean, "median": np.median}[stat]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    est = float(f(v))
    if len(v) < 2 or n_boot <= 0:
        return est, float("nan"), float("nan"), len(v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boots = f(v[idx], axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return est, float(lo), float(hi), len(v)


def boot_groups_stat(groups: dict, fn, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Bootstrap a statistic of a dict person -> values by resampling people. Returns (est, low, high)."""
    keys = list(groups)
    est = fn(groups)
    if len(keys) < 2 or n_boot <= 0:
        return est, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), size=len(keys))
        boots.append(fn({i: groups[keys[j]] for i, j in enumerate(pick)}))
    boots = np.asarray(boots, dtype=float)
    boots = boots[np.isfinite(boots)]
    if len(boots) == 0:
        return est, float("nan"), float("nan")
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return est, float(lo), float(hi)


def summarize_people(df: pd.DataFrame, by: list, value_cols: list, n_boot: int = 2000, seed: int = 0,
                     unit: str = "people"):
    """For each group in ``by``, mean over people with a bootstrap CI and the median, per value column.

    ``df`` must have one row per person (and group), or one row per ``unit`` when the resampled units are
    something else (repetitions in E4). Output columns: <col>_mean, <col>_ci_low, <col>_ci_high,
    <col>_median, n_<unit>_<col>.
    """
    rows = []
    for key, g in df.groupby(by, sort=False, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        for c in value_cols:
            est, lo, hi, n = boot_ci(g[c].to_numpy(), "mean", n_boot, derive_seed(seed, c, *map(str, key)))
            row[f"{c}_mean"], row[f"{c}_ci_low"], row[f"{c}_ci_high"] = est, lo, hi
            vals = g[c].to_numpy(dtype=float)
            row[f"{c}_median"] = float(np.nanmedian(vals)) if np.isfinite(vals).any() else float("nan")
            row[f"n_{unit}_{c}"] = n
        rows.append(row)
    return pd.DataFrame(rows)
