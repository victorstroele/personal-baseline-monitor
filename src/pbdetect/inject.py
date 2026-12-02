"""Injection of simulated deviations into a real series.

Everything produced here is a SIMULATION and must be declared as such in any
text or result file. The functions never modify their input.

Magnitudes are given in MAD units of the person's own series. By default the
unit is the unscaled MAD of all valid values of the series passed in
(``scale="mad"``). ``scale="scaled_mad"`` uses 1.4826 * MAD, and ``unit``
overrides the computation with an explicit value in the unit of the series.
"""

from __future__ import annotations

import numpy as np

from .detector import MAD_SCALE


def series_mad_unit(values, scale="mad"):
    """Injection unit of a series: MAD (or 1.4826 * MAD) of its valid values."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        raise ValueError("series has no valid values")
    mad = float(np.median(np.abs(x - np.median(x))))
    if scale == "mad":
        return mad
    if scale == "scaled_mad":
        return MAD_SCALE * mad
    raise ValueError("scale must be 'mad' or 'scaled_mad'")


def _prepare(values, unit, scale, seed):
    x = np.array(values, dtype=float)  # copy
    if x.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if unit is None:
        unit = series_mad_unit(x, scale)
    if not unit > 0:
        raise ValueError("injection unit must be positive (series MAD is zero?)")
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    return x, float(unit), rng


def inject_point_deviations(values, n_episodes, magnitude_mad, duration=1, seed=0,
                            direction=1, min_start=0, min_gap=None, unit=None,
                            scale="mad"):
    """Add short deviation episodes at seeded random positions.

    Parameters
    ----------
    values : 1-D array-like
        Real series, NaN for missing periods.
    n_episodes : int
        Number of episodes to inject.
    magnitude_mad : float
        Size of the shift in MAD units (see module docstring).
    duration : int
        Length of each episode in periods.
    seed : int or numpy.random.Generator
        Source of randomness. The same seed gives the same result.
    direction : 1, -1 or "random"
        Sign of the shift. "random" draws one sign per episode.
    min_start : int
        First period at which an episode may start (use it to keep episodes
        out of the detector warm-up).
    min_gap : int, optional
        Minimum number of untouched periods between two episodes. Defaults to
        ``duration`` and must be at least 1 so that episodes stay separate.
    unit, scale :
        See module docstring.

    Returns
    -------
    (modified, mask) : (numpy.ndarray, numpy.ndarray of bool)
        ``mask`` is True for every period inside an episode. Episodes start
        on a valid period. Missing periods inside an episode stay missing.

    Raises
    ------
    ValueError
        If the requested number of non-overlapping episodes does not fit.
    """
    x, unit, rng = _prepare(values, unit, scale, seed)
    n = len(x)
    if duration < 1 or n_episodes < 0:
        raise ValueError("duration must be >= 1 and n_episodes >= 0")
    if min_gap is None:
        min_gap = duration
    if min_gap < 1:
        raise ValueError("min_gap must be >= 1")
    if direction not in (1, -1, "random"):
        raise ValueError("direction must be 1, -1 or 'random'")

    candidates = [s for s in range(max(0, min_start), n - duration + 1) if np.isfinite(x[s])]
    order = rng.permutation(len(candidates))
    blocked = np.zeros(n, dtype=bool)  # episode periods plus their gap
    starts = []
    for idx in order:
        if len(starts) == n_episodes:
            break
        s = candidates[idx]
        if blocked[s:s + duration].any():
            continue
        starts.append(s)
        blocked[max(0, s - min_gap):s + duration + min_gap] = True
    if len(starts) < n_episodes:
        raise ValueError(
            f"could only place {len(starts)} of {n_episodes} non-overlapping episodes"
        )

    mask = np.zeros(n, dtype=bool)
    for s in sorted(starts):
        sign = rng.choice([-1, 1]) if direction == "random" else direction
        x[s:s + duration] += sign * magnitude_mad * unit
        mask[s:s + duration] = True
    return x, mask


def _draw_position(x, rng, position, min_start, min_tail, length=1):
    n = len(x)
    if position is not None:
        if not 0 <= position < n:
            raise ValueError("position out of range")
        return int(position)
    last = n - max(min_tail, length)
    candidates = [s for s in range(max(0, min_start), last + 1) if np.isfinite(x[s])]
    if not candidates:
        raise ValueError("no valid position for the injection")
    return int(candidates[rng.integers(len(candidates))])


def inject_step(values, magnitude_mad, seed=0, position=None, min_start=0,
                min_tail=1, unit=None, scale="mad"):
    """Add a sustained step change from a seeded random position to the end.

    ``magnitude_mad`` may be negative for a downward step. ``min_tail`` is
    the minimum number of periods left after the start of the step. Pass
    ``position`` to choose the start instead of drawing it.

    Returns (modified, mask). ``mask`` is True from the first shifted period
    to the end of the series, so ``mask.argmax()`` is the change position.
    """
    x, unit, rng = _prepare(values, unit, scale, seed)
    start = _draw_position(x, rng, position, min_start, min_tail)
    x[start:] += magnitude_mad * unit
    mask = np.zeros(len(x), dtype=bool)
    mask[start:] = True
    return x, mask


def inject_ramp(values, magnitude_mad, ramp_length, seed=0, position=None,
                min_start=0, min_tail=None, unit=None, scale="mad"):
    """Add a linear ramp that reaches ``magnitude_mad`` and then holds it.

    At offset j (0-based) from the start the shift is
    ``magnitude_mad * unit * (j + 1) / ramp_length`` for j < ramp_length and
    the full magnitude afterwards. ``min_tail`` defaults to ``ramp_length``
    so that the whole ramp fits in the series.

    Returns (modified, mask). ``mask`` is True from the first period of the
    ramp to the end of the series.
    """
    if ramp_length < 1:
        raise ValueError("ramp_length must be >= 1")
    x, unit, rng = _prepare(values, unit, scale, seed)
    if min_tail is None:
        min_tail = ramp_length
    start = _draw_position(x, rng, position, min_start, min_tail)
    offsets = np.arange(len(x) - start)
    fraction = np.minimum((offsets + 1) / ramp_length, 1.0)
    x[start:] += magnitude_mad * unit * fraction
    mask = np.zeros(len(x), dtype=bool)
    mask[start:] = True
    return x, mask
