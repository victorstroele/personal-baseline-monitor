"""Time alignment of camera beats with a reference RR sequence without clock."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AlignmentResult:
    offset_s: float            # camera time of the first reference beat
    cam_idx: np.ndarray        # indices of matched camera beats
    ref_idx: np.ndarray        # indices of matched reference beats
    matched_frac: float        # matched share of camera beats inside the reference span
    resid_mad_ms: float        # median absolute residual of matched beat times
    contrast: float            # second-best cost divided by best cost (>1 is better)
    reliable: bool


def _cost(cam, ref, tau, cap):
    """Mean capped distance from each camera beat to the nearest shifted reference beat."""
    r = ref + tau
    j = np.clip(np.searchsorted(r, cam), 1, len(r) - 1)
    d = np.minimum(np.abs(cam - r[j - 1]), np.abs(cam - r[j]))
    inside = (cam >= r[0] - cap) & (cam <= r[-1] + cap)
    if inside.sum() < 0.5 * len(cam):
        return np.inf
    return float(np.mean(np.minimum(d[inside], cap)))


def align_to_reference(cam_beats_s, ref_rr_ms, search_s=(-15.0, 15.0), step_s=0.01,
                       cap_s=0.15, tol_s=0.15, min_matched=0.8, max_mad_ms=40.0,
                       min_contrast=1.5):
    """Estimate the unknown offset between camera beats and a reference RR series.

    Reference beat times are the cumulative sum of the RR intervals, starting
    at zero. The offset ``tau`` is searched on a grid so that camera beats
    fall as close as possible to shifted reference beats. Because heart rate
    varies from beat to beat, only the true offset lines up most beats; a
    shift by one whole beat leaves the rest misaligned. The alignment is
    called reliable when at least ``min_matched`` of the camera beats inside
    the reference span find a partner within ``tol_s``, the median absolute
    time residual is below ``max_mad_ms`` and the best cost beats every
    offset more than 0.3 s away by a factor of ``min_contrast``.
    """
    cam = np.asarray(cam_beats_s, float)
    ref = np.concatenate([[0.0], np.cumsum(np.asarray(ref_rr_ms, float))]) / 1000.0
    empty = AlignmentResult(float("nan"), np.zeros(0, int), np.zeros(0, int),
                            0.0, float("nan"), float("nan"), False)
    if len(cam) < 8 or len(ref) < 8:
        return empty
    taus = np.arange(search_s[0], search_s[1] + step_s, step_s)
    costs = np.array([_cost(cam, ref, tau, cap_s) for tau in taus])
    if not np.isfinite(costs).any():
        return empty
    k = int(np.argmin(costs))
    tau = float(taus[k])
    far = np.abs(taus - tau) > 0.3
    second = float(np.min(costs[far])) if np.isfinite(costs[far]).any() else np.inf
    contrast = second / max(costs[k], 1e-9)

    def match(tau_):
        r = ref + tau_
        j = np.clip(np.searchsorted(r, cam), 1, len(r) - 1)
        j = np.where(np.abs(cam - r[j - 1]) <= np.abs(cam - r[j]), j - 1, j)
        res = cam - r[j]
        ok = np.abs(res) <= tol_s
        # keep one camera beat per reference beat (the closest)
        best = {}
        for i in np.flatnonzero(ok):
            if j[i] not in best or abs(res[i]) < abs(res[best[j[i]]]):
                best[j[i]] = i
        ci = np.array(sorted(best.values()), int)
        return ci, j[ci], res[ci]

    ci, ri, res = match(tau)
    if len(ci) >= 5:  # one refinement step with the median residual
        tau += float(np.median(res))
        ci, ri, res = match(tau)
    r = ref + tau
    inside = (cam >= r[0] - tol_s) & (cam <= r[-1] + tol_s)
    frac = len(ci) / max(int(inside.sum()), 1)
    mad = float(np.median(np.abs(res - np.median(res))) * 1000.0) if len(res) else float("nan")
    reliable = bool(frac >= min_matched and mad <= max_mad_ms and contrast >= min_contrast)
    return AlignmentResult(tau, ci, ri, float(frac), mad, float(contrast), reliable)
