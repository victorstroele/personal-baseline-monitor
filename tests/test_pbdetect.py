"""Tests for the pbdetect package.

All series used here are synthetic fixtures generated inside this file (the
generator names contain ``synthetic``). They exist only to check the code and
are never written to ``results/`` nor described as measured data.
"""

import math

import numpy as np
import pandas as pd
import pytest

from pbdetect import (
    MAD_SCALE,
    OUTPUT_COLUMNS,
    DetectorConfig,
    PersonalBaselineDetector,
    baselines,
    inject,
    metrics,
)


# Synthetic fixtures ---------------------------------------------------------

def synthetic_noise_series(n=120, level=50.0, sd=1.0, seed=0):
    """Gaussian noise around a constant level (synthetic, tests only)."""
    rng = np.random.default_rng(seed)
    return level + rng.normal(0.0, sd, n)


def synthetic_step_series(n=120, level=50.0, sd=1.0, step_at=60, step=10.0, seed=0):
    """Noise plus a sustained step starting at ``step_at`` (synthetic, tests only)."""
    x = synthetic_noise_series(n, level, sd, seed)
    x[step_at:] += step
    return x


def synthetic_series_with_gaps(n=100, seed=1, frac_missing=0.2):
    """Noise series with randomly placed NaN periods (synthetic, tests only)."""
    rng = np.random.default_rng(seed)
    x = synthetic_noise_series(n, seed=seed)
    missing = rng.random(n) < frac_missing
    missing[:3] = False
    x[missing] = np.nan
    return x


@pytest.fixture
def synthetic_noise():
    return synthetic_noise_series()


def floored_mad(past, frac=0.01, floor_abs=1e-6):
    """Unscaled MAD with the default floor of the package."""
    m = np.median(past)
    return max(np.median(np.abs(past - m)), frac * abs(m), floor_abs)


def run(values, valid=None, **cfg):
    return PersonalBaselineDetector(DetectorConfig(**cfg)).run(values, valid=valid)


# Detector: schema and configuration ----------------------------------------

def test_output_schema(synthetic_noise):
    out = run(synthetic_noise)
    assert list(out.columns) == OUTPUT_COLUMNS
    assert len(out) == len(synthetic_noise)
    assert out["point_flag"].dtype == bool
    assert out["regime_change"].dtype == bool
    assert isinstance(out.attrs["change_points"], list)


def test_empty_and_all_missing_series():
    out = run([])
    assert list(out.columns) == OUTPUT_COLUMNS and len(out) == 0
    out = run([np.nan] * 5)
    assert (out["state"] == "missing").all()
    assert not out["point_flag"].any() and not out["regime_change"].any()


def test_series_index_is_kept(synthetic_noise):
    idx = pd.date_range("2025-01-01", periods=len(synthetic_noise), freq="D")
    out = run(pd.Series(synthetic_noise, index=idx))
    assert out.index.equals(idx)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window": 0},
        {"n_min": 0},
        {"window": 10, "n_min": 11},
        {"tau": 0},
        {"one_sided": "up"},
        {"regime": "bocpd"},
        {"suppress": -1},
        {"mad_floor_frac": -0.1},
        {"regime": "cusum", "regime_params": {"lam": 3.0}},
    ],
)
def test_invalid_config_raises(kwargs):
    with pytest.raises(ValueError):
        DetectorConfig(**kwargs)


def test_regime_params_override_defaults():
    cfg = DetectorConfig(regime="page_hinkley", regime_params={"lam": 5.0})
    assert cfg.resolved_regime_params() == {"delta": 0.5, "lam": 5.0, "z_clip": 3.0}
    assert DetectorConfig(regime="none").regime is None


def test_streaming_equals_batch(synthetic_noise):
    x = synthetic_noise.copy()
    x[[10, 40]] = np.nan
    x[70:] += 8.0
    det = PersonalBaselineDetector(DetectorConfig(window=14))
    batch = det.run(x)
    det.reset()
    rows = [det.step(v, valid=bool(np.isfinite(v))) for v in x]
    stream = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    pd.testing.assert_frame_equal(batch, stream, check_dtype=False)
    assert det.step(None)["state"] == "missing"


# Detector: causality --------------------------------------------------------

@pytest.mark.parametrize("regime", ["cusum", "page_hinkley", None])
@pytest.mark.parametrize("cut", [5, 20, 59, 61, 64, 90])
def test_changing_future_never_changes_past(regime, cut):
    x = synthetic_step_series(seed=3)
    x[[15, 33]] = np.nan
    x[45] += 30.0
    base = run(x, window=14, regime=regime)
    rng = np.random.default_rng(cut)
    y = x.copy()
    y[cut + 1:] = rng.normal(80.0, 20.0, len(y) - cut - 1)
    y[cut + 1::7] = np.nan
    other = run(y, window=14, regime=regime)
    pd.testing.assert_frame_equal(base.iloc[: cut + 1], other.iloc[: cut + 1])


def test_baseline_of_t_does_not_use_x_t(synthetic_noise):
    x = synthetic_noise
    base = run(x)
    for t in [10, 30, 77]:
        y = x.copy()
        y[t] = x[t] + 1000.0
        other = run(y)
        assert other["baseline_median"][t] == base["baseline_median"][t]
        assert other["baseline_mad"][t] == base["baseline_mad"][t]
        assert other["z"][t] != base["z"][t]


# Detector: baseline, window, z ---------------------------------------------

def test_z_score_hand_computed():
    # Window 9,10,10,11,12,12,13: median 11, |dev| 0,1,1,1,1,2,2 -> MAD 1.
    x = [10, 12, 11, 13, 9, 10, 12, 20]
    out = run(x, window=7, n_min=7, regime=None)
    assert (out["state"][:7] == "warmup").all()
    assert out["baseline_median"][7] == 11.0
    assert out["baseline_mad"][7] == 1.0
    assert out["z"][7] == pytest.approx(9.0 / MAD_SCALE)
    assert out["point_flag"][7] and out["state"][7] == "point"


@pytest.mark.parametrize("window", [14, 30, 60])
def test_rolling_window_of_last_w_periods(window):
    x = synthetic_noise_series(n=150, seed=5)
    out = run(x, window=window, n_min=7, tau=1e9, regime=None)
    for t in range(7, len(x)):
        past = x[max(0, t - window):t]
        m = np.median(past)
        assert out["baseline_median"][t] == pytest.approx(m)
        assert out["baseline_mad"][t] == pytest.approx(floored_mad(past))


def test_mad_floor_on_constant_series():
    x = np.full(20, 100.0)
    x[15] = 105.0
    out = run(x, mad_floor_frac=0.01, regime=None)
    assert out["baseline_mad"][10] == pytest.approx(1.0)  # 0.01 * 100
    assert out["z"][10] == 0.0
    assert out["z"][15] == pytest.approx(5.0 / MAD_SCALE)
    assert out["point_flag"][15]
    zero = run(np.zeros(10), regime=None)
    assert zero["baseline_mad"][9] == pytest.approx(1e-6)
    assert np.isfinite(zero["z"][7:]).all()


def test_one_sided_flags():
    x = synthetic_noise_series(n=60, seed=7)
    x[30] += 20.0
    x[40] -= 20.0
    both = run(x, regime=None)
    high = run(x, regime=None, one_sided="high")
    low = run(x, regime=None, one_sided="low")
    assert both["point_flag"][30] and both["point_flag"][40]
    assert high["point_flag"][30] and not high["point_flag"][40]
    assert low["point_flag"][40] and not low["point_flag"][30]
    assert not high["point_flag"][x < 45].any()
    assert not low["point_flag"][x > 55].any()


# Detector: missing periods and n_min ---------------------------------------

def test_nan_periods_are_missing_and_skipped_by_the_window():
    x = synthetic_series_with_gaps()
    out = run(x, window=14, tau=1e9, regime=None)
    nan = ~np.isfinite(x)
    assert (out["state"][nan] == "missing").all()
    assert out["value"][nan].isna().all() and out["z"][nan].isna().all()
    assert not out["point_flag"][nan].any()
    valid_pos = np.flatnonzero(~nan)
    for i, t in enumerate(valid_pos):
        if i < 7:
            assert out["state"][t] == "warmup"
            continue
        past = x[valid_pos[max(0, i - 14):i]]
        assert out["baseline_median"][t] == pytest.approx(np.median(past))


def test_valid_mask_equals_nan():
    x = synthetic_noise_series(n=80, seed=2)
    valid = np.ones(len(x), dtype=bool)
    valid[[4, 20, 21, 50]] = False
    y = x.copy()
    y[~valid] = np.nan
    pd.testing.assert_frame_equal(run(x, valid=valid), run(y))


def test_n_min_counts_valid_periods():
    x = synthetic_noise_series(n=30, seed=4)
    x[[1, 3]] = np.nan
    out = run(x, n_min=5, regime=None)
    # Valid periods 0, 2, 4, 5, 6 form the warm-up. Scoring starts at 7.
    assert list(out["state"][:7]) == ["warmup", "missing", "warmup", "missing",
                                      "warmup", "warmup", "warmup"]
    assert out["z"][:7].isna().all()
    assert np.isfinite(out["z"][7])
    out10 = run(x, n_min=10, regime=None)
    assert out10["z"][:12].isna().all() and np.isfinite(out10["z"][12])


# Detector: point deviations -------------------------------------------------

def test_large_spike_is_flagged_and_not_absorbed(synthetic_noise):
    x = synthetic_noise.copy()
    spike = 60
    x[spike] += 40.0
    out = run(x)
    assert out["point_flag"][spike] and out["state"][spike] == "point"
    assert not out["regime_change"].any()
    # Without the spike value the baseline after it must be identical.
    y = x.copy()
    y[spike] = np.nan
    ref = run(y)
    cols = ["baseline_median", "baseline_mad", "z"]
    pd.testing.assert_frame_equal(out.loc[spike + 1:, cols], ref.loc[spike + 1:, cols])


def test_spike_enters_window_when_exclusion_is_off(synthetic_noise):
    x = synthetic_noise.copy()
    x[60] += 40.0
    kept = run(x, regime=None, exclude_flagged=False, window=14)
    past = x[61 - 14:61]
    assert kept["baseline_mad"][61] == pytest.approx(floored_mad(past))
    assert kept["baseline_median"][61] == pytest.approx(np.median(past))


# Detector: regime change ----------------------------------------------------

STEP_AT = 60


@pytest.fixture
def synthetic_step():
    return synthetic_step_series(step_at=STEP_AT, step=10.0, seed=0)


def test_step_triggers_cusum_and_reanchors(synthetic_step):
    x = synthetic_step
    cfg = DetectorConfig()
    out = PersonalBaselineDetector(cfg).run(x)
    changes = out.attrs["change_points"]
    assert len(changes) == 1
    d, start = changes[0]["detected_at"], changes[0]["estimated_start"]
    # z is clipped at 3 and k = 0.5, so the sum grows by 2.5 per period and
    # crosses h = 8 within four periods of the step.
    assert STEP_AT <= d <= STEP_AT + 3
    assert STEP_AT - 5 <= start <= STEP_AT
    assert out["regime_change"][d] and out["state"][d] == "regime_change"
    assert int(out["regime_change"].sum()) == 1
    # Re-anchoring: history before ``start`` is discarded. The periods after
    # the change rebuild the baseline until n_min values are available.
    after = out["state"][d + 1:]
    s = d + 1 + int(np.argmax(after.to_numpy() != "reanchor"))
    assert s - start == cfg.n_min
    assert (out["state"][d + 1:s] == "reanchor").all()
    assert out["baseline_median"][s] == pytest.approx(np.median(x[start:s]))
    # Point alerts are suppressed up to d + suppress.
    assert (out["state"][s:d + cfg.suppress + 1] == "suppressed").all()
    assert not out["point_flag"][d:d + cfg.suppress + 1].any()
    assert out["baseline_median"].iloc[-1] == pytest.approx(60.0, abs=1.5)
    # After re-anchoring the new level is the normal pattern.
    assert int(out["point_flag"][d + cfg.suppress + 1:].sum()) <= 2


def test_without_regime_test_a_step_locks_out(synthetic_step):
    out = run(synthetic_step, regime=None)
    post = out["point_flag"][STEP_AT:]
    assert post.mean() > 0.9
    assert out["baseline_median"].iloc[-1] == pytest.approx(50.0, abs=1.0)


def test_step_triggers_page_hinkley(synthetic_step):
    out = run(synthetic_step, regime="page_hinkley")
    changes = out.attrs["change_points"]
    assert len(changes) >= 1
    assert STEP_AT <= changes[0]["detected_at"] <= STEP_AT + 5
    assert changes[0]["estimated_start"] <= changes[0]["detected_at"]
    assert out["baseline_median"].iloc[-1] == pytest.approx(60.0, abs=1.5)


def test_downward_step_is_detected():
    x = synthetic_step_series(step_at=STEP_AT, step=-10.0, seed=0)
    out = run(x)
    assert len(out.attrs["change_points"]) == 1
    assert STEP_AT <= out.attrs["change_points"][0]["detected_at"] <= STEP_AT + 3


def test_suppression_interval(synthetic_step):
    x = synthetic_step
    cfg = DetectorConfig(suppress=7)
    base = PersonalBaselineDetector(cfg).run(x)
    d = base.attrs["change_points"][0]["detected_at"]
    last_muted = d + cfg.suppress
    assert base["state"][last_muted] == "suppressed"
    y = x.copy()
    y[last_muted] += 50.0
    y[last_muted + 5] += 50.0
    out = PersonalBaselineDetector(cfg).run(y)
    assert out["state"][last_muted] == "suppressed" and not out["point_flag"][last_muted]
    assert out["point_flag"][last_muted + 5] and out["state"][last_muted + 5] == "point"


def test_short_episode_does_not_trigger_regime_change(synthetic_noise):
    # With z clipped at 3, k = 0.5 and h = 8, three extreme periods add 7.5.
    x = synthetic_noise.copy()
    x[60:63] += 40.0
    x[63:] = 50.0  # flat afterwards, z = 0 shrinks the sum
    out = run(x)
    assert out["point_flag"][60:63].all()
    assert not out["regime_change"].any()


# Comparison baselines ------------------------------------------------------

def test_baselines_share_the_schema(synthetic_noise):
    x = synthetic_noise
    outs = [
        baselines.fixed_baseline(x),
        baselines.cumulative_baseline(x),
        baselines.population_threshold(x, 50.0, 0.7),
        baselines.persistence_residual(x),
    ]
    for out in outs:
        assert list(out.columns) == OUTPUT_COLUMNS
        assert len(out) == len(x)
        assert out["point_flag"].dtype == bool
        assert not out["regime_change"].any()
        assert out.attrs["change_points"] == []


def test_fixed_baseline_uses_first_30_valid_and_never_updates():
    x = synthetic_step_series(n=100, step_at=60, step=10.0, seed=6)
    x[[2, 5]] = np.nan
    out = baselines.fixed_baseline(x, n_ref=30)
    ref = x[np.isfinite(x)][:30]
    m = np.median(ref)
    mad = np.median(np.abs(ref - m))
    last_ref = np.flatnonzero(np.isfinite(x))[29]
    assert last_ref == 31
    assert (out["state"][:last_ref + 1][np.isfinite(x[:last_ref + 1])] == "warmup").all()
    assert out["z"][:last_ref + 1].isna().all()
    assert np.allclose(out["baseline_median"][last_ref + 1:], m)
    assert np.allclose(out["baseline_mad"][last_ref + 1:], mad)
    # The step is never absorbed.
    assert out["point_flag"][60:].all()
    short = baselines.fixed_baseline(x[:20])
    assert out["z"].notna().any() and short["z"].isna().all()


def test_cumulative_baseline_uses_all_past_including_flagged():
    x = synthetic_noise_series(n=50, seed=8)
    x[[3, 9]] = np.nan
    x[20] += 30.0
    out = baselines.cumulative_baseline(x, n_min=7)
    valid_pos = np.flatnonzero(np.isfinite(x))
    assert (out["state"][valid_pos[:7]] == "warmup").all()
    assert out["point_flag"][20]
    for i, t in enumerate(valid_pos[7:], start=7):
        past = x[valid_pos[:i]]
        assert out["baseline_median"][t] == pytest.approx(np.median(past))
        assert out["baseline_mad"][t] == pytest.approx(floored_mad(past))


def test_population_threshold_leave_one_out_by_hand():
    groups = {"a": [1.0, 2.0, 3.0], "b": [10.0, 11.0, np.nan], "c": [20.0]}
    stats = baselines.leave_one_out_population_stats(groups)
    # Without a: 10, 11, 20 -> median 11, |dev| 1, 0, 9 -> MAD 1.
    assert stats["a"] == (11.0, 1.0)
    # Without b: 1, 2, 3, 20 -> median 2.5, |dev| 1.5, 0.5, 0.5, 17.5 -> MAD 1.
    assert stats["b"] == (2.5, 1.0)
    # Without c: 1, 2, 3, 10, 11 -> median 3, |dev| 2, 1, 0, 7, 8 -> MAD 2.
    assert stats["c"] == (3.0, 2.0)
    out = baselines.population_threshold([5.0, np.nan, 11.0, 20.0], *stats["a"])
    assert list(out["state"]) == ["point", "missing", "normal", "point"]
    assert out["z"][0] == pytest.approx(-6.0 / MAD_SCALE)
    assert out["z"][2] == 0.0
    with pytest.raises(ValueError):
        baselines.population_threshold([1.0], np.nan, 1.0)
    with pytest.raises(ValueError):
        baselines.leave_one_out_population_stats({"only": [1.0, 2.0]})


def test_persistence_residual_by_hand():
    x = [60.0, 62.0, 80.0, 81.0, np.nan, 100.0, 70.0]
    out = baselines.persistence_residual(x, delta=15.0)
    # Residuals: -, 2, 18, 1, -, - (predecessor missing), -30.
    assert list(out["point_flag"]) == [False, False, True, False, False, False, True]
    assert list(out["state"]) == ["warmup", "normal", "point", "normal",
                                  "missing", "warmup", "point"]
    assert out["baseline_median"][2] == 62.0
    assert out["z"][6] == pytest.approx(-30.0 / 15.0)
    # Two exceedances among the last three periods.
    y = [60.0, 80.0, 60.0, 61.0, 62.0, 90.0, 60.0]
    k2 = baselines.persistence_residual(y, delta=15.0, k=2, w=3)
    assert list(k2["point_flag"]) == [False, False, True, True, False, False, True]
    with pytest.raises(ValueError):
        baselines.persistence_residual(y, k=3, w=2)


@pytest.mark.parametrize("method", ["fixed", "cumulative", "persistence"])
def test_baselines_are_causal(method):
    funcs = {
        "fixed": lambda v: baselines.fixed_baseline(v, n_ref=30),
        "cumulative": baselines.cumulative_baseline,
        "persistence": lambda v: baselines.persistence_residual(v, delta=2.0),
    }
    x = synthetic_series_with_gaps(n=80, seed=9)
    base = funcs[method](x)
    for cut in [10, 35, 60]:
        y = x.copy()
        y[cut + 1:] = 200.0
        other = funcs[method](y)
        pd.testing.assert_frame_equal(base.iloc[: cut + 1], other.iloc[: cut + 1])


# Injection ------------------------------------------------------------------

def test_point_injection_is_reproducible_and_exact():
    x = synthetic_series_with_gaps(n=200, seed=11, frac_missing=0.1)
    original = x.copy()
    a, mask_a = inject.inject_point_deviations(x, n_episodes=5, magnitude_mad=2.0,
                                               duration=3, seed=42, min_start=30)
    b, mask_b = inject.inject_point_deviations(x, n_episodes=5, magnitude_mad=2.0,
                                               duration=3, seed=42, min_start=30)
    c, mask_c = inject.inject_point_deviations(x, n_episodes=5, magnitude_mad=2.0,
                                               duration=3, seed=7, min_start=30)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(mask_a, mask_b)
    assert not np.array_equal(mask_a, mask_c)
    np.testing.assert_array_equal(x, original)  # input untouched
    unit = inject.series_mad_unit(x)
    assert unit == pytest.approx(np.nanmedian(np.abs(x - np.nanmedian(x))))
    fin = np.isfinite(x)
    np.testing.assert_allclose(a[mask_a & fin] - x[mask_a & fin], 2.0 * unit)
    np.testing.assert_array_equal(a[~mask_a], x[~mask_a])
    assert np.array_equal(np.isfinite(a), fin)  # NaN stays NaN
    episodes = metrics.episodes_from_mask(mask_a)
    assert len(episodes) == 5
    assert all(e - s == 3 for s, e in episodes)
    assert all(np.isfinite(x[s]) and s >= 30 for s, _ in episodes)
    gaps = [episodes[i + 1][0] - episodes[i][1] for i in range(4)]
    assert min(gaps) >= 3


def test_point_injection_direction_scale_and_errors():
    x = synthetic_noise_series(n=100, seed=12)
    unit = inject.series_mad_unit(x, scale="scaled_mad")
    assert unit == pytest.approx(MAD_SCALE * inject.series_mad_unit(x))
    low, mask = inject.inject_point_deviations(x, 2, 1.5, seed=0, direction=-1,
                                               scale="scaled_mad")
    np.testing.assert_allclose(low[mask] - x[mask], -1.5 * unit)
    fixed, mask = inject.inject_point_deviations(x, 2, 1.0, seed=0, unit=4.0)
    np.testing.assert_allclose(fixed[mask] - x[mask], 4.0)
    rnd, mask = inject.inject_point_deviations(x, 6, 1.0, seed=3, direction="random", unit=1.0)
    assert set(np.round(rnd[mask] - x[mask], 9)) <= {-1.0, 1.0}
    with pytest.raises(ValueError):
        inject.inject_point_deviations(x[:10], n_episodes=5, magnitude_mad=1.0, duration=3)
    with pytest.raises(ValueError):
        inject.inject_point_deviations(np.ones(10), 1, 1.0)  # MAD of zero


def test_step_and_ramp_injection():
    x = synthetic_noise_series(n=100, seed=13)
    s1, m1 = inject.inject_step(x, 3.0, seed=5, min_start=40, min_tail=20)
    s2, m2 = inject.inject_step(x, 3.0, seed=5, min_start=40, min_tail=20)
    np.testing.assert_array_equal(s1, s2)
    np.testing.assert_array_equal(m1, m2)
    pos = int(m1.argmax())
    assert 40 <= pos <= 80 and m1[pos:].all() and not m1[:pos].any()
    unit = inject.series_mad_unit(x)
    np.testing.assert_allclose(s1[pos:] - x[pos:], 3.0 * unit)
    np.testing.assert_array_equal(s1[:pos], x[:pos])
    r, mr = inject.inject_ramp(x, 4.0, ramp_length=4, position=50, unit=1.0)
    np.testing.assert_allclose((r - x)[50:56], [1.0, 2.0, 3.0, 4.0, 4.0, 4.0])
    assert not (r - x)[:50].any() and int(mr.argmax()) == 50
    with pytest.raises(ValueError):
        inject.inject_step(x, 1.0, position=200)


# Metrics --------------------------------------------------------------------

def test_detection_rate_and_false_alerts_by_hand():
    mask = np.zeros(20, dtype=bool)
    mask[[2, 3, 4]] = True
    mask[10] = True
    mask[[15, 16]] = True
    flags = np.zeros(20, dtype=bool)
    flags[[3, 7, 16, 18]] = True
    assert metrics.episodes_from_mask(mask) == [(2, 5), (10, 11), (15, 17)]
    assert metrics.detection_rate(flags, mask) == pytest.approx(2 / 3)
    # 14 non-injected periods, 2 alerts there (7 and 18).
    assert metrics.false_alerts_per_30(flags, mask) == pytest.approx(2 * 30 / 14)
    # A guard of 2 periods after each episode removes 5, 6, 11, 12, 17, 18.
    assert metrics.false_alerts_per_30(flags, mask, guard=2) == pytest.approx(1 * 30 / 8)
    evaluable = np.ones(20, dtype=bool)
    evaluable[:8] = False
    # Left: 8, 9, 11, 12, 13, 14, 17, 18, 19 -> 9 periods, 1 alert (18).
    assert metrics.false_alerts_per_30(flags, mask, evaluable=evaluable) == pytest.approx(30 / 9)
    assert metrics.false_alerts_per_30(flags) == pytest.approx(4 * 30 / 20)
    assert math.isnan(metrics.detection_rate(flags, np.zeros(20, dtype=bool)))


def test_detection_delay_by_hand():
    flags = np.zeros(30, dtype=bool)
    flags[[5, 14]] = True
    assert metrics.detection_delay(flags, 10) == 4.0
    assert metrics.detection_delay(flags, 14) == 0.0
    assert math.isnan(metrics.detection_delay(flags, 15))
    assert math.isnan(metrics.detection_delay(flags, 10, horizon=3))
    assert metrics.detection_delay(flags, 10, horizon=4) == 4.0


def test_alert_rate_per_block_by_hand():
    flags = np.array([1, 0, 0, 1, 1, 0, 0, 0, 0, 1], dtype=bool)
    by_len = metrics.alert_rate_per_block(flags, 4, per=30)
    assert list(by_len["block"]) == [0, 1, 2]
    assert list(by_len["n_periods"]) == [4, 4, 2]
    assert list(by_len["n_alerts"]) == [2, 1, 1]
    np.testing.assert_allclose(by_len["rate"], [15.0, 7.5, 15.0])
    labels = ["2025-01"] * 3 + ["2025-02"] * 5 + ["2025-03"] * 2
    evaluable = np.ones(10, dtype=bool)
    evaluable[0] = False
    by_month = metrics.alert_rate_per_block(flags, labels, evaluable=evaluable)
    assert list(by_month["block"]) == ["2025-01", "2025-02", "2025-03"]
    assert list(by_month["n_periods"]) == [2, 5, 2]
    assert list(by_month["n_alerts"]) == [0, 2, 1]
    np.testing.assert_allclose(by_month["rate"], [0.0, 12.0, 15.0])


def test_icc_unbalanced_by_hand():
    # Groups a = 1, 2, 3 (mean 2), b = 4, 6 (mean 5), c = 7, 9, 8, 8 (mean 8).
    # N = 9, grand mean = 48 / 9 = 16 / 3.
    # SSB = 3 (2 - 16/3)^2 + 2 (5 - 16/3)^2 + 4 (8 - 16/3)^2
    #     = (300 + 2 + 256) / 9 = 62, MSB = 62 / 2 = 31.
    # SSW = 2 + 2 + 2 = 6, MSW = 6 / (9 - 3) = 1.
    # n0 = (9 - (9 + 4 + 16) / 9) / 2 = 26 / 9.
    # ICC = (31 - 1) / (31 + (26/9 - 1) * 1) = 270 / 296 = 135 / 148.
    groups = {"a": [1, 2, 3, np.nan], "b": [4, 6], "c": [7, 9, 8, 8]}
    res = metrics.icc_oneway(groups)
    assert res["k"] == 3 and res["n_total"] == 9
    assert res["msb"] == pytest.approx(31.0)
    assert res["msw"] == pytest.approx(1.0)
    assert res["n0"] == pytest.approx(26 / 9)
    assert res["icc"] == pytest.approx(135 / 148)
    # Identical people: MSB = 0, MSW = 2, n0 = 2 -> ICC = -2 / 2 = -1.
    assert metrics.icc_oneway([[1, 3], [1, 3]])["icc"] == pytest.approx(-1.0)
    assert math.isnan(metrics.icc_oneway({"a": [1, 2, 3]})["icc"])
    assert math.isnan(metrics.icc_oneway({"a": [1], "b": [2]})["icc"])


def test_icc_balanced_matches_textbook_formula():
    # Balanced case: n0 equals the group size.
    groups = [[2, 4], [6, 8], [10, 12]]
    res = metrics.icc_oneway(groups)
    # Means 3, 7, 11, grand 7. SSB = 2 (16 + 0 + 16) = 64, MSB = 32.
    # SSW = 2 + 2 + 2 = 6, MSW = 6 / 3 = 2. ICC = 30 / (32 + 2) = 15 / 17.
    assert res["n0"] == pytest.approx(2.0)
    assert res["icc"] == pytest.approx(15 / 17)


def test_cv_and_relative_mad_by_hand():
    groups = {"a": [1, 2, 3], "b": [4, 6], "c": [7, 9, 8, 8], "d": [5]}
    cv = metrics.within_person_cv(groups)
    assert cv["a"] == pytest.approx(0.5)  # SD 1, mean 2
    assert cv["b"] == pytest.approx(math.sqrt(2) / 5)
    assert cv["c"] == pytest.approx(math.sqrt(2 / 3) / 8)
    assert math.isnan(cv["d"])
    rel = metrics.relative_mad(groups)
    assert rel["a"] == pytest.approx(0.5)  # MAD 1, median 2
    assert rel["b"] == pytest.approx(1 / 5)  # median 5, |dev| 1, 1
    assert rel["c"] == pytest.approx(0.5 / 8)  # median 8, |dev| 1, 1, 0, 0
    assert rel["d"] == 0.0
    assert metrics.relative_mad(groups, scaled=True)["a"] == pytest.approx(MAD_SCALE * 0.5)
    three = {"a": [1, 2, 3], "b": [4, 6], "c": [7, 9, 8, 8]}
    assert metrics.between_person_cv(three) == pytest.approx(0.6)  # means 2, 5, 8
    summary = metrics.variability_summary(three)
    assert summary["n_people"] == 3 and summary["n_periods"] == 9
    assert summary["icc"] == pytest.approx(135 / 148)
    assert summary["between_cv"] == pytest.approx(0.6)
    assert summary["within_cv_median"] == pytest.approx(math.sqrt(2) / 5)
    assert summary["relative_mad_median"] == pytest.approx(0.2)


def test_injected_episode_detected_end_to_end():
    x = synthetic_noise_series(n=200, seed=21)
    y, mask = inject.inject_point_deviations(x, n_episodes=4, magnitude_mad=10.0,
                                             duration=1, seed=1, min_start=40,
                                             min_gap=20)
    out = run(y)
    assert metrics.detection_rate(out["point_flag"], mask) == 1.0
    evaluable = ~out["state"].isin(["missing", "warmup"]).to_numpy()
    rate = metrics.false_alerts_per_30(out["point_flag"], mask, evaluable=evaluable)
    assert 0.0 <= rate < 1.0
