"""Tests for camppg using a synthetic pulse-like signal (never written to results/)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from camppg import (PipelineConfig, agreement, aligned_reference_window,  # noqa: E402
                    align_to_reference, analyze_channel, analyze_rgb, bootstrap_ci,
                    clean_rr, dejitter_timestamps, first_seconds, hrv_metrics,
                    matched_hrv, matched_intervals, nominal_reference_window,
                    sanitize_series, timestamp_diagnostics)


def _make_synthetic_ppg(seed=0, duration=60.0, fps=30.0, noise=0.2):
    """Camera-like series: irregular frames, known beat times, inverted pulse."""
    rng = np.random.default_rng(seed)
    # known RR series: 850 ms mean, respiratory modulation plus random variation
    rr, t = [], 0.0
    while t < duration + 2:
        v = 0.85 + 0.04 * np.sin(2 * np.pi * 0.25 * t) + rng.normal(0, 0.015)
        rr.append(v)
        t += v
    beats = 0.5 + np.concatenate([[0.0], np.cumsum(rr)])
    # irregular frame times: jitter, a burst pair and a few dropped frames
    ft = np.arange(0, duration, 1 / fps) + rng.uniform(-0.004, 0.004, int(duration * fps))
    ft = np.sort(np.delete(ft, [300, 301, 900]))
    ft = np.insert(ft, 500, ft[500] - 0.001)
    # blood-volume pulse: a pulse of fixed shape arrives a fixed 0.2 s after
    # each beat (systolic bump plus a smaller diastolic bump); more blood ->
    # less light. The shape is defined in seconds, not as a fraction of the
    # interval that follows the beat: stretching it over the next interval
    # would place each peak at beat + 0.25 * RR_next and turn the true
    # intervals into 0.75 * RR_i + 0.25 * RR_(i+1), a smoothed series with a
    # lower RMSSD than the one the test compares against.
    vol = np.zeros_like(ft)
    for b in beats:
        u = ft - b
        vol += (np.exp(-((u - 0.20) ** 2) / (2 * 0.06 ** 2))
                + 0.35 * np.exp(-((u - 0.50) ** 2) / (2 * 0.08 ** 2)))
    red = 220.0 - 4.0 * vol + 0.5 * np.sin(2 * np.pi * 0.1 * ft) + rng.normal(0, noise, len(ft))
    return ft, red, beats


@pytest.fixture
def synthetic_ppg():
    return _make_synthetic_ppg()


@pytest.fixture
def synthetic_noise():
    rng = np.random.default_rng(1)
    ft = np.sort(np.arange(0, 60, 1 / 30) + rng.uniform(-0.004, 0.004, 1800))
    return ft, 200.0 + rng.normal(0, 2.0, len(ft))


def test_known_intervals_recovered(synthetic_ppg):
    ft, red, beats = synthetic_ppg
    res = analyze_channel(ft, red, name="R")
    assert res.passed, res.fail_reasons
    assert res.rr_valid_frac > 0.95
    true_rr = np.diff(beats) * 1000
    # detected peaks lag the onsets by a nearly constant delay, so match by time
    al = align_to_reference(res.beat_times_s, true_rr)
    assert al.reliable
    both = np.flatnonzero((np.diff(al.cam_idx) == 1) & (np.diff(al.ref_idx) == 1))
    err = res.rr_ms[al.cam_idx[both]] - true_rr[al.ref_idx[both]]
    assert len(err) > 50
    assert np.mean(np.abs(err)) < 10.0          # ms
    truth = hrv_metrics(true_rr[al.ref_idx[both]])
    assert abs(res.hrv["hr"] - truth["hr"]) < 1.0
    assert abs(res.hrv["rmssd"] - truth["rmssd"]) < 5.0


def test_noise_fails_quality_gate(synthetic_noise):
    ft, x = synthetic_noise
    res = analyze_channel(ft, x, name="R")
    assert not res.passed
    assert res.sqi_autocorr < 0.5


def test_channel_selection_prefers_pulsatile_channel(synthetic_ppg, synthetic_noise):
    ft, red, _ = synthetic_ppg
    n = len(ft)
    rng = np.random.default_rng(2)
    saturated = np.full(n, 255.0)
    noisy = 30 + rng.normal(0, 1.0, n)
    res = analyze_rgb(ft, np.column_stack([saturated, red, noisy]))
    assert res.channel == "G"
    assert res.passed


def test_sanitize_merges_bursts_and_sorts():
    t = np.array([0.0, 0.033, 0.034, 0.10, 0.066])
    x = np.array([1.0, 2.0, 4.0, 5.0, 3.5])
    ts, xs = sanitize_series(t, x)
    assert np.all(np.diff(ts) >= 0.005)
    assert len(ts) == 4 and xs[1] == pytest.approx(3.0)


def test_hrv_differences_skip_removed_intervals():
    rr = np.array([800, 810, 1600, 805, 815, 800, 810.0])
    ok = clean_rr(rr)
    assert not ok[2] and ok.sum() == 6
    h = hrv_metrics(rr, ok)
    assert h["n_diff"] == 4            # pairs across the removed interval are not used
    assert h["rmssd"] < 15


def _make_synthetic_delivery_jitter(seed=3, duration=60.0, fps=30.0, max_delay=0.030,
                                    noise=0.05):
    """Regular capture with two dropped frames, stamped at a jittered delivery time.

    Returns capture times, delivery timestamps, values sampled at the capture
    times, and beat times.
    """
    rng = np.random.default_rng(seed)
    rr, t = [], 0.0
    while t < duration + 2:
        v = 0.80 + 0.05 * np.sin(2 * np.pi * 0.2 * t) + rng.normal(0, 0.02)
        rr.append(v)
        t += v
    beats = 0.3 + np.concatenate([[0.0], np.cumsum(rr)])
    cap = np.delete(np.arange(0, duration, 1 / fps), [400, 1200])
    stamp = np.sort(cap + rng.uniform(0, max_delay, len(cap)))
    vol = np.zeros_like(cap)
    for b in beats:
        u = cap - b
        vol += np.exp(-((u - 0.20) ** 2) / (2 * 0.06 ** 2))
    x = 200.0 - 4.0 * vol + rng.normal(0, noise, len(cap))
    return cap, stamp, x, beats


@pytest.fixture
def synthetic_delivery_jitter():
    return _make_synthetic_delivery_jitter()


def test_dejitter_leaves_clean_synthetic_timestamps_unchanged():
    t = np.delete(np.arange(0, 30, 1 / 30), [100, 101, 500, 700])   # dropped frames
    t = t * (1 + 2e-4) + 0.5                                       # small rate offset
    assert np.allclose(dejitter_timestamps(t), t, atol=1e-9)


def test_dejitter_recovers_synthetic_capture_times(synthetic_delivery_jitter):
    cap, stamp, _, _ = synthetic_delivery_jitter
    est = dejitter_timestamps(stamp)
    raw_err = (stamp - cap) - np.mean(stamp - cap)
    est_err = (est - cap) - np.mean(est - cap)
    # a 9-frame running median roughly halves independent delivery delays
    assert np.std(est_err) < 0.6 * np.std(raw_err)


def test_timestamp_diagnostics_detect_synthetic_delivery_jitter(synthetic_delivery_jitter):
    cap, stamp, x, beats = synthetic_delivery_jitter
    jit = timestamp_diagnostics(stamp, x)          # values belong to the capture times
    # same irregular times, but now they are the true sampling times
    vol = np.zeros_like(stamp)
    for b in beats:
        vol += np.exp(-((stamp - b - 0.20) ** 2) / (2 * 0.06 ** 2))
    true_irregular = timestamp_diagnostics(stamp, 200.0 - 4.0 * vol)
    assert jit["short_step_frac"] > 0.05
    assert jit["dx_ratio_short"] > 0.8
    assert true_irregular["dx_ratio_short"] < 0.6


def test_dejitter_variant_on_synthetic_delivery_jitter(synthetic_delivery_jitter):
    cap, stamp, x, beats = synthetic_delivery_jitter
    true_rr = np.diff(beats) * 1000
    mae = {}
    for mode in ("raw", "dejitter"):
        res = analyze_channel(stamp, x, name="R", cfg=PipelineConfig(timestamps=mode))
        al = align_to_reference(res.beat_times_s, true_rr)
        assert al.reliable
        pairs = matched_intervals(al, res.rr_ms, res.rr_valid, true_rr)
        mae[mode] = np.mean(np.abs(pairs["err"][pairs["cam_valid"]]))
    # beat timing integrates many frames, so both time bases recover the
    # intervals; the time-base choice is a second-order effect here
    assert mae["raw"] < 8.0 and mae["dejitter"] < 8.0
    assert abs(mae["dejitter"] - mae["raw"]) < 2.0


def test_matched_hrv_on_synthetic_ppg(synthetic_ppg):
    ft, red, beats = synthetic_ppg
    res = analyze_channel(ft, red, name="R")
    true_rr = np.diff(beats) * 1000
    al = align_to_reference(res.beat_times_s, true_rr)
    pairs = matched_intervals(al, res.rr_ms, res.rr_valid, true_rr)
    cam_m, ref_m = matched_hrv(pairs)
    assert abs(cam_m["hr"] - ref_m["hr"]) < 0.5
    assert abs(cam_m["rmssd"] - ref_m["rmssd"]) < 5.0
    # aligned window selects the reference intervals inside the camera span
    win = aligned_reference_window(true_rr, al.offset_s, res.span_s)
    assert abs(win.sum() - len(res.rr_ms)) <= 2


def test_first_seconds_shortens_synthetic_capture(synthetic_ppg):
    ft, red, _ = synthetic_ppg
    t20, x20 = first_seconds(ft, red, 20.0)
    assert t20[-1] - t20[0] <= 20.0 and t20[-1] - t20[0] > 19.9
    res = analyze_channel(t20, x20[:, 0], name="R")
    assert res.passed and res.span_s[1] - res.span_s[0] < 16.1


def test_reference_windows_and_agreement():
    rr = np.full(10, 1000.0)
    assert nominal_reference_window(rr, 5.0).sum() == 5
    assert nominal_reference_window(rr, None).all()
    assert aligned_reference_window(rr, 0.5, (2.0, 6.0)).sum() == 3
    a = agreement([1.0, 2.0, 3.0], [0.0, 2.0, 2.0])
    assert a["n"] == 3
    assert a["mean_error"] == pytest.approx(2 / 3)
    assert a["mae"] == pytest.approx(2 / 3)
    assert a["sd_diff"] == pytest.approx(np.std([1, 0, 1], ddof=1))
    assert a["loa_high"] == pytest.approx(2 / 3 + 1.96 * a["sd_diff"])
    ci = bootstrap_ci([1.0, 2.0, 3.0, 4.0], [0.0, 2.0, 2.0, 5.0], n_boot=500, seed=1)
    assert ci["bias_ci_low"] <= 0.25 <= ci["bias_ci_high"]


def test_lag2_ratio_separates_synthetic_pulse_from_synthetic_noise():
    rng = np.random.default_rng(5)
    t = np.arange(0, 60, 1 / 30)
    smooth = 200 + np.sin(2 * np.pi * 1.2 * t) + rng.normal(0, 0.01, len(t))
    noise = 200 + rng.normal(0, 1.0, len(t))
    assert timestamp_diagnostics(t, smooth)["dx_ratio_lag2"] > 1.8
    assert timestamp_diagnostics(t, noise)["dx_ratio_lag2"] < 1.2
