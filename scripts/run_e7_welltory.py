#!/usr/bin/env python3
"""E7: camera PPG against a Polar H10 reference on the Welltory dataset.

Usage (from the repository root; -I because the input is downloaded data):

    python3 -I scripts/run_e7_welltory.py \
        --data data/welltory-ppg-dataset/data --out results/e7_welltory

For each of the 21 recordings the script analyses the camera series with
``camppg`` (full length and the first 20, 30, 45 and 60 s), compares mean HR,
RMSSD, SDNN and pNN50 with the same metrics of the reference RR intervals,
aligns camera beats with reference beats to measure beat-to-beat interval
error where the alignment is reliable, and writes CSV files, figures and a
README into ``--out``. The dataset is only read, never modified.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from camppg import (PipelineConfig, agreement, align_to_reference,  # noqa: E402
                    aligned_reference_window, analyze_rgb, bootstrap_ci, clean_rr,
                    dejitter_timestamps, first_seconds, list_welltory_recordings,
                    load_welltory_recording, matched_hrv, matched_intervals,
                    nominal_reference_window, reference_metrics, sort_frames,
                    timestamp_diagnostics)

RUN_DATE = "2026-11-29"
DURATIONS = [20.0, 30.0, 45.0, 60.0, None]          # None = full recording
VARIANTS = ["raw", "dejitter"]                      # raw = primary
PRIMARY = "raw"
METRICS = ["hr", "rmssd", "sdnn", "pnn50"]
UNITS = {"hr": "bpm", "rmssd": "ms", "sdnn": "ms", "pnn50": "%", "rr_interval": "ms"}
BOOT_N, BOOT_SEED = 2000, 20261129
COL_PRIMARY, COL_SECOND = "#257de0", "#f47230"      # validated categorical slots 1-2


def dlabel(d):
    return "full" if d is None else f"{int(d)}"


def max_succ_diff(rr, valid):
    """Largest |successive difference| between valid neighbouring intervals (ms)."""
    rr = np.asarray(rr, float)
    valid = np.asarray(valid, bool)
    if len(rr) < 2:
        return float("nan")
    d = np.abs(np.diff(rr))[valid[1:] & valid[:-1]]
    return float(d.max()) if len(d) else float("nan")


def analyse(data_root):
    """Run every recording, variant and duration. Returns three DataFrames."""
    rows, pairs_rows, ts_rows = [], [], []
    for folder in list_welltory_recordings(data_root):
        rec = os.path.basename(folder)
        t, rgb, rr = load_welltory_recording(folder)
        t, rgb = sort_frames(t, rgb)
        ref_ok_clean = clean_rr(rr)
        for variant in VARIANTS:
            cfg = PipelineConfig(timestamps=variant)
            full = analyze_rgb(t, rgb, cfg=cfg)
            al = align_to_reference(full.beat_times_s, rr)
            if variant == PRIMARY:
                ci = "RGB".index(full.channel) if full.channel else 0
                ts = timestamp_diagnostics(t, rgb[:, ci])
                shift = (t - dejitter_timestamps(t)) * 1000
                ts.update(recording=rec, channel_for_dx=full.channel,
                          dejitter_shift_sd_ms=float(np.std(shift)),
                          dejitter_shift_max_ms=float(np.max(np.abs(shift))))
                ts_rows.append(ts)
            # beat-to-beat errors at full length
            b2b = dict(n_pairs=0, n_pairs_valid=0)
            if al.reliable:
                pr = matched_intervals(al, full.rr_ms, full.rr_valid, rr)
                v = pr["cam_valid"]
                e = pr["err"][v]
                cam_m, ref_m = matched_hrv(pr)
                sd_e = float(np.std(e, ddof=1)) if len(e) > 1 else float("nan")
                b2b = dict(n_pairs=int(len(pr["err"])), n_pairs_valid=int(v.sum()),
                           rr_err_mean_ms=float(np.mean(e)), rr_err_sd_ms=sd_e,
                           rr_mae_ms=float(np.mean(np.abs(e))),
                           rr_err_p95_abs_ms=float(np.percentile(np.abs(e), 95)),
                           rr_corr=float(np.corrcoef(pr["cam_rr"][v], pr["ref_rr"][v])[0, 1]),
                           matched_cam_rmssd=cam_m["rmssd"] if cam_m else np.nan,
                           matched_ref_rmssd=ref_m["rmssd"] if ref_m else np.nan,
                           matched_cam_sdnn=cam_m["sdnn"] if cam_m else np.nan,
                           matched_ref_sdnn=ref_m["sdnn"] if ref_m else np.nan,
                           # RMSSD expected if the reference were observed through
                           # independent beat-time noise with the measured interval
                           # error SD: successive differences gain 3 * var(error)
                           rmssd_white_noise_model=float(np.sqrt(ref_m["rmssd"] ** 2 + 3 * sd_e ** 2))
                           if ref_m else np.nan)
                for k in range(len(pr["err"])):
                    pairs_rows.append(dict(recording=rec, variant=variant,
                                           cam_interval_idx=int(pr["cam_idx"][k]),
                                           ref_interval_idx=int(pr["ref_idx"][k]),
                                           cam_rr_ms=pr["cam_rr"][k], ref_rr_ms=pr["ref_rr"][k],
                                           err_ms=pr["err"][k], cam_valid=bool(pr["cam_valid"][k])))
            for d in DURATIONS:
                if d is None:
                    res = full
                else:
                    tt, cc = first_seconds(t, rgb, d)
                    res = analyze_rgb(tt, cc, cfg=cfg)
                h = res.hrv or {}
                row = dict(recording=rec, variant=variant, duration=dlabel(d),
                           capture_s=res.duration_s, channel=res.channel,
                           sqi_autocorr=res.sqi_autocorr, snr_db=res.snr_db,
                           f0_bpm=res.f0_hz * 60, n_frame_gaps=res.n_gaps,
                           cam_n_beats=int(len(res.beat_times_s)), cam_n_rr=int(len(res.rr_ms)),
                           cam_n_valid=int(res.rr_valid.sum()), cam_valid_frac=res.rr_valid_frac,
                           gate_pass=bool(res.passed), gate_fail_reasons="; ".join(res.fail_reasons))
                for m in METRICS:
                    row[f"cam_{m}"] = h.get(m, np.nan)
                row["cam_max_abs_succ_diff_ms"] = max_succ_diff(res.rr_ms, res.rr_valid)
                # nominal window: first d seconds of the reference (all for full)
                nm = nominal_reference_window(rr, d)
                rn = reference_metrics(rr, nm) or {}
                row["ref_nominal_n_rr"] = int(nm.sum())
                row["ref_nominal_max_abs_succ_diff_ms"] = max_succ_diff(rr, nm)
                for m in METRICS:
                    row[f"ref_nominal_{m}"] = rn.get(m, np.nan)
                    row[f"err_nominal_{m}"] = row[f"cam_{m}"] - row[f"ref_nominal_{m}"]
                if d is None:
                    rc = reference_metrics(rr, ref_ok_clean) or {}
                    row["ref_n_flagged_by_cleaning"] = int((~ref_ok_clean).sum())
                    row["ref_cleaned_rmssd"] = rc.get("rmssd", np.nan)
                    row["ref_cleaned_sdnn"] = rc.get("sdnn", np.nan)
                # aligned window: same heartbeats as the camera span
                row.update(align_reliable=bool(al.reliable), align_offset_s=al.offset_s,
                           align_matched_frac=al.matched_frac, align_resid_mad_ms=al.resid_mad_ms,
                           align_contrast=al.contrast)
                if al.reliable and np.isfinite(res.span_s[0]):
                    am = aligned_reference_window(rr, al.offset_s, res.span_s)
                    ra = reference_metrics(rr, am) or {}
                    row["ref_aligned_n_rr"] = int(am.sum())
                else:
                    ra = {}
                    row["ref_aligned_n_rr"] = 0
                for m in METRICS:
                    row[f"ref_aligned_{m}"] = ra.get(m, np.nan)
                    row[f"err_aligned_{m}"] = row[f"cam_{m}"] - row[f"ref_aligned_{m}"]
                if d is None:
                    row.update(b2b)
                rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(pairs_rows), pd.DataFrame(ts_rows)


def pass_all_durations(per, variant):
    """Recordings that pass the quality gate at every capture duration."""
    s = per[per.variant == variant]
    ok = s.groupby("recording").gate_pass.all()
    return set(ok.index[ok])


SUBSETS = ("all", "gate_pass", "gate_pass_all_durations")


def subset_rows(s, subset, per, variant):
    if subset == "gate_pass":
        return s[s.gate_pass]
    if subset == "gate_pass_all_durations":
        return s[s.recording.isin(pass_all_durations(per, variant))]
    return s


def summarise(per):
    """Agreement statistics by variant, window, duration, subset and metric."""
    out = []
    for variant in VARIANTS:
        for window in ("nominal", "aligned"):
            for d in DURATIONS:
                sub = per[(per.variant == variant) & (per.duration == dlabel(d))]
                if window == "aligned":
                    sub = sub[sub.align_reliable]
                for subset in SUBSETS:
                    s = subset_rows(sub, subset, per, variant)
                    for m in METRICS:
                        cam, ref = s[f"cam_{m}"].to_numpy(), s[f"ref_{window}_{m}"].to_numpy()
                        a = agreement(cam, ref)
                        ci = bootstrap_ci(cam, ref, n_boot=BOOT_N, seed=BOOT_SEED)
                        out.append(dict(variant=variant, window=window, duration=dlabel(d),
                                        subset=subset, metric=m, unit=UNITS[m],
                                        n_recordings=a["n"], **{k: v for k, v in a.items() if k != "n"},
                                        **ci))
    return pd.DataFrame(out)


def summarise_pairs(pairs, per):
    """Pooled beat-to-beat interval error over reliably aligned recordings."""
    out = []
    full = per[per.duration == "full"]
    for variant in VARIANTS:
        for subset in ("all", "gate_pass"):
            recs = full[(full.variant == variant) & full.align_reliable]
            if subset == "gate_pass":
                recs = recs[recs.gate_pass]
            p = pairs[(pairs.variant == variant) & pairs.recording.isin(recs.recording) & pairs.cam_valid]
            a = agreement(p.cam_rr_ms.to_numpy(), p.ref_rr_ms.to_numpy())
            # cluster bootstrap over recordings for bias and MAE
            rng = np.random.default_rng(BOOT_SEED)
            groups = [g.err_ms.to_numpy() for _, g in p.groupby("recording")]
            bias_b, mae_b = [], []
            for _ in range(BOOT_N):
                pick = rng.integers(0, len(groups), len(groups))
                e = np.concatenate([groups[i] for i in pick])
                bias_b.append(e.mean())
                mae_b.append(np.abs(e).mean())
            out.append(dict(variant=variant, window="aligned", duration="full", subset=subset,
                            metric="rr_interval", unit="ms", n_recordings=int(len(groups)),
                            n_pairs=a["n"], **{k: v for k, v in a.items() if k != "n"},
                            bias_ci_low=float(np.percentile(bias_b, 2.5)),
                            bias_ci_high=float(np.percentile(bias_b, 97.5)),
                            mae_ci_low=float(np.percentile(mae_b, 2.5)),
                            mae_ci_high=float(np.percentile(mae_b, 97.5))))
    return pd.DataFrame(out)


def gate_table(per):
    out = []
    for variant in VARIANTS:
        for d in DURATIONS:
            s = per[(per.variant == variant) & (per.duration == dlabel(d))]
            out.append(dict(variant=variant, duration=dlabel(d), n_recordings=len(s),
                            n_pass=int(s.gate_pass.sum()), pass_fraction=float(s.gate_pass.mean()),
                            failed=";".join(s.recording[~s.gate_pass])))
    return pd.DataFrame(out)


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)


def fig_bland_altman(per, path):
    s = per[(per.variant == PRIMARY) & (per.duration == "full")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, m, lab in zip(axes, ["hr", "rmssd"], ["Mean HR (bpm)", "RMSSD (ms)"]):
        cam, ref = s[f"cam_{m}"].to_numpy(), s[f"ref_nominal_{m}"].to_numpy()
        mean, diff = (cam + ref) / 2, cam - ref
        a = agreement(cam, ref)
        ok = s.gate_pass.to_numpy()
        ax.scatter(mean[ok], diff[ok], s=40, color=COL_PRIMARY, edgecolor="white",
                   linewidth=1.0, label="Passed quality gate", zorder=3)
        ax.scatter(mean[~ok], diff[~ok], s=40, facecolor="white", edgecolor=COL_PRIMARY,
                   linewidth=1.5, label="Failed quality gate", zorder=3)
        ax.axhline(a["mean_error"], color="#333333", linewidth=1.2)
        ax.axhline(a["loa_low"], color="#333333", linewidth=1.0, linestyle="--")
        ax.axhline(a["loa_high"], color="#333333", linewidth=1.0, linestyle="--")
        ax.axhline(0, color="#999999", linewidth=0.8, linestyle=":")
        x1 = ax.get_xlim()[1]
        for yv, txt in [(a["mean_error"], f"bias {fmt(a['mean_error'])}"),
                        (a["loa_low"], f"-1.96 SD {fmt(a['loa_low'])}"),
                        (a["loa_high"], f"+1.96 SD {fmt(a['loa_high'])}")]:
            ax.text(x1, yv, " " + txt, va="center", ha="left", fontsize=8, color="#333333")
        ax.set_xlabel(f"Mean of camera and chest strap, {lab}")
        ax.set_ylabel(f"Camera minus chest strap, {lab}")
        ax.set_title(f"{'HR' if m == 'hr' else 'RMSSD'} (n = {a['n']} recordings)", fontsize=10)
        style_axes(ax)
    h, lab_ = axes[0].get_legend_handles_labels()
    fig.legend(h, lab_, frameon=False, fontsize=9, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_rmssd_by_duration(per, path):
    s = per[per.variant == PRIMARY]
    labels = [dlabel(d) for d in DURATIONS]
    keep = pass_all_durations(per, PRIMARY)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    rng = np.random.default_rng(0)  # horizontal jitter of the dots only
    handles = []
    groups = [(s, COL_PRIMARY, f"All recordings (n = {s.recording.nunique()})"),
              (s[s.recording.isin(keep)], COL_SECOND,
               f"Passed the quality gate at every duration (n = {len(keep)})")]
    for j, (sub0, col, name) in enumerate(groups):
        data, pos = [], []
        for i, lab in enumerate(labels):
            v = np.abs(sub0[sub0.duration == lab]["err_nominal_rmssd"].to_numpy())
            data.append(v[np.isfinite(v)])
            pos.append(i + (j - 0.5) * 0.36)
        bp = ax.boxplot(data, positions=pos, widths=0.3, patch_artist=True, showfliers=False,
                        medianprops=dict(color="#191919", linewidth=1.5),
                        whiskerprops=dict(color=col), capprops=dict(color=col),
                        boxprops=dict(edgecolor=col, linewidth=1.2))
        for b in bp["boxes"]:
            b.set_facecolor(matplotlib.colors.to_rgba(col, 0.25))
        for p_, v in zip(pos, data):
            ax.scatter(p_ + rng.uniform(-0.07, 0.07, len(v)), v, s=12, color=col, zorder=3,
                       edgecolor="white", linewidth=0.5)
        handles.append(matplotlib.patches.Patch(facecolor=matplotlib.colors.to_rgba(col, 0.25),
                                                edgecolor=col, label=name))
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([f"{lab} s" if lab != "full" else "Full\n(68-112 s)" for lab in labels])
    ax.set_xlabel("Capture duration (first N s of the recording)")
    ax.set_ylabel("|Camera minus chest strap RMSSD| (ms)")
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper right")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_rr_error(pairs, per, path):
    full = per[(per.variant == PRIMARY) & (per.duration == "full") & per.align_reliable]
    recs = list(full.recording)
    p = pairs[(pairs.variant == PRIMARY) & pairs.cam_valid]
    data = [p[p.recording == r].err_ms.to_numpy() for r in recs]
    fig, ax = plt.subplots(figsize=(10, 4))
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, flierprops=dict(marker="o", markersize=3,
                    markerfacecolor=COL_PRIMARY, markeredgecolor="none"),
                    medianprops=dict(color="#191919", linewidth=1.5),
                    whiskerprops=dict(color=COL_PRIMARY), capprops=dict(color=COL_PRIMARY),
                    boxprops=dict(edgecolor=COL_PRIMARY))
    for b, ok in zip(bp["boxes"], full.gate_pass):
        b.set_facecolor(matplotlib.colors.to_rgba(COL_PRIMARY, 0.25 if ok else 0.0))
    ax.axhline(0, color="#999999", linewidth=0.8, linestyle=":")
    ax.set_xticks(range(1, len(recs) + 1))
    ax.set_xticklabels([r.replace("subject_", "") for r in recs])
    ax.set_xlabel("Recording (unfilled box: failed quality gate)")
    ax.set_ylabel("Interval error, camera minus strap (ms)")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fmt(x, nd=1):
    """Fixed-point text without a negative zero."""
    if x is None or not np.isfinite(x):
        return "NaN"
    out = f"{x:.{nd}f}"
    return out[1:] if out.startswith("-") and float(out) == 0 else out


def write_readme(out, cmd, data_root, per, summ, pairs_summ, gate, ts):
    full = per[(per.variant == PRIMARY) & (per.duration == "full")]
    unrel = list(full.recording[~full.align_reliable])
    no_hrv = list(full.recording[full.cam_hr.isna()])

    def srow(variant, window, duration, subset, metric):
        r = summ[(summ.variant == variant) & (summ.window == window) & (summ.duration == duration)
                 & (summ.subset == subset) & (summ.metric == metric)]
        return r.iloc[0]

    lines = []
    lines.append("# E7: camera PPG against a chest-strap reference (Welltory PPG dataset)\n")
    lines.append(f"Date of run: {RUN_DATE}\n")
    lines.append("Command (run from the repository root):\n")
    lines.append(f"```\n{cmd}\n```\n")
    lines.append(f"Input: `{data_root}` (Welltory PPG dataset, 21 recordings `subject_01` to "
                 "`subject_21`, `PPG.csv` with frame time in ms and per-frame R, G, B means, "
                 "`RR.txt` with RR intervals in ms from a Polar H10 strap; CC0). The dataset README "
                 "states 13 healthy volunteers aged 25 to 35, one or two recordings each, on their own "
                 "Android phones. The mapping of recordings to volunteers is not provided. The data "
                 "were only read (Python started with `-I`), never modified.\n")
    lines.append("Code: `src/camppg/` (pipeline, alignment, comparison) and this script "
                 "`scripts/run_e7_welltory.py`. Tests: `PYTHONPATH=src python3 -m pytest -q tests/test_camppg.py` "
                 "(synthetic fixtures only).\n")

    lines.append("## Files\n")
    lines.append("- `per_recording.csv`: one row per recording, time-base variant (`raw`, `dejitter`) and "
                 "capture duration (`20`, `30`, `45`, `60`, `full`). Camera metrics (`cam_*`), quality "
                 "indices and gate verdict, reference metrics and errors for the nominal window "
                 "(`ref_nominal_*`, `err_nominal_*`) and for the aligned window (`ref_aligned_*`, "
                 "`err_aligned_*`, empty when alignment is not reliable), alignment diagnostics, and for "
                 "`full` rows the beat-to-beat statistics (`rr_*`, `matched_*`, `rmssd_white_noise_model`) "
                 "and the reference sensitivity columns (`ref_n_flagged_by_cleaning`, `ref_cleaned_*`). "
                 "Errors are camera minus reference.\n")
    lines.append("- `summary.csv`: agreement by variant, window (`nominal`, `aligned`), duration, subset "
                 "(`all`, `gate_pass` for captures that pass the gate at that duration, "
                 "`gate_pass_all_durations` for recordings that pass at all five durations) and metric (`hr`, `rmssd`, `sdnn`, `pnn50`): number of recordings, "
                 "mean error (equal to the Bland-Altman bias), SD of the differences, 95 % limits of "
                 "agreement (bias +/- 1.96 SD), MAE, median absolute error, mean reference value and "
                 f"percentile bootstrap 95 % CI of bias and MAE ({BOOT_N} resamples of recordings, seed "
                 f"{BOOT_SEED}). Rows with `metric = rr_interval` pool the beat-to-beat interval errors of "
                 "the reliably aligned recordings (CI from a bootstrap over recordings).\n")
    lines.append("- `quality_gate.csv`: number and fraction of captures that pass the gate, by variant and "
                 "duration, with the failing recordings.\n")
    lines.append("- `beat_to_beat_pairs.csv`: every matched pair of camera and reference intervals "
                 "(reliably aligned recordings, full length, both variants).\n")
    lines.append("- `timestamp_diagnostics.csv`: reference-free description of each recording's frame "
                 "time base (see the decision on timestamps below).\n")
    lines.append("- `bland_altman_hr_rmssd_full.png`: Bland-Altman plots of mean HR and RMSSD, full "
                 "recording, primary variant, nominal (recording-level) comparison. Filled dots passed "
                 "the quality gate, open dots failed it. Lines show the bias and the 95 % limits of "
                 "agreement over all recordings.\n")
    lines.append("- `rmssd_abs_error_by_duration.png`: boxplots (dots are recordings, whiskers 1.5 IQR) "
                 "of the absolute RMSSD error by capture duration, nominal window, primary variant, for all "
                 "recordings and for the recordings that pass the gate at every duration (same recordings "
                 "in every box).\n")
    lines.append("- `rr_error_by_recording.png`: boxplots of beat-to-beat interval error per reliably "
                 "aligned recording, primary variant.\n")

    lines.append("## Analysis decisions\n")
    lines.append("1. Pipeline. The fingertip-video pipeline of `src/camppg/`: cubic-spline resampling of each channel to 200 Hz "
                 "on the frame timestamps, linear detrend, zero-phase Butterworth band-pass of order 3 "
                 "(0.7 to 3.5 Hz), beats as peaks of the inverted signal (minimum distance 60 / "
                 "min(1.6 x dominant rate, 200 bpm) s, prominence 0.3 SD, parabolic refinement), beats "
                 "within 2 s of either end dropped, RR intervals kept when inside 300 to 1500 ms and within "
                 "20 % of the running median of 5 intervals, and intervals that overlap a frame gap "
                 "longer than 150 ms marked invalid. Frames less than 5 ms apart are merged. HRV uses "
                 "valid intervals and successive differences only between valid neighbours. These "
                 "parameters are the defaults of `src/camppg/` and none was tuned against the reference.\n")
    lines.append("2. Channel choice. Each of R, G and B is a candidate unless it is flat or has more than "
                 "50 % of frames within 1 unit of 0 or 255 (clipped). The candidate with the highest "
                 "autocorrelation SQI (median over 10 s windows, 5 s step, of the highest "
                 "autocorrelation peak at lags of 0.3 to 1.5 s) is analysed. The chosen channel is in "
                 "the `channel` column. In `subject_20` and `subject_21` the red channel is saturated "
                 "(mean 255.0 and 254.9) and green is used. In many recordings green and blue are close "
                 "to 0 and are excluded as clipped.\n")
    lines.append("3. Quality gate. Pass when SQI >= 0.5, valid-RR fraction >= 0.85 and at least 10 valid "
                 "intervals. These thresholds are the pipeline defaults "
                 "and were not tuned against the reference. The gate is evaluated separately for each capture "
                 "duration.\n")
    flagged = full[full.ref_n_flagged_by_cleaning > 0]
    lines.append("4. Reference. `RR.txt` is used as recorded, without cleaning, because the Polar H10 is "
                 "the reference. Applying the camera's cleaning rule to the reference would flag "
                 f"{int(full.ref_n_flagged_by_cleaning.sum())} interval(s) in total ("
                 + ("; ".join(f"{r.recording}, RMSSD {fmt(r.ref_nominal_rmssd)} ms as recorded and "
                              f"{fmt(r.ref_cleaned_rmssd)} ms cleaned" for r in flagged.itertuples())
                    or "none")
                 + "). The cleaned reference RMSSD and SDNN are kept in `ref_cleaned_*` as a sensitivity "
                 "check.\n")
    lines.append("5. Recording-level comparison (`window = nominal`, `duration = full`). `RR.txt` has no "
                 "timestamps, so the camera metrics of the whole recording are compared with the metrics "
                 "of the whole `RR.txt`. The two series do not cover exactly the same heartbeats (camera "
                 "beats within 2 s of the ends are dropped and the first strap beat lies "
                 f"{fmt(-full.align_offset_s.max())} to {fmt(-full.align_offset_s.min())} s before the start "
                 "of the camera series according to the alignment offsets `align_offset_s`, which also "
                 "contain the pulse arrival delay).\n")
    lines.append("6. Capture duration. A capture of N s (N = 20, 30, 45, 60) is simulated by keeping the "
                 "frames of the first N s and running the whole pipeline on them, edges included, so a "
                 "20 s capture yields beats from about 2 to 18 s. Nominal window: compared with the "
                 "reference intervals that end within the first N s of the cumulative reference time, "
                 "assuming both series start together. Aligned window: compared with the reference "
                 "intervals whose two beats fall inside the camera's beat-search span after alignment "
                 "(same heartbeats).\n")
    lines.append("7. Alignment. Camera beat times are matched to reference beat times (cumulative RR) by a "
                 "grid search of the offset between -15 and +15 s in 10 ms steps, minimising the mean "
                 "capped (150 ms) distance from each camera beat to the nearest shifted reference beat, "
                 "followed by one refinement with the median residual. The offset absorbs the pulse "
                 "arrival delay from the R peak to the fingertip. An alignment is reliable when at least "
                 "80 % of the camera beats inside the reference span have a partner within 150 ms, the "
                 "median absolute residual is at most 40 ms and the best cost is at least 1.5 times lower "
                 "than the best cost of any offset more than 0.3 s away. These criteria were in the code "
                 "before the comparison was run and were not changed. The full-length alignment of each recording is reused for its shorter "
                 "captures. Beat-to-beat interval error uses pairs of consecutive camera beats matched to "
                 "consecutive reference beats, and only camera intervals marked valid.\n")
    txt = (f"   Excluded from beat-to-beat and aligned-window analyses because the alignment is not "
           f"reliable (primary variant): {', '.join(unrel) if unrel else 'none'}.")
    for r in unrel:
        rr_ = full[full.recording == r].iloc[0]
        txt += (f" `{r}` has matched fraction {fmt(rr_.align_matched_frac, 2)}, residual MAD "
                f"{fmt(rr_.align_resid_mad_ms)} ms and contrast {fmt(rr_.align_contrast, 2)}, and its "
                f"camera capture "
                f"{'passed the gate' if rr_.gate_pass else 'failed the gate (' + rr_.gate_fail_reasons + ')'}.")
    txt += (" It stays in the recording-level (nominal) comparison. Recordings without camera HRV at "
            f"full length: {', '.join(no_hrv) if no_hrv else 'none'}.\n")
    lines.append(txt)
    ts_j = ts[ts.short_step_frac > 0.01]
    lines.append("8. Timestamps. The primary variant (`raw`) uses the recorded frame times, as the pipeline "
                 "was specified. Recordings with very "
                 "irregular frame times were examined without using the reference "
                 "(`timestamp_diagnostics.csv`). In "
                 f"{len(ts_j)} of {len(ts)} recordings ({', '.join(ts_j.recording)}) more than 1 % of frame steps are "
                 "shorter than 20 ms (local jitter SD "
                 f"{fmt(ts_j.local_jitter_sd_ms.min())} to {fmt(ts_j.local_jitter_sd_ms.max())} ms), and "
                 "the median frame-to-frame change after a short step is about as large as after a "
                 f"nominal step (`dx_ratio_short` {fmt(ts_j.dx_ratio_short.min(), 2)} to "
                 f"{fmt(ts_j.dx_ratio_short.max(), 2)}). At the same time the change over two frames is about "
                 f"twice the change over one frame (`dx_ratio_lag2` {fmt(ts_j.dx_ratio_lag2.min(), 2)} to "
                 f"{fmt(ts_j.dx_ratio_lag2.max(), 2)}), so the change is dominated by the pulse and not by "
                 "noise. The change therefore grows with the number of frames elapsed but not with the "
                 "recorded time step, which indicates that these timestamps mark frame delivery rather than "
                 "exposure. In the recordings with regular timestamps and dropped frames, a recorded "
                 "double step does carry about twice the change (`dx_ratio_double` "
                 f"{fmt(ts[ts.short_step_frac <= 0.01].dx_ratio_double.min(), 2)} to "
                 f"{fmt(ts[ts.short_step_frac <= 0.01].dx_ratio_double.max(), 2)}). A second variant "
                 "(`dejitter`) therefore replaces the timestamps by a running median (9 frames) of their "
                 "residual from a regular grid. On the recordings with regular timestamps it moves no frame by more "
                 f"than {fmt(ts[ts.short_step_frac <= 0.01].dejitter_shift_max_ms.max(), 0)} ms (integer-ms "
                 "rounding of the recorded times), and on the jittery ones it moves frames by up to "
                 f"{fmt(ts_j.dejitter_shift_max_ms.max(), 0)} ms. This variant "
                 "is a post hoc sensitivity analysis, "
                 "not the primary result. Its window was not varied against the reference.\n")
    lines.append("9. Statistics. Bias and limits of agreement follow Bland and Altman (mean difference "
                 "+/- 1.96 SD of the differences). Bootstrap intervals resample recordings and treat them "
                 "as independent, which is optimistic because 8 of the 13 volunteers contributed two "
                 "recordings and the mapping is unknown.\n")

    lines.append("## Key numbers (primary variant `raw`)\n")
    g = gate[gate.variant == PRIMARY]
    lines.append("Quality gate pass fraction by capture duration: " + ", ".join(
        (f"{r.duration} s" if r.duration != "full" else "full") +
        f" {r.n_pass}/{r.n_recordings} ({100 * r.pass_fraction:.0f} %)" for r in g.itertuples()) + ".\n")
    lines.append("Full recording, recording-level comparison (nominal window), all 21 recordings unless "
                 "stated:\n")
    lines.append("| Metric | Subset | n | Bias | 95 % LoA | MAE (95 % CI) | Mean reference |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for m in METRICS:
        for subset in ("all", "gate_pass"):
            r = srow(PRIMARY, "nominal", "full", subset, m)
            lines.append(f"| {m} ({UNITS[m]}) | {subset} | {r.n_recordings} | {fmt(r.mean_error)} | "
                         f"{fmt(r.loa_low)} to {fmt(r.loa_high)} | {fmt(r.mae)} ({fmt(r.mae_ci_low)} to "
                         f"{fmt(r.mae_ci_high)}) | {fmt(r.mean_ref)} |")
    lines.append("")
    lines.append("MAE of RMSSD (ms) by capture duration:\n")
    lines.append("| Window | Subset | " + " | ".join(f"{dlabel(d)} s" if d else "full" for d in DURATIONS) + " |")
    lines.append("| --- | --- | " + " | ".join("---" for _ in DURATIONS) + " |")
    for window in ("nominal", "aligned"):
        for subset in SUBSETS:
            cells = []
            for d in DURATIONS:
                r = srow(PRIMARY, window, dlabel(d), subset, "rmssd")
                cells.append(f"{fmt(r.mae)} (n={r.n_recordings})")
            lines.append(f"| {window} | {subset} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Bias [95 % limits of agreement] of RMSSD (ms) by capture duration:\n")
    lines.append("| Window | Subset | " + " | ".join(f"{dlabel(d)} s" if d else "full" for d in DURATIONS) + " |")
    lines.append("| --- | --- | " + " | ".join("---" for _ in DURATIONS) + " |")
    for window in ("nominal", "aligned"):
        for subset in SUBSETS:
            cells = []
            for d in DURATIONS:
                r = srow(PRIMARY, window, dlabel(d), subset, "rmssd")
                cells.append(f"{fmt(r.mean_error)} [{fmt(r.loa_low)}, {fmt(r.loa_high)}]")
            lines.append(f"| {window} | {subset} | " + " | ".join(cells) + " |")
    lines.append("")
    pr = pairs_summ[(pairs_summ.variant == PRIMARY) & (pairs_summ.subset == "all")].iloc[0]
    lines.append(f"Beat-to-beat interval error, full length, {pr.n_recordings} reliably aligned recordings, "
                 f"{pr.n_pairs} valid matched intervals: bias {fmt(pr.mean_error)} ms, 95 % LoA "
                 f"{fmt(pr.loa_low)} to {fmt(pr.loa_high)} ms, MAE {fmt(pr.mae)} ms "
                 f"(95 % CI {fmt(pr.mae_ci_low)} to {fmt(pr.mae_ci_high)}).\n")
    fr = full[full.align_reliable]
    ra = srow(PRIMARY, "aligned", "full", "all", "rmssd")
    lines.append("Where the RMSSD error comes from (full length, reliably aligned recordings, primary "
                 f"variant). Aligned-window bias of RMSSD: {fmt(ra.mean_error)} ms. On the same matched "
                 "heartbeats only (`matched_cam_rmssd` against `matched_ref_rmssd`) the camera RMSSD "
                 f"exceeds the reference by {fmt((fr.matched_cam_rmssd - fr.matched_ref_rmssd).mean())} ms "
                 "on average. If the reference were observed through independent beat-time noise with the "
                 "interval-error SD measured in each recording, RMSSD would rise to "
                 "sqrt(RMSSD_ref^2 + 3 SD_err^2) (`rmssd_white_noise_model`), an average excess of "
                 f"{fmt((fr.rmssd_white_noise_model - fr.matched_ref_rmssd).mean())} ms. Random beat-timing "
                 "error of the measured size is therefore enough to explain the overestimation on matched "
                 "beats. The rest of the recording-level error comes mainly from a few camera intervals "
                 "outside the matched set that pass the 20 % cleaning rule. Example: in `subject_02` the "
                 "largest successive difference between valid camera intervals is "
                 f"{fmt(full[full.recording == 'subject_02'].cam_max_abs_succ_diff_ms.iloc[0], 0)} ms against "
                 f"{fmt(full[full.recording == 'subject_02'].ref_nominal_max_abs_succ_diff_ms.iloc[0], 0)} ms "
                 "in the reference, and the camera RMSSD is "
                 f"{fmt(full[full.recording == 'subject_02'].cam_rmssd.iloc[0])} ms over the recording "
                 f"against {fmt(full[full.recording == 'subject_02'].matched_cam_rmssd.iloc[0])} ms on matched "
                 "beats (reference "
                 f"{fmt(full[full.recording == 'subject_02'].ref_nominal_rmssd.iloc[0])} ms). The quality "
                 "gate does not catch such isolated beats. The cleaning rule was not changed after this "
                 "was seen.\n")
    dj = summ[(summ.variant == "dejitter") & (summ.window == "nominal") & (summ.duration == "full")
              & (summ.subset == "all")]
    lines.append("Sensitivity, `dejitter` variant, full length, nominal window, all recordings: "
                 + ", ".join(f"{r.metric} bias {fmt(r.mean_error)}, MAE {fmt(r.mae)}" for r in dj.itertuples())
                 + ". Gate pass at full length: "
                 + f"{gate[(gate.variant == 'dejitter') & (gate.duration == 'full')].iloc[0].n_pass}/21.\n")

    lines.append("## Limitations\n")
    lines.append("- 21 recordings from 13 volunteers aged 25 to 35 at rest, own Android phones. No "
                 "information on phone model, lighting or posture, and no mapping of recordings to "
                 "volunteers, so recordings are treated as independent.\n")
    lines.append("- The camera gives pulse-to-pulse intervals at the fingertip and the strap gives "
                 "R-to-R intervals. Part of the interval disagreement is physiological (beat-to-beat "
                 "variation of the pulse arrival time) and cannot be separated from measurement error "
                 "with this data.\n")
    lines.append("- Frame rate is about 30 fps, and in "
                 f"{len(ts_j)} of {len(ts)} recordings the recorded frame "
                 "times appear to be delivery times. Only one fiducial point (systolic peak of the "
                 "inverted signal) was evaluated. Other fiducials (pulse foot, maximum slope) were not "
                 "tried, to avoid choosing a method on the same 21 recordings used to report the error.\n")
    lines.append("- Shorter captures are the first N s of longer recordings, not independent captures.\n")
    lines.append("- The comparison with the smallest detectable deviation from E2 is not done here, since E2 "
                 "has no real-data results yet.\n")
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="dataset 'data' folder with subject_XX folders")
    ap.add_argument("--out", required=True, help="output folder")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    per, pairs, ts = analyse(args.data)
    if len(per) == 0:
        raise SystemExit("no recordings found")
    summ = summarise(per)
    pairs_summ = summarise_pairs(pairs, per)
    gate = gate_table(per)
    summ_all = pd.concat([summ, pairs_summ], ignore_index=True)
    per.to_csv(os.path.join(args.out, "per_recording.csv"), index=False, float_format="%.4f")
    summ_all.to_csv(os.path.join(args.out, "summary.csv"), index=False, float_format="%.4f")
    gate.to_csv(os.path.join(args.out, "quality_gate.csv"), index=False, float_format="%.4f")
    pairs.to_csv(os.path.join(args.out, "beat_to_beat_pairs.csv"), index=False, float_format="%.2f")
    cols = ["recording", "channel_for_dx", "n_frames", "duration_s", "fps_mean", "dt_median_ms",
            "dt_sd_ms", "local_jitter_sd_ms", "short_step_frac", "dx_ratio_short", "dx_ratio_double",
            "dejitter_shift_sd_ms"]
    ts[cols].to_csv(os.path.join(args.out, "timestamp_diagnostics.csv"), index=False, float_format="%.4f")
    fig_bland_altman(per, os.path.join(args.out, "bland_altman_hr_rmssd_full.png"))
    fig_rmssd_by_duration(per, os.path.join(args.out, "rmssd_abs_error_by_duration.png"))
    fig_rr_error(pairs, per, os.path.join(args.out, "rr_error_by_recording.png"))
    rel = os.path.relpath(os.path.abspath(args.data), os.path.dirname(HERE))
    cmd = "python3 -I " + " ".join([os.path.relpath(os.path.abspath(sys.argv[0]), os.path.dirname(HERE))]
                                   + sys.argv[1:])
    write_readme(args.out, cmd, rel, per, summ, pairs_summ, gate, ts)
    print(f"wrote {args.out}: {per.recording.nunique()} recordings, {len(per)} rows")


if __name__ == "__main__":
    main()
