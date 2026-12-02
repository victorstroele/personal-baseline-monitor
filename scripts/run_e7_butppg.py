#!/usr/bin/env python3
"""E7: smartphone PPG heart rate against the ECG on the BUT PPG database v2.0.0.

Usage (from the repository root; -I because the input is downloaded data):

    python3 -I scripts/run_e7_butppg.py \
        --data-dir <DATA_DIR>/but_ppg/brno-university-of-technology-smartphone-ppg-database-but-ppg-2.0.0 \
        --out-dir results/e7_butppg

For every 10 s record the script runs the camera pipeline of ``camppg`` on
the PPG signal that the dataset already provides (no video), estimates the
heart rate (HR), the autocorrelation signal-quality index (SQI) and the
quality-gate verdict, and compares the HR with the HR from the ECG QRS
annotations of the same record. It writes CSV files, two figures and a
README into ``--out-dir``. The dataset is only read, never modified.
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    import wfdb  # noqa: E402
except ImportError as exc:  # pragma: no cover
    raise SystemExit("this script needs the wfdb package (pip install wfdb)") from exc

from camppg import PipelineConfig, agreement, analyze_rgb  # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)

RUN_DATE = "2026-12-02"
PPG_FS, PPG_N = 30.0, 300          # documented: 30 Hz, 10 s
ECG_FS = 1000.0                    # documented ECG rate, also the QRS annotation time base
SHIFT_GROUP = (142, 149)           # participants whose CSV HR column disagrees with the ECG
CSV_ROW_SHIFT = 54                 # row offset found for that column (see csv_hr_vs_qrs)
BOOT_N, BOOT_SEED = 2000, 20261202
WITHIN_BPM = 5.0                   # tolerance used by the dataset's own quality definition

# Primary configuration: the camppg pipeline and quality gate, with its 2 s edge.
#  - beats within 2 s of the ends are dropped (as in the camppg pipeline), leaving 6 s of beats;
#  - at least 5 valid RR intervals (instead of 10). The shortest Welltory capture
#    (20 s) had 16 s of beat search span and needed 10 intervals, i.e. 0.63 per s;
#    6 s x 0.63 = 3.8, but hrv_metrics returns an HR only with at least 5 valid
#    intervals, so 5 is the lowest minimum that the 2 s edge allows in 10 s
#    (about 6 beats in 6 s, i.e. HR of about 60 bpm or more).
#  - SQI >= 0.5 and valid-RR fraction >= 0.85 are unchanged.
CFG_PRIMARY = PipelineConfig(edge_s=2.0, gate_min_valid_rr=5)
# Sensitivity: 1 s edge (8 s of beats) with the same 5-interval minimum.
CFG_EDGE1 = PipelineConfig(edge_s=1.0, gate_min_valid_rr=5)
# Decoding check for the 48 version-1.0.0 records only (see README): no channel
# exclusion by clipping, so that the HR of these records can be inspected.
CFG_NOCLIP = PipelineConfig(edge_s=2.0, gate_min_valid_rr=5, max_clip_frac=1.0)

MOTION = {0: "rest", 1: "higher pressure", 2: "moving on lens", 3: "walking", 4: "coughing",
          5: "laughing", 6: "changing light", 7: "talking"}
COL_PASS, COL_FAIL, COL_GREY = "#257de0", "#f47230", "#555555"


# --------------------------------------------------------------------------- loading
def load_tables(root):
    q = pd.read_csv(os.path.join(root, "quality-hr-ann.csv"), encoding="utf-8-sig")
    si = pd.read_csv(os.path.join(root, "subject-info.csv"), encoding="utf-8-sig")
    if list(q.columns) != ["ID", "Quality", "HR"]:
        raise ValueError(f"unexpected columns in quality-hr-ann.csv: {list(q.columns)}")
    si = si.rename(columns={"Ear/finger": "site_code", "Motion": "motion_code"})
    return q, si[["ID", "Gender", "Age [years]", "site_code", "motion_code"]]


def load_ppg(root, rid):
    """Return (t_s, channels, names, layout) for one record.

    Two header layouts exist. Records from 112001 on have a normal header with
    3 signals (PPG_R, PPG_G, PPG_B) and 300 samples, values in intensity units
    (higher = more light). The 48 records of version 1.0.0 (100001 to 111004)
    have a header that declares 300 signals of 1 sample each, so wfdb returns
    an array of shape (1, 300). Read in sample order this is the single PPG
    signal at 30 Hz. The dataset description says that this signal is the red
    channel and was inverted, and its values are negative (about -255 to -130),
    so it is negated here to recover intensity, the polarity the pipeline
    expects for every record.
    """
    rec = wfdb.rdrecord(os.path.join(root, rid, f"{rid}_PPG"))
    if rec.fs != PPG_FS:
        raise ValueError(f"{rid}: PPG fs {rec.fs}")
    if rec.n_sig == 3 and rec.sig_len == PPG_N:
        names = tuple(s.replace("PPG_", "") for s in rec.sig_name)
        if names != ("R", "G", "B"):
            raise ValueError(f"{rid}: unexpected PPG signal names {rec.sig_name}")
        ch, layout = rec.p_signal.astype(float), "rgb"
    elif rec.n_sig == PPG_N and rec.sig_len == 1:
        x = rec.p_signal.reshape(-1).astype(float)
        if np.nanmax(x) > 0:
            raise ValueError(f"{rid}: version-1 PPG expected to be inverted (negative)")
        ch, names, layout = (-x)[:, None], ("R",), "v1_single_inverted"
    else:
        raise ValueError(f"{rid}: unexpected PPG header ({rec.n_sig} signals x {rec.sig_len})")
    if np.isnan(ch).any():
        raise ValueError(f"{rid}: NaN in PPG")
    return np.arange(PPG_N) / PPG_FS, ch, names, layout


def reference_hr(root, rid):
    """HR from the ECG QRS annotations: median of 60/RR (the dataset's definition)."""
    ann = wfdb.rdann(os.path.join(root, rid, rid), "qrs")
    s = np.asarray(ann.sample, float)
    rr = np.diff(s) / ECG_FS
    if len(rr) < 2:
        return float("nan"), float("nan"), int(len(s))
    return float(np.median(60.0 / rr)), float(60.0 / rr.mean()), int(len(s))


# --------------------------------------------------------------------------- analysis
def run_pipeline(t, ch, names, cfg):
    r = analyze_rgb(t, ch, names=names, cfg=cfg)
    hr = r.hrv["hr"] if r.hrv else float("nan")
    st = r.channel_stats
    return dict(channel=r.channel, sqi=r.sqi_autocorr, snr_db=r.snr_db,
                f0_bpm=r.f0_hz * 60.0, n_beats=int(len(r.beat_times_s)), n_rr=int(len(r.rr_ms)),
                n_valid_rr=int(r.rr_valid.sum()), valid_frac=r.rr_valid_frac, cam_hr=hr,
                gate_pass=bool(r.passed), fail_reasons=";".join(r.fail_reasons),
                **{f"clip_frac_{k}": v["clip_frac"] for k, v in st.items()})


def analyse(root):
    q, si = load_tables(root)
    ids = sorted(d for d in os.listdir(root) if d.isdigit() and os.path.isdir(os.path.join(root, d)))
    if set(ids) != set(q.ID.astype(str)) or set(ids) != set(si.ID.astype(str)):
        raise ValueError("record folders, quality-hr-ann.csv and subject-info.csv do not list the same IDs")
    rows = []
    for rid in ids:
        t, ch, names, layout = load_ppg(root, rid)
        ref_med, ref_mean, n_qrs = reference_hr(root, rid)
        p = run_pipeline(t, ch, names, CFG_PRIMARY)
        e1 = run_pipeline(t, ch, names, CFG_EDGE1)
        row = dict(record=int(rid), participant=int(rid[:3]), layout=layout, n_qrs=n_qrs,
                   ref_hr=ref_med, ref_hr_mean_rr=ref_mean, **p,
                   cam_hr_edge1=e1["cam_hr"], gate_pass_edge1=e1["gate_pass"])
        if layout == "v1_single_inverted":
            nc = run_pipeline(t, ch, names, CFG_NOCLIP)
            row.update(cam_hr_noclip=nc["cam_hr"], gate_pass_noclip=nc["gate_pass"], sqi_noclip=nc["sqi"])
        rows.append(row)
    per = pd.DataFrame(rows)
    per = per.merge(q.rename(columns={"ID": "record", "Quality": "label_good", "HR": "csv_hr"}), on="record")
    per = per.merge(si.rename(columns={"ID": "record"}), on="record")
    per["label_good"] = per.label_good.astype(int).astype(bool)
    per["site"] = per.site_code.map({0: "ear", 1: "finger"})
    per["motion"] = per.motion_code.astype(str)
    per["group"] = np.where(per.participant >= SHIFT_GROUP[0], "142-149", "100-141")
    per["err_hr"] = per.cam_hr - per.ref_hr
    per["abs_err_hr"] = per.err_hr.abs()
    per["err_hr_edge1"] = per.cam_hr_edge1 - per.ref_hr
    per["csv_minus_qrs_hr"] = per.csv_hr - per.ref_hr
    return per.sort_values("record").reset_index(drop=True)


# --------------------------------------------------------------------------- statistics
def boot_counts(n_clusters, rng):
    """Multinomial resampling of participants: (BOOT_N, n_clusters) counts."""
    idx = rng.integers(0, n_clusters, size=(BOOT_N, n_clusters))
    return np.stack([np.bincount(r, minlength=n_clusters) for r in idx])


def pct(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if len(a) else (np.nan, np.nan)


def agreement_cluster(df, err_col="err_hr", ref_col="ref_hr"):
    """Bland-Altman statistics with a participant-level (cluster) bootstrap."""
    d = df[[err_col, ref_col, "participant"]].dropna()
    a = agreement(d[err_col].to_numpy() + d[ref_col].to_numpy(), d[ref_col].to_numpy())
    out = dict(n_records=a["n"], n_participants=int(d.participant.nunique()), bias=a["mean_error"],
               sd_diff=a["sd_diff"], loa_low=a["loa_low"], loa_high=a["loa_high"], mae=a["mae"],
               median_abs_error=a["median_abs_error"], mean_ref=a["mean_ref"],
               frac_within_5bpm=float(np.mean(np.abs(d[err_col]) <= WITHIN_BPM)) if len(d) else np.nan)
    if d.participant.nunique() < 3:
        return out
    g = d.groupby("participant")[err_col]
    s1, s2 = g.sum().to_numpy(), g.apply(lambda x: (x ** 2).sum()).to_numpy()
    sa, n = g.apply(lambda x: x.abs().sum()).to_numpy(), g.size().to_numpy()
    w5 = g.apply(lambda x: (x.abs() <= WITHIN_BPM).sum()).to_numpy()
    c = boot_counts(len(n), np.random.default_rng(BOOT_SEED))
    N = c @ n
    bias = (c @ s1) / N
    sd = np.sqrt(np.maximum((c @ s2) - N * bias ** 2, 0) / np.maximum(N - 1, 1))
    for k, v in dict(bias=bias, sd_diff=sd, loa_low=bias - 1.96 * sd, loa_high=bias + 1.96 * sd,
                     mae=(c @ sa) / N, frac_within_5bpm=(c @ w5) / N).items():
        out[f"{k}_ci_low"], out[f"{k}_ci_high"] = pct(v)
    return out


def proportion_cluster(flags, clusters):
    """Fraction of True with a participant-level bootstrap CI."""
    df = pd.DataFrame(dict(f=np.asarray(flags, bool), c=np.asarray(clusters)))
    if len(df) == 0:
        return dict(n=0, k=0, fraction=np.nan, ci_low=np.nan, ci_high=np.nan)
    g = df.groupby("c").f
    k, n = g.sum().to_numpy(), g.size().to_numpy()
    out = dict(n=int(n.sum()), k=int(k.sum()), fraction=float(k.sum() / n.sum()))
    if len(n) >= 3:
        c = boot_counts(len(n), np.random.default_rng(BOOT_SEED))
        out["ci_low"], out["ci_high"] = pct((c @ k) / np.maximum(c @ n, 1))
    else:
        out["ci_low"] = out["ci_high"] = np.nan
    return out


POPULATIONS = {"all": lambda p: p, "excl_142_149": lambda p: p[p.group == "100-141"],
               "subj_100_141": lambda p: p[p.group == "100-141"],
               "subj_142_149": lambda p: p[p.group == "142-149"]}


def summarise_agreement(per):
    out = []
    subsets = {
        "all_with_estimate": lambda s, v: s,
        "gate_pass": lambda s, v: s[s[v["gate"]]],
        "gate_fail_with_estimate": lambda s, v: s[~s[v["gate"]]],
        "gate_pass_rest": lambda s, v: s[s[v["gate"]] & (s.motion == "0")],
        "gate_pass_rest_finger": lambda s, v: s[s[v["gate"]] & (s.motion == "0") & (s.site == "finger")],
        "gate_pass_finger": lambda s, v: s[s[v["gate"]] & (s.site == "finger")],
        "gate_pass_ear": lambda s, v: s[s[v["gate"]] & (s.site == "ear")],
        "label_good": lambda s, v: s[s.label_good],
        "label_poor": lambda s, v: s[~s.label_good],
        "gate_pass_and_label_good": lambda s, v: s[s[v["gate"]] & s.label_good],
    }
    label_subsets = {"label_good", "label_poor", "gate_pass_and_label_good"}
    variants = {"primary": dict(err="err_hr", gate="gate_pass", hr="cam_hr"),
                "edge1": dict(err="err_hr_edge1", gate="gate_pass_edge1", hr="cam_hr_edge1")}
    for vname, v in variants.items():
        for pname, pf in POPULATIONS.items():
            pop = pf(per)
            for sname, sf in subsets.items():
                if sname in label_subsets and pname in ("all", "excl_142_149"):
                    continue  # the dataset label is reported by participant group only
                s = sf(pop, v)
                a = agreement_cluster(s, v["err"])
                out.append(dict(variant=vname, population=pname, subset=sname,
                                n_records_in_subset=int(len(s)),
                                n_without_estimate=int(s[v["hr"]].isna().sum()), **a))
    return pd.DataFrame(out)


def pass_tables(per):
    rows = []
    for vname, gate in (("primary", "gate_pass"), ("edge1", "gate_pass_edge1")):
        for pname, pf in POPULATIONS.items():
            pop = pf(per)
            for by in (None, "site", "motion", "label_good", "layout"):
                groups = [("all", pop)] if by is None else list(pop.groupby(by))
                for key, s in groups:
                    pr = proportion_cluster(s[gate], s.participant)
                    rows.append(dict(variant=vname, population=pname, by=by or "none",
                                     level=str(key) if by != "motion" else
                                     f"{key} ({'; '.join(MOTION.get(int(m), m) for m in str(key).split(';'))})",
                                     n_participants=int(s.participant.nunique()),
                                     n_records=pr["n"], n_pass=pr["k"], pass_fraction=pr["fraction"],
                                     ci_low=pr["ci_low"], ci_high=pr["ci_high"]))
    by_part = (per.groupby("participant")
               .agg(group=("group", "first"), n_records=("record", "size"),
                    n_pass=("gate_pass", "sum"), pass_fraction=("gate_pass", "mean"),
                    n_with_estimate=("cam_hr", lambda x: int(x.notna().sum())),
                    n_label_good=("label_good", "sum"),
                    median_abs_err_pass=("abs_err_hr", lambda x: np.nan),
                    n_finger=("site", lambda x: int((x == "finger").sum())))
               .reset_index())
    med = per[per.gate_pass].groupby("participant").abs_err_hr.median()
    by_part["median_abs_err_pass"] = by_part.participant.map(med)
    return pd.DataFrame(rows), by_part


def qc_vs_label(per):
    rows = []
    for vname, gate in (("primary", "gate_pass"), ("edge1", "gate_pass_edge1")):
        for grp in ("100-141", "142-149"):
            s = per[per.group == grp]
            y, g = s.label_good.to_numpy(), s[gate].to_numpy()
            tp, fn = int((y & g).sum()), int((y & ~g).sum())
            tn, fp = int((~y & ~g).sum()), int((~y & g).sum())
            po = (tp + tn) / len(s)
            pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / len(s) ** 2
            sens = proportion_cluster(g[y], s.participant[y])
            spec = proportion_cluster(~g[~y], s.participant[~y])
            ppv = proportion_cluster(y[g], s.participant[g])
            rows.append(dict(variant=vname, participants=grp, n_records=len(s),
                             n_participants=int(s.participant.nunique()), tp=tp, fn=fn, tn=tn, fp=fp,
                             sensitivity=sens["fraction"], sens_ci_low=sens["ci_low"], sens_ci_high=sens["ci_high"],
                             specificity=spec["fraction"], spec_ci_low=spec["ci_low"], spec_ci_high=spec["ci_high"],
                             ppv=ppv["fraction"], ppv_ci_low=ppv["ci_low"], ppv_ci_high=ppv["ci_high"],
                             accuracy=po, cohen_kappa=(po - pe) / (1 - pe)))
    return pd.DataFrame(rows)


def csv_hr_vs_qrs(per):
    """Per-participant agreement of the CSV HR column with the QRS-derived HR.

    Also tests the CSV value of row i against the QRS HR of the record
    CSV_ROW_SHIFT rows earlier (rows in ID order, as in the file).
    """
    p = per.sort_values("record").reset_index(drop=True)
    shifted = np.full(len(p), np.nan)
    shifted[CSV_ROW_SHIFT:] = p.csv_hr.to_numpy()[CSV_ROW_SHIFT:] - p.ref_hr.to_numpy()[:-CSV_ROW_SHIFT]
    p["csv_minus_qrs_shifted"] = shifted
    rows = []
    for key, s in list(p.groupby("participant")) + [("100-141", p[p.group == "100-141"]),
                                                    ("142-149", p[p.group == "142-149"]),
                                                    ("all", p)]:
        d, ds = s.csv_minus_qrs_hr, s.csv_minus_qrs_shifted
        rows.append(dict(participant=str(key), n_records=len(s),
                         median_abs_diff_bpm=float(d.abs().median()), max_abs_diff_bpm=float(d.abs().max()),
                         frac_within_1bpm=float((d.abs() <= 1).mean()),
                         frac_within_1bpm_shift54=float((ds.abs() <= 1).mean()) if ds.notna().any() else np.nan))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures
def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(direction="out")


def fig_abs_error_by_participant(per, path):
    # Methods:
    # 1. Records that passed the quality gate (primary configuration, 2 s edge, 5 intervals).
    # 2. Absolute error = |camera HR - ECG HR|, ECG HR = median 60/RR from the QRS annotations.
    # 3. One box per participant (median, IQR, whiskers at 1.5 IQR), every record drawn as a dot.
    # 4. Participants with no approved record are marked n.d.; y axis is symlog (linear below 1 bpm).
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7})
    s = per[per.gate_pass & per.abs_err_hr.notna()]
    parts = sorted(per.participant.unique())
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    data = [s.loc[s.participant == p, "abs_err_hr"].to_numpy() for p in parts]
    pos = np.arange(len(parts))
    nonempty = [i for i, d in enumerate(data) if len(d)]
    ax.boxplot([data[i] for i in nonempty], positions=pos[nonempty], widths=0.6, showfliers=False,
               medianprops=dict(color="black", linewidth=1.2), boxprops=dict(color=COL_GREY, linewidth=0.8),
               whiskerprops=dict(color=COL_GREY, linewidth=0.8), capprops=dict(color=COL_GREY, linewidth=0.8))
    rng = np.random.default_rng(0)
    for i in nonempty:
        col = COL_FAIL if parts[i] >= SHIFT_GROUP[0] else COL_PASS
        ax.scatter(pos[i] + rng.uniform(-0.18, 0.18, len(data[i])), data[i], s=5, color=col,
                   alpha=0.55, linewidth=0, zorder=3)
    for i, d in enumerate(data):
        if not len(d):
            ax.text(pos[i], 0.05, "n.d.", rotation=90, ha="center", va="bottom", fontsize=7, color=COL_GREY)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_yticks([0, 0.5, 1, 2, 5, 10, 20, 50, 100])
    ax.set_yticklabels(["0", "0.5", "1", "2", "5", "10", "20", "50", "100"])
    ax.axhline(WITHIN_BPM, color=COL_GREY, linestyle=":", linewidth=0.8)
    ax.set_xticks(pos)
    ax.set_xticklabels([str(p) for p in parts], rotation=90)
    ax.set_xlim(-0.8, len(parts) - 0.2)
    ax.set_ylim(0, max(100, float(np.nanmax(s.abs_err_hr)) * 1.2) if len(s) else 100)
    ax.set_xlabel("Participant")
    ax.set_ylabel("|Camera HR - ECG HR| (bpm)")
    ax.set_title(f"Absolute HR error of approved 10 s records ({len(s)} records)", loc="left", fontsize=9)
    ax.scatter([], [], s=12, color=COL_PASS, label="participants 100-141")
    ax.scatter([], [], s=12, color=COL_FAIL, label="participants 142-149")
    ax.plot([], [], color=COL_GREY, linestyle=":", label="5 bpm")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=7, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.01))
    style(ax)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_bland_altman(per, path):
    # Methods:
    # 1. Camera HR from the 10 s PPG with the camppg pipeline (primary configuration).
    # 2. Reference HR = median 60/RR from the ECG QRS annotations of the same record.
    # 3. Left: every record with a camera HR (filled = passed the quality gate, open = failed).
    # 4. Right: approved records only. Lines = bias and bias +/- 1.96 SD of the differences in that panel.
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7})
    s = per[per.cam_hr.notna()]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=False)
    for ax, sub, title in ((axes[0], s, "All records with a camera HR"),
                           (axes[1], s[s.gate_pass], "Records that passed the quality gate")):
        mean, diff = (sub.cam_hr + sub.ref_hr) / 2, sub.cam_hr - sub.ref_hr
        ok = sub.gate_pass.to_numpy()
        ax.scatter(mean[ok], diff[ok], s=6, color=COL_PASS, alpha=0.5, linewidth=0, label="passed gate", zorder=3)
        if (~ok).any():
            ax.scatter(mean[~ok], diff[~ok], s=6, facecolor="none", edgecolor=COL_FAIL, alpha=0.5,
                       linewidth=0.5, label="failed gate", zorder=2)
        a = agreement(sub.cam_hr.to_numpy(), sub.ref_hr.to_numpy())
        for yv, ls in ((a["mean_error"], "-"), (a["loa_low"], "--"), (a["loa_high"], "--")):
            ax.axhline(yv, color="black", linewidth=0.9, linestyle=ls, zorder=4)
        ax.axhline(0, color=COL_GREY, linewidth=0.6, linestyle=":")
        ax.set_title(f"{title} (n = {a['n']})", loc="left", fontsize=9)
        ax.set_xlabel("Mean of camera and ECG HR (bpm)")
        ax.text(0.99, 0.02, f"bias {a['mean_error']:.1f}, LoA {a['loa_low']:.1f} to {a['loa_high']:.1f} bpm",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
        style(ax)
    axes[0].set_ylabel("Camera minus ECG HR (bpm)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=7, loc="lower center", ncol=2, markerscale=2,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- README
def f1(x, nd=1):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def write_readme(out, cmd, data_dir, per, summ, passt, byp, qc, csvq):
    L = []
    nrec, npart = len(per), per.participant.nunique()
    v1 = per[per.layout == "v1_single_inverted"]
    nrf = int((~((per.motion == "0") & (per.site == "finger"))).sum())
    L += ["# E7: smartphone PPG heart rate against the ECG (BUT PPG v2.0.0)", "",
          f"Date of run: {RUN_DATE}", "", "Command (run from the repository root):", "", "```", cmd, "```", "",
          f"Input: `{data_dir}` (Brno University of Technology Smartphone PPG Database, BUT PPG, version 2.0.0, "
          "PhysioNet, CC BY 4.0, DOI 10.13026/tn53-8153). Each record is 10 s of smartphone PPG at 30 Hz "
          "(Xiaomi Mi9 or Huawei P20 Pro, index finger on the rear camera or ear on the front camera), a "
          "single-lead ECG at 1000 Hz with manually checked QRS annotations (`.qrs`), `quality-hr-ann.csv` "
          "(binary quality label and reference HR) and `subject-info.csv` (measurement site and motion code). "
          f"{nrec} records from {npart} participants were analysed, all records in the folder. "
          "`sha256sum -c SHA256SUMS.txt` passed. Files were only read (Python started with `-I`).", "",
          "Code: this script and `src/camppg/` (the same pipeline as `results/e7_welltory`). Parameters: "
          f"bootstrap {BOOT_N} resamples of participants, seed {BOOT_SEED}.", ""]
    L += ["## Files", "",
          "- `per_record.csv`: one row per record. Camera pipeline output (`channel`, `sqi`, `snr_db`, `f0_bpm`, "
          "beats, intervals, `valid_frac`, `cam_hr`, `gate_pass`, `fail_reasons`, clipping fraction per channel), "
          "the same for the sensitivity configuration with a 1 s edge (`*_edge1`), the reference HR from the QRS annotations "
          "(`ref_hr`, median of 60/RR, and `ref_hr_mean_rr`), the dataset's `label_good` and `csv_hr`, site, "
          "motion, participant group and errors (camera minus ECG). For the 48 version-1.0.0 records also "
          "`cam_hr_noclip`, `gate_pass_noclip`, `sqi_noclip` (decoding check, below).",
          "- `agreement_summary.csv`: HR agreement by configuration (`primary` = 2 s edge, `edge1` = 1 s edge), "
          "population (`all`, "
          "`excl_142_149`, `subj_100_141`, `subj_142_149`) and subset. Number of records and participants, "
          "records without a camera HR, bias (mean of camera minus ECG), SD of the differences, 95 % limits "
          "of agreement (bias +/- 1.96 SD), MAE, median absolute error, fraction within 5 bpm, and percentile "
          "bootstrap 95 % CIs with participants as the resampling unit (records of a resampled participant "
          "enter together). Subsets that use the dataset's quality label are given per participant group only.",
          "- `pass_fraction.csv`: fraction of records that pass our quality gate, overall and by site, motion "
          "code, dataset label and header layout, with participant-bootstrap CIs.",
          "- `pass_by_participant.csv`: records, approved records, records with a camera HR, good-quality "
          "labels and median absolute HR error of approved records, per participant.",
          "- `qc_vs_dataset_label.csv`: our gate against the dataset label (label 1 = positive), per participant "
          "group. Sensitivity = P(pass | label 1), specificity = P(fail | label 0), PPV, accuracy, Cohen's kappa, "
          "participant-bootstrap CIs.",
          "- `csv_hr_vs_qrs.csv`: per participant (and pooled by group), agreement of the HR column of "
          f"`quality-hr-ann.csv` with the QRS-derived HR, unshifted and with a {CSV_ROW_SHIFT}-row shift.",
          "- `bland_altman_hr.png`: Bland-Altman plots of HR, all records with a camera HR (left) and approved "
          "records (right).",
          "- `abs_hr_error_by_participant.png`: boxplots of the absolute HR error of approved records, one box "
          "per participant, every record drawn as a dot, symlog axis.", ""]
    g = csvq.set_index("participant")
    L += ["## Analysis decisions", "",
          "1. Reference HR. The HR of every record is the median of 60/RR computed from the QRS annotations "
          "(`.qrs`, 1000 Hz time base), which is the definition given for the reference HR in the dataset "
          "description, and not the `HR` column of `quality-hr-ann.csv`. Reason: for participants 100 to 141 the "
          f"CSV column agrees with the QRS-derived HR within 1 bpm in {100*g.loc['100-141','frac_within_1bpm']:.1f} % "
          f"of records ({int(g.loc['100-141','n_records'])} records), but for participants 142 to 149 only in "
          f"{100*g.loc['142-149','frac_within_1bpm']:.1f} % ({int(g.loc['142-149','n_records'])} records, "
          f"differences up to {f1(g.loc['142-149','max_abs_diff_bpm'],0)} bpm). Compared with the QRS HR of the "
          f"record {CSV_ROW_SHIFT} rows earlier in the file, {100*g.loc['142-149','frac_within_1bpm_shift54']:.1f} % "
          "of those rows agree within 1 bpm, which is consistent with the column being offset by "
          f"{CSV_ROW_SHIFT} rows for these participants. An independent R-peak detection on the ECG of a sample "
          "of these records and the dominant frequency of their PPG agreed with the QRS annotations, not with the "
          "CSV column (checked during data inspection, not part of this script). See `csv_hr_vs_qrs.csv`. "
          "The main results use all participants, and a sensitivity analysis excludes participants 142 to 149.",
          "2. Dataset quality label. Used as provided. Its alignment for participants 142 to 149 could not be "
          "confirmed, so every result that depends on it is reported separately for participants 100 to 141 and "
          "142 to 149.",
          f"3. Header layouts. {int((per.layout=='rgb').sum())} records (112001 on) have a standard header with "
          f"three signals (R, G, B intensity) of 300 samples. The {len(v1)} records of version 1.0.0 (100001 to "
          "111004) have a header that declares 300 signals of one sample each (signals and samples swapped). "
          "`wfdb` reads them as an array of shape (1, 300), which is the single PPG signal in sample order. Per "
          "the dataset description this is the red channel and it was inverted (values are negative), so it is "
          "negated to intensity before the pipeline. The ECG headers of these records have the same layout and are "
          "not used, since the reference comes from the `.qrs` files.",
          "4. Channel and polarity. As in the camppg video pipeline (`camppg.analyze_rgb`), each available "
          "channel is a candidate unless it is flat or more than 50 % of its samples are within 1 unit of 0 or "
          "255, the candidate with the highest autocorrelation SQI is analysed, and beats are the minima of light "
          "intensity (peaks of the inverted signal). Chosen channels (primary): "
          + ", ".join(f"{k} {v}" for k, v in per.channel.replace('', 'none').value_counts().items()) + ".",
          "5. Quality gate on 10 s records. The camppg quality gate drops beats within 2 s of the ends and needs "
          "SQI >= 0.5, valid-RR fraction >= 0.85 and at least 10 valid intervals. The primary configuration keeps "
          "the camppg 2 s edge (6 s of beats) and its SQI and valid-fraction thresholds. Ten intervals do not "
          "fit in 6 s below 100 bpm, so the minimum number of valid intervals is lowered to 5. This is the lowest "
          "minimum the 2 s edge allows: the shortest Welltory capture (20 s, 16 s of beats) needed 10 intervals, "
          "i.e. 0.63 per s, and 6 s x 0.63 = 3.8, but `hrv_metrics` returns an HR only with at least 5 valid "
          "intervals. Five intervals need about 6 beats in 6 s, so records with an HR below about 60 bpm can fail "
          "for this reason alone. With a 10 s signal the SQI is computed on one window covering the whole record. "
          "Sensitivity configuration `edge1`: 1 s edge (8 s of beats) with the same 5-interval minimum.",
          "6. Camera HR = 60000 / mean of the valid RR intervals (as in the camppg pipeline). Records with fewer than 5 "
          "valid intervals have no camera HR and fail the gate. They are counted in `n_without_estimate` and "
          "in the pass fractions, and they cannot enter the agreement statistics.",
          "7. Statistics. Bland and Altman bias and 95 % limits of agreement, MAE. Records of one participant are "
          "not independent, so all CIs come from a bootstrap over participants. The limits of agreement are "
          "computed over pooled records without modelling repeated measures.",
          "8. HRV. RMSSD and SDNN of 10 s (about 10 intervals) are not computed, because 10 s is too short for "
          "them to be meaningful.", ""]
    # key numbers
    def srow(var, pop, sub):
        r = summ[(summ.variant == var) & (summ.population == pop) & (summ.subset == sub)]
        return r.iloc[0] if len(r) else None
    L += ["## Key numbers (primary configuration, reference HR from QRS)", "",
          "| Population | Subset | Records | Participants | No camera HR | Bias (95 % CI) | SD diff | 95 % LoA (CI of lower; upper) | MAE (95 % CI) | Within 5 bpm |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    order = [("all", "all_with_estimate"), ("all", "gate_pass"), ("all", "gate_fail_with_estimate"),
             ("all", "gate_pass_rest"), ("all", "gate_pass_rest_finger"), ("all", "gate_pass_finger"), ("all", "gate_pass_ear"),
             ("excl_142_149", "all_with_estimate"), ("excl_142_149", "gate_pass"),
             ("subj_100_141", "label_good"), ("subj_100_141", "label_poor"), ("subj_100_141", "gate_pass_and_label_good"),
             ("subj_142_149", "all_with_estimate"), ("subj_142_149", "gate_pass"),
             ("subj_142_149", "label_good"), ("subj_142_149", "label_poor"), ("subj_142_149", "gate_pass_and_label_good")]
    for pop, sub in order:
        r = srow("primary", pop, sub)
        if r is None:
            continue
        L.append(f"| {pop} | {sub} | {r.n_records} | {r.n_participants} | {r.n_without_estimate} | "
                 f"{f1(r.bias)} ({f1(r.bias_ci_low)} to {f1(r.bias_ci_high)}) | {f1(r.sd_diff)} | "
                 f"{f1(r.loa_low)} to {f1(r.loa_high)} ({f1(r.loa_low_ci_low)} to {f1(r.loa_low_ci_high)}; "
                 f"{f1(r.loa_high_ci_low)} to {f1(r.loa_high_ci_high)}) | {f1(r.mae)} ({f1(r.mae_ci_low)} to "
                 f"{f1(r.mae_ci_high)}) | {100*r.frac_within_5bpm:.1f} % |")
    ap_ = per[per.gate_pass & per.abs_err_hr.notna()]
    L += ["", f"Approved records (primary, all participants): median absolute HR error "
          f"{f1(ap_.abs_err_hr.median())} bpm (IQR {f1(ap_.abs_err_hr.quantile(.25))} to "
          f"{f1(ap_.abs_err_hr.quantile(.75))}), {int((ap_.abs_err_hr > 20).sum())} of {len(ap_)} records "
          "with an error above 20 bpm. With `ref_hr_mean_rr` as reference: bias "
          f"{f1((ap_.cam_hr - ap_.ref_hr_mean_rr).mean())} bpm, MAE {f1((ap_.cam_hr - ap_.ref_hr_mean_rr).abs().mean())} bpm.", ""]
    pp = passt[(passt.variant == "primary")]
    L += ["Pass fraction of our quality gate (primary), with participant-bootstrap 95 % CI:", ""]
    for pop in ("all", "excl_142_149"):
        for by in ("none", "site", "motion", "label_good", "layout"):
            for _, r in pp[(pp.population == pop) & (pp.by == by)].iterrows():
                L.append(f"- {pop}, {by} = {r.level}: {r.n_pass}/{r.n_records} = {100*r.pass_fraction:.1f} % "
                         f"({100*r.ci_low:.1f} to {100*r.ci_high:.1f} %), {r.n_participants} participants")
    L.append("")
    L.append(f"Per participant (primary): median pass fraction {100*byp.pass_fraction.median():.1f} %, range "
             f"{100*byp.pass_fraction.min():.1f} to {100*byp.pass_fraction.max():.1f} %. Participants with no "
             f"approved record: {', '.join(str(p) for p in byp.participant[byp.n_pass == 0]) or 'none'}.")
    L += ["", "Our gate against the dataset quality label:", "",
          "| Config | Participants | Records | TP | FN | TN | FP | Sensitivity (95 % CI) | Specificity (95 % CI) | PPV | Kappa |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in qc.iterrows():
        L.append(f"| {r.variant} | {r.participants} | {r.n_records} | {r.tp} | {r.fn} | {r.tn} | {r.fp} | "
                 f"{f1(100*r.sensitivity)} % ({f1(100*r.sens_ci_low)} to {f1(100*r.sens_ci_high)}) | "
                 f"{f1(100*r.specificity)} % ({f1(100*r.spec_ci_low)} to {f1(100*r.spec_ci_high)}) | "
                 f"{f1(100*r.ppv)} % | {r.cohen_kappa:.2f} |")
    r2 = srow("edge1", "all", "gate_pass")
    p2 = passt[(passt.variant == "edge1") & (passt.population == "all") & (passt.by == "none")].iloc[0]
    r2r = srow("edge1", "all", "gate_pass_rest")
    L += ["", f"Sensitivity configuration `edge1` (1 s edge): pass {p2.n_pass}/{p2.n_records} = "
          f"{100*p2.pass_fraction:.1f} %, approved records bias {f1(r2.bias)} bpm, LoA {f1(r2.loa_low)} to "
          f"{f1(r2.loa_high)} bpm, MAE {f1(r2.mae)} bpm (n = {r2.n_records}); approved resting records MAE "
          f"{f1(r2r.mae)} bpm (n = {r2r.n_records}).", ""]
    # check of the records in the version-1.0.0 layout
    v1e = v1.cam_hr.notna().sum()
    d_nc = (v1.cam_hr_noclip - v1.ref_hr)
    L += ["## Check of the version-1.0.0 records", "",
          f"With the camppg channel rule, {int(v1e)} of the {len(v1)} records yield a camera HR and "
          f"{int(v1.gate_pass.sum())} pass the gate (the red channel sits near 255 and is excluded as clipped in "
          f"{int((v1.channel == '').sum())} records). As a decoding check only, the same records were run without "
          f"the clipping exclusion: {int(d_nc.notna().sum())} yield an HR, the median absolute difference to the "
          f"ECG HR is {f1(d_nc.abs().median())} bpm and {int((d_nc.abs() <= 5).sum())} are within 5 bpm "
          f"({int(v1.gate_pass_noclip.sum())} would pass the gate, and among them the median absolute difference "
          f"is {f1(d_nc[v1.gate_pass_noclip.astype(bool)].abs().median())} bpm). This shows that the decoded "
          "signal and its polarity give a coherent HR. The check is not used in any result.", ""]
    L += ["## Limitations", "",
          "- Records last 10 s, so only HR is evaluated. HRV metrics and the camppg gate as specified for "
          "longer captures do not apply; the interval minimum of the gate is lowered for 10 s (decision 5).",
          "- The phone model is not given per record, so no breakdown by device is possible. Site and motion "
          "codes are reported instead.",
          f"- {int(nrf)} of {nrec} records ({100*nrf/nrec:.1f} %) are not resting fingertip captures (ear, or a "
          "motion code other than rest), so the all-records numbers describe a harder setting than the capture "
          "the monitor assumes. The `gate_pass_rest_finger` subset (approved, rest, fingertip) is the closest to "
          "that use, followed by `gate_pass_rest` and `gate_pass_finger`.",
          "- The reference HR is the median of 60/RR over the whole ECG segment, while the camera HR uses the "
          "mean interval over the beats inside the PPG span (edges dropped). Part of the difference is this "
          "definition, not measurement error (`ref_hr_mean_rr` is kept for comparison).",
          "- The CSV HR column of participants 142 to 149 was replaced by the QRS-derived HR, and the alignment "
          "of their quality label could not be confirmed (decisions 1 and 2).",
          "- Limits of agreement pool records of the same participant; the bootstrap CIs account for clustering "
          "but the limits themselves do not separate within- and between-participant variance.",
          "- The gate thresholds come from the camppg pipeline and were not tuned on this dataset. The primary "
          "configuration keeps the camppg 2 s edge and lowers only the interval minimum, to the lowest value "
          "that yields an HR; the `edge1` configuration (1 s edge) is reported to show the effect of the edge.", ""]
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", required=True, help="BUT PPG v2.0.0 folder (record folders and CSV files)")
    ap.add_argument("--out-dir", required=True, help="output folder")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    per = analyse(args.data_dir)
    summ = summarise_agreement(per)
    passt, byp = pass_tables(per)
    qc = qc_vs_label(per)
    csvq = csv_hr_vs_qrs(per)
    o = args.out_dir
    per.to_csv(os.path.join(o, "per_record.csv"), index=False, float_format="%.4f")
    summ.to_csv(os.path.join(o, "agreement_summary.csv"), index=False, float_format="%.4f")
    passt.to_csv(os.path.join(o, "pass_fraction.csv"), index=False, float_format="%.4f")
    byp.to_csv(os.path.join(o, "pass_by_participant.csv"), index=False, float_format="%.4f")
    qc.to_csv(os.path.join(o, "qc_vs_dataset_label.csv"), index=False, float_format="%.4f")
    csvq.to_csv(os.path.join(o, "csv_hr_vs_qrs.csv"), index=False, float_format="%.4f")
    fig_bland_altman(per, os.path.join(o, "bland_altman_hr.png"))
    fig_abs_error_by_participant(per, os.path.join(o, "abs_hr_error_by_participant.png"))
    root = os.path.dirname(HERE)
    cmd = "python3 -I " + " ".join([os.path.relpath(os.path.abspath(sys.argv[0]), root)] + sys.argv[1:])
    write_readme(o, cmd, args.data_dir, per, summ, passt, byp, qc, csvq)
    print(f"wrote {o}: {len(per)} records, {per.participant.nunique()} participants")


if __name__ == "__main__":
    main()
