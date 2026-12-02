#!/usr/bin/env python3
"""E6: cost of keeping and querying the personal baseline on a device, replaying a real series.

Each configuration (window 14, 30, 60 x regime test none, cusum, page_hinkley) replays the chosen series
through ``PersonalBaselineDetector.step`` (one call per period, as on the device, update and scoring
together). The series is replayed --repeat times back to back so that the number of timed updates is large.
Measured: latency of every update (time.perf_counter_ns), peak Python memory allocated during the replay
(tracemalloc), size of the detector state serialised with pickle, and the maximum resident memory of the
process (resource.getrusage). Optionally the battery current and voltage are sampled from
/sys/class/power_supply while the replay runs, which only works on devices that expose those files.

The script runs the same way on a laptop, under Termux or under Pydroid 3 on Android. It writes the
platform it ran on and whether that platform is Android. A run outside Android is NOT a phone measurement.

Inputs: either --tidy-csv (a tidy table written by a pbdata loader with --out, or by count_coverage.py
--save-tidy) or --data-dir with --dataset (loads through pbdata). Only numpy and pandas are needed, plus
matplotlib for the optional figure.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pickle
import platform
import shlex
import subprocess
import sys
import threading
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pbdetect import DetectorConfig, PersonalBaselineDetector  # noqa: E402

SCRIPT = Path(__file__).name
BATTERY_DIR = Path("/sys/class/power_supply/battery")


def is_android() -> bool:
    return (hasattr(sys, "getandroidapilevel") or "ANDROID_ROOT" in os.environ or "ANDROID_DATA" in os.environ
            or Path("/system/build.prop").exists())


def getprop(name: str) -> str | None:
    try:
        out = subprocess.run(["getprop", name], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def device_info(label: str) -> dict:
    info = {"device_label": label, "is_android": is_android(), "platform": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor(), "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__, "cpu_count": os.cpu_count()}
    if info["is_android"]:
        for key in ("ro.product.manufacturer", "ro.product.model", "ro.build.version.release",
                    "ro.build.version.sdk", "ro.soc.model"):
            info[key] = getprop(key)
    return info


def load_series(a) -> tuple[pd.Series, dict]:
    if a.tidy_csv:
        tidy = pd.read_csv(a.tidy_csv)
        src = {"tidy_csv": str(a.tidy_csv)}
    else:
        import pbdata

        tidy = pbdata.load_dataset(a.dataset, a.data_dir)
        src = {"data_dir": str(a.data_dir), "dataset": a.dataset}
    need = {"person_id", "period", "indicator", "value"}
    if not need <= set(tidy.columns):
        raise SystemExit(f"Input has columns {list(tidy.columns)}; expected at least {sorted(need)}")
    tidy["person_id"] = tidy["person_id"].astype(str)
    ind = a.indicator or sorted(tidy["indicator"].unique())[0]
    sub = tidy[tidy["indicator"] == ind]
    if sub.empty:
        raise SystemExit(f"Indicator {ind} not in the input. Available: {sorted(tidy['indicator'].unique())}")
    pid = a.person or sub.groupby("person_id").size().idxmax()
    sub = sub[sub["person_id"] == str(pid)]
    s = sub.assign(period=pd.to_datetime(sub["period"])).set_index("period")["value"].sort_index()
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"))
    src.update({"indicator": ind, "person_id": str(pid), "n_periods": int(len(s)), "n_valid": int(s.notna().sum())})
    return s, src


class BatterySampler(threading.Thread):
    """Samples current_now and voltage_now; values are microamperes and microvolts on most kernels."""

    def __init__(self, interval: float):
        super().__init__(daemon=True)
        self.interval, self.samples, self._halt = interval, [], threading.Event()

    @staticmethod
    def readable() -> bool:
        try:
            for f in ("current_now", "voltage_now"):
                int((BATTERY_DIR / f).read_text().strip())
            return True
        except Exception:
            return False

    def run(self):
        while not self._halt.is_set():
            try:
                c = int((BATTERY_DIR / "current_now").read_text().strip())
                v = int((BATTERY_DIR / "voltage_now").read_text().strip())
                self.samples.append((time.time(), c, v))
            except Exception:
                pass
            self._halt.wait(self.interval)

    def stop(self):
        self._halt.set()
        self.join(timeout=5)

    def summary(self) -> dict:
        if not self.samples:
            return {"battery_samples": 0}
        arr = np.array(self.samples, dtype=float)
        # ASSUMPTION: current_now in microamperes and voltage_now in microvolts (sign convention varies by device).
        power_w = np.abs(arr[:, 1] * 1e-6) * (arr[:, 2] * 1e-6)
        return {"battery_samples": len(arr), "mean_current_uA": float(arr[:, 1].mean()),
                "mean_voltage_uV": float(arr[:, 2].mean()), "mean_power_W_estimate": float(power_w.mean())}


def replay(values: np.ndarray, valid: np.ndarray, cfg: DetectorConfig, battery: float | None):
    det = PersonalBaselineDetector(cfg)
    for v, ok in zip(values[: min(len(values), 200)], valid):  # untimed warm-up of the interpreter paths
        det.step(v, bool(ok))
    det.reset()
    lat = np.empty(len(values), dtype=np.int64)
    sampler = None
    if battery:
        sampler = BatterySampler(battery)
        sampler.start()
    tracemalloc.start()
    t_start = time.perf_counter()
    clock = time.perf_counter_ns
    step = det.step
    for i in range(len(values)):
        t0 = clock()
        step(values[i], bool(valid[i]))
        lat[i] = clock() - t0
    wall = time.perf_counter() - t_start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    bat = {}
    if sampler:
        sampler.stop()
        bat = sampler.summary()
    us = lat / 1000.0
    row = {"n_updates": int(len(values)), "wall_s": wall, "latency_mean_us": float(us.mean()),
           "latency_median_us": float(np.median(us)), "latency_p95_us": float(np.percentile(us, 95)),
           "latency_p99_us": float(np.percentile(us, 99)), "latency_max_us": float(us.max()),
           "updates_per_s": len(values) / wall if wall > 0 else float("nan"),
           "tracemalloc_peak_bytes": int(peak), "state_pickle_bytes": len(pickle.dumps(det)),
           "baseline_values_held": len(getattr(det, "_accepted", [])), **bat}
    return row, us


def max_rss_bytes() -> int | None:
    try:
        import resource

        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(r if sys.platform == "darwin" else r * 1024)  # Linux and Android report kilobytes
    except Exception:
        return None


ENERGY_NOTE = """Energy on Android (not measured by this script unless /sys/class/power_supply is readable):
1. Charge the phone fully, unplug it, close other apps, keep the screen at a fixed brightness.
2. From a computer with adb: `adb shell dumpsys batterystats --reset`.
3. Run this script with a long replay (for example --repeat 200) and note the wall time it prints.
4. Run `adb shell dumpsys batterystats > batterystats_run.txt` and send that file. The estimated power use of
   the app (Termux is com.termux, Pydroid 3 is ru.iiec.pydroid3) is in the section "Estimated power use (mAh)".
5. Repeat steps 2 to 4 with the phone idle for the same wall time, with the same app open, and send that file
   too. The energy of the detector is the difference between the two runs.
Battery Historian (github.com/google/battery-historian) reads the same files if a plot is wanted."""


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--tidy-csv", help="tidy table (person_id, period, indicator, value, n_samples)")
    src.add_argument("--data-dir", help="data root, used with --dataset")
    p.add_argument("--dataset", help="dataset name under --data-dir (subject_a, subject_b, lifesnaps, baigutanova)")
    p.add_argument("--person", default=None, help="person id (default: the one with most valid periods)")
    p.add_argument("--indicator", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device-label", required=True, help='free text, e.g. "Android 13 phone, Termux"')
    p.add_argument("--repeat", type=int, default=None, help="replays of the series (default: >= 20000 updates)")
    p.add_argument("--windows", type=int, nargs="+", default=[14, 30, 60])
    p.add_argument("--regimes", nargs="+", default=["none", "cusum", "page_hinkley"])
    p.add_argument("--rounds", type=int, default=3, help="independent replays per configuration")
    p.add_argument("--battery-sample-s", type=float, default=None, help="sample battery files every N seconds")
    p.add_argument("--save-samples", action="store_true", help="save every latency (large)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="kept for a uniform interface; unused")
    a = p.parse_args(argv)
    if a.data_dir and not a.dataset:
        p.error("--dataset is required with --data-dir")
    out = Path(a.out_dir)
    results_dir = Path(__file__).resolve().parents[1] / "results"
    src_path = a.tidy_csv or a.data_dir
    if "synthetic" in str(Path(src_path).resolve()).lower() and results_dir in Path(out).resolve().parents:
        raise SystemExit("Refusing to write measurements of synthetic input into results/.")
    out.mkdir(parents=True, exist_ok=True)
    started = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    s, source = load_series(a)
    base = s.to_numpy(dtype=float)
    reps = a.repeat or max(1, int(np.ceil(20000 / len(base))))
    values = np.tile(base, reps)
    valid = np.isfinite(values)
    info = device_info(a.device_label)
    battery = a.battery_sample_s if (a.battery_sample_s and BatterySampler.readable()) else None
    if a.battery_sample_s and not battery:
        print("[measure_device_cost] battery files not readable here; energy not sampled", file=sys.stderr)

    rows, samples = [], {}
    for w in a.windows:
        for reg in a.regimes:
            regime = None if reg == "none" else reg
            cfg = DetectorConfig(window=w, regime=regime)
            for rnd in range(a.rounds):
                row, us = replay(values, valid, cfg, battery)
                rows.append({"config": f"w{w}_{reg}", "window": w, "regime": reg, "round": rnd, **row})
                samples[f"w{w}_{reg}"] = us
                print(f"w={w:>2} {reg:<12} round {rnd}: median {row['latency_median_us']:.1f} us, "
                      f"p99 {row['latency_p99_us']:.1f} us, peak {row['tracemalloc_peak_bytes'] / 1024:.1f} KiB")
    df = pd.DataFrame(rows)
    df["max_rss_bytes_process"] = max_rss_bytes()
    df.to_csv(out / "e6_latency.csv", index=False, float_format="%.6g")
    meta = {"device": info, "source": source, "replays": reps, "n_updates_per_round": int(len(values)),
            "battery_sampled": bool(battery), "started": started}
    (out / "e6_device.json").write_text(json.dumps(meta, indent=2))
    outputs = {"e6_latency.csv": "one row per configuration and round: latency statistics per update (us), "
               "throughput, tracemalloc peak during the replay, pickled state size, values held in the window, "
               "battery estimates when sampled, maximum resident memory of the process",
               "e6_device.json": "platform, device label, Android properties, input series, number of updates"}
    if a.save_samples:
        pd.DataFrame({k: pd.Series(v) for k, v in samples.items()}).to_csv(out / "e6_latency_samples.csv", index=False)
        outputs["e6_latency_samples.csv"] = "every latency of the last round (us), one column per configuration"
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 3.2))
        keys = list(samples)
        ax.boxplot([samples[k] for k in keys], showfliers=False)
        ax.set_xticks(range(1, len(keys) + 1))
        ax.set_xticklabels(keys, rotation=40, ha="right")
        ax.set_ylabel("Latency per update (us)")
        where = "Android" if info["is_android"] else "NOT a phone"
        ax.set_title(f"E6: {a.device_label} ({where}), last round, outliers hidden", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "e6_latency.png", dpi=200)
        outputs["e6_latency.png"] = "boxplots of the latency per update for each configuration (last round)"
    except Exception as exc:  # matplotlib is optional on the phone
        print(f"[measure_device_cost] no figure ({exc})", file=sys.stderr)

    finished = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    cmd = "python3 " + " ".join(shlex.quote(x) for x in [f"scripts/{SCRIPT}"] + argv)
    lines = ["# E6: cost of the detector update on a device", ""]
    if not info["is_android"]:
        lines += ["**This run did NOT happen on Android. It is not a phone measurement and must not be reported "
                  "as one.**", ""]
    if "synthetic" in str(Path(src_path).resolve()).lower():
        lines += ["**SYNTHETIC TEST INPUT. Nothing in this folder is a result.**", ""]
    lines += [__doc__.split("\n", 2)[2].strip(), "", "## Command", "", "```", cmd, "```", "",
              f"Started {started}, finished {finished}.", "", "## Device", "", "```json",
              json.dumps(info, indent=2), "```", "", "## Input", "", "```json", json.dumps(source, indent=2), "```",
              "", f"The series ({source['n_periods']} periods, {source['n_valid']} valid) was replayed {reps} times, "
              f"{len(values)} updates per round, {a.rounds} round(s) per configuration.", "",
              "## Outputs", ""] + [f"- `{k}`: {v}" for k, v in outputs.items()] + ["", "## Energy", "", ENERGY_NOTE]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")
    return df


if __name__ == "__main__":
    main()
