"""Loader for a Samsung Health personal data export (subject B, Samsung wearables; the device changed over the years).

Format assumptions are tagged ``# ASSUMPTION:``.
Samsung changes this export between app versions, so run ``--inspect`` first.

Indicators produced (one per night, labelled with the date of the morning)
* ``resting_hr_bpm``  : low percentile (default 5th) of heart rate in the night window (23:00 to 07:00).
* ``rmssd_median_ms`` : median RMSSD of the HRV windows (about 30 s each) recorded during sleep.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C
from .generic_hr_csv import nightly_resting_hr

# ASSUMPTION: heart-rate table is `com.samsung.shealth.tracker.heart_rate.<export timestamp>.csv`, and each of
# its rows is one heart-rate reading (the per-minute values that some exports keep in binning JSON files of the
# heart-rate table are not used).
HR_PATTERNS = ["com.samsung.shealth.tracker.heart_rate.*.csv", "*tracker.heart_rate*.csv"]
# ASSUMPTION: HRV table is `com.samsung.health.hrv.<export timestamp>.csv`, and the 30-second windows of
# each sleep session are in JSON files under `jsons/com.samsung.health.hrv/<x>/<uuid>.binning_data.json`.
HRV_CSV_PATTERNS = ["com.samsung.health.hrv.*.csv", "*health.hrv*.csv"]
HRV_JSON_DIR_HINT = "hrv"
# ASSUMPTION: Samsung CSVs have a first metadata line (table name, numbers) before the header line, and
# data rows end with an extra comma (handled with index_col=False).
# ASSUMPTION: column names carry a prefix such as `com.samsung.health.heart_rate.`; columns are matched
# by the last dotted component: start_time, heart_rate, time_offset.
# ASSUMPTION: start_time in the CSVs is a UTC string `YYYY-MM-DD HH:MM:SS.mmm`, and time_offset looks
# like `UTC-0300`. Local time = start_time + time_offset.
# ASSUMPTION: each JSON window is an object with `start_time` in epoch MILLISECONDS (UTC) and `rmssd` in ms.
# ASSUMPTION: when a row has no usable time_offset (and for every JSON window, which carries none), local
# time is UTC converted to the IANA zone America/Sao_Paulo. The zone database applies the Brazilian daylight
# saving time that existed until February 2019, which a fixed UTC-3 offset would miss.
DEFAULT_TZ = "America/Sao_Paulo"
JSON_TIME_KEYS = ["start_time", "startTime", "time"]
JSON_RMSSD_KEYS = ["rmssd", "RMSSD"]


def read_samsung_csv(path) -> pd.DataFrame:
    """Read a Samsung Health CSV, skipping the metadata line when present; strip column prefixes."""
    with open(path, "r", errors="replace") as fh:
        first = fh.readline()
    skip = 1 if first.count(",") <= 3 and "time" not in first.lower() else 0
    df = pd.read_csv(path, skiprows=skip, index_col=False, low_memory=False)
    short = [str(c).rsplit(".", 1)[-1] for c in df.columns]
    if len(set(short)) == len(short):
        df.columns = short
    else:  # keep the first occurrence of each short name, full name for the others
        seen, cols = set(), []
        for full, s in zip(df.columns, short):
            cols.append(s if s not in seen else str(full))
            seen.add(s)
        df.columns = cols
    return df


def _offset_hours(series: pd.Series | None, n: int) -> pd.Series:
    """Hours east of UTC parsed from values like 'UTC-0300'; NaN where absent or unreadable."""
    if series is None:
        return pd.Series([np.nan] * n)

    def parse(v):
        m = re.search(r"([+-])(\d{2}):?(\d{2})", str(v))
        if not m:
            return np.nan
        h = int(m.group(2)) + int(m.group(3)) / 60.0
        return h if m.group(1) == "+" else -h

    return series.map(parse).reset_index(drop=True).astype(float)


def _parse_utc(values: pd.Series) -> pd.Series:
    v = values.reset_index(drop=True)
    num = pd.to_numeric(v, errors="coerce")
    if num.notna().mean() > 0.95:
        return pd.to_datetime(num, unit="ms", errors="coerce")
    return pd.to_datetime(v, errors="coerce")


def _to_local(utc_values: pd.Series, offsets: pd.Series | None, local_tz: str = DEFAULT_TZ) -> pd.Series:
    """Naive local wall-clock time: UTC + time_offset where known, otherwise UTC converted to local_tz."""
    utc = _parse_utc(utc_values)
    by_zone = utc.dt.tz_localize("UTC").dt.tz_convert(local_tz).dt.tz_localize(None)
    if offsets is None:
        return by_zone
    off = offsets.reset_index(drop=True)
    by_offset = utc + pd.to_timedelta(off.fillna(0.0), unit="h")
    return by_offset.where(off.notna(), by_zone)


def read_hr_samples(data_dir, local_tz: str = DEFAULT_TZ) -> pd.DataFrame:
    path = C.find_one(data_dir, HR_PATTERNS, "the Samsung Health heart-rate CSV")
    df = read_samsung_csv(path)
    C.require_columns(df, ["start_time", "heart_rate"], path)
    off = _offset_hours(df["time_offset"], len(df)) if "time_offset" in df.columns else None
    if off is None or off.isna().all():
        print(f"[samsung] no usable time_offset in {path}; converting UTC to {local_tz}", file=sys.stderr)
    local = _to_local(df["start_time"], off, local_tz)
    out = pd.DataFrame({"local": local, "hr": pd.to_numeric(df["heart_rate"], errors="coerce").reset_index(drop=True)})
    if out["local"].isna().mean() > 0.05:
        raise C.DataFormatError(f"File {path}: start_time could not be parsed; first values "
                                f"{list(df['start_time'].head(3))}")
    return out.dropna().drop_duplicates("local").sort_values("local")


def read_hrv_windows(data_dir, local_tz: str = DEFAULT_TZ) -> pd.DataFrame:
    """Return HRV windows as columns local, rmssd. Tries JSON window files, then a flat CSV with rmssd."""
    root = Path(data_dir)
    jsons = [p for p in sorted(root.rglob("*.json")) if HRV_JSON_DIR_HINT in str(p.relative_to(root)).lower()]
    rows = []
    for jp in jsons:
        try:
            data = json.loads(jp.read_text(errors="replace"))
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [])
        for w in data:
            if not isinstance(w, dict):
                continue
            t = next((w[k] for k in JSON_TIME_KEYS if k in w), None)
            r = next((w[k] for k in JSON_RMSSD_KEYS if k in w), None)
            if t is not None and r is not None:
                rows.append((t, r))
    if rows:
        d = pd.DataFrame(rows, columns=["t", "rmssd"])
        t = pd.to_numeric(d["t"], errors="coerce")
        if not (1e11 < t.median() < 1e13):
            raise C.DataFormatError(
                f"HRV JSON windows under {root}: start_time median {t.median()!r} is not epoch milliseconds.")
        # JSON windows carry no offset of their own
        local = _to_local(t, None, local_tz)
        return pd.DataFrame({"local": local, "rmssd": pd.to_numeric(d["rmssd"], errors="coerce")}).dropna()

    csvs = C.find_files(data_dir, HRV_CSV_PATTERNS)
    for path in csvs:
        df = read_samsung_csv(path)
        if "rmssd" in df.columns and "start_time" in df.columns:
            off = _offset_hours(df["time_offset"], len(df)) if "time_offset" in df.columns else None
            return pd.DataFrame({"local": _to_local(df["start_time"], off, local_tz),
                                 "rmssd": pd.to_numeric(df["rmssd"], errors="coerce").reset_index(drop=True)}).dropna()
    raise C.DataFormatError(
        f"No HRV windows found under {root}. Looked for JSON files in a path containing "
        f"'{HRV_JSON_DIR_HINT}' with keys {JSON_TIME_KEYS} and {JSON_RMSSD_KEYS}, and for a CSV matching "
        f"{HRV_CSV_PATTERNS} with columns start_time and rmssd. HRV CSVs found: {[str(c) for c in csvs]}. "
        f"Run --inspect and fix the ASSUMPTION lines in samsung_health.py."
    )


# Public deposit of subject B (Zenodo): one row per night with the indicators already computed by load()
# below from the Samsung Health export (min_hr_samples=6, other arguments at their defaults).
DAILY_PATTERNS = ["daily_indicators.csv", "*daily_indicators*.csv"]


def load_daily_indicators(path, person_id: str = "B", min_hrv_windows: int = 20,
                          min_hr_samples: int = 6) -> pd.DataFrame:
    """Tidy table from the public ``daily_indicators.csv`` (columns date, resting_hr_bpm, n_hr_samples,
    rmssd_median_ms, n_hrv_windows). The file was written with min_hr_samples=6, so a larger value only
    removes nights and a smaller one cannot add any."""
    d = pd.read_csv(path)
    parts = []
    for ind, col, n_col, n_min in ((C.RESTING_HR, "resting_hr_bpm", "n_hr_samples", min_hr_samples),
                                   (C.RMSSD, "rmssd_median_ms", "n_hrv_windows", min_hrv_windows)):
        s = d[d[col].notna() & (pd.to_numeric(d[n_col], errors="coerce").fillna(0) >= n_min)]
        parts.append(pd.DataFrame({"person_id": person_id, "period": s["date"], "indicator": ind,
                                   "value": s[col], "n_samples": s[n_col]}))
    return C.finalize_tidy(pd.concat(parts, ignore_index=True))


def load(data_dir, person_id: str = "B", min_hrv_windows: int = 20, min_hr_samples: int = 10,
         hr_quantile: float = 0.05, local_tz: str = DEFAULT_TZ,
         rmssd_range=(1.0, 300.0), require_hrv: bool = False) -> pd.DataFrame:
    """min_hrv_windows: 20 windows of 30 s = 10 minutes of valid HRV in the night.

    min_hr_samples: heart-rate rows needed in the night window (23:00 to 07:00) for a resting value. With a
    cadence of about 20 min a full night has about 24 rows.

    If the folder holds no Samsung Health heart-rate table but holds the public ``daily_indicators.csv``
    of subject B, that file is read instead (``load_daily_indicators``).
    """
    if not C.find_files(data_dir, HR_PATTERNS):
        daily = C.find_files(data_dir, DAILY_PATTERNS)
        if daily:
            return load_daily_indicators(daily[0], person_id, min_hrv_windows, min_hr_samples)
    parts = []
    hr = read_hr_samples(data_dir, local_tz)
    # ASSUMPTION: the nightly resting heart rate is the 5th percentile of the heart rate recorded between
    # 23:00 and 07:00 local time (operational definition of this study, not a Samsung field).
    parts.append(nightly_resting_hr(hr, person_id, quantile=hr_quantile, min_samples=min_hr_samples))
    try:
        w = read_hrv_windows(data_dir, local_tz)
    except C.DataFormatError as exc:
        if require_hrv:
            raise
        print(f"[samsung] HRV skipped: {exc}", file=sys.stderr)
    else:
        w = w[w["rmssd"].between(*rmssd_range)].copy()
        w["period"] = C.night_period(w["local"])
        w["person_id"] = person_id
        parts.append(C.summarize_periods(w, "rmssd", C.RMSSD, "median", min_hrv_windows))
    return C.finalize_tidy(pd.concat(parts, ignore_index=True))


def inspect(data_dir) -> None:
    root = Path(data_dir)
    C.list_tree(root, limit=60)
    for p in C.find_files(root, HR_PATTERNS + HRV_CSV_PATTERNS):
        print("=" * 100)
        print(f"FILE: {p}")
        with open(p, "r", errors="replace") as fh:
            for i in range(4):
                print(f"  raw line {i + 1}: {fh.readline().rstrip()[:400]}")
        try:
            df = read_samsung_csv(p)
            print(f"  columns after stripping prefixes: {list(df.columns)}")
        except Exception as exc:
            print(f"  could not parse: {exc}")
    jsons = [p for p in sorted(root.rglob("*.json")) if HRV_JSON_DIR_HINT in str(p.relative_to(root)).lower()]
    print(f"{len(jsons)} JSON file(s) with '{HRV_JSON_DIR_HINT}' in the path")
    for jp in jsons[:2]:
        print(f"FILE: {jp}\n  first 500 chars: {jp.read_text(errors='replace')[:500]}")


def main(argv=None):
    p = C.base_parser(__doc__.splitlines()[0])
    p.add_argument("--person-id", default="B")
    p.add_argument("--local-tz", default=DEFAULT_TZ, help="IANA zone used when a row has no time_offset")
    p.add_argument("--require-hrv", action="store_true")
    a = p.parse_args(argv)
    if a.inspect:
        return inspect(a.data_dir)
    C.cli_finish(load(a.data_dir, a.person_id, local_tz=a.local_tz, require_hrv=a.require_hrv), a.out)


if __name__ == "__main__":
    main()
