"""Loader for Baigutanova et al. 2025 (Scientific Data), Figshare DOI 10.6084/m9.figshare.28509740, CC BY 4.0.

Format assumptions are tagged ``# ASSUMPTION:``; run ``--inspect`` if a release of the files differs.

Format notes, from the Figshare file list (``sensor_hrv.csv``,
``sensor_hrv_filtered.csv``, ``sleep_diary.csv``, ``survey.csv``, ``README.docx``, ``raw_data.zip``),
the data descriptor (PMC12375003: 49 adults in South Korea, four weeks, Galaxy Watch Active 2, 5-minute
segments with deviceId, ts_start, ts_end and missingness_score, epoch time in milliseconds, filtered file
uses a missingness score of 0.35, sleep diary keyed by userId and date, 09:00 to 23:00 is the window
with the most recordings because 00:00 to 09:00 are typical charging hours) and the authors' HRV code
(github.com/aitolkyn99/hrv_smartwatch, which converts epoch ms to local time as UTC + 9 h).

Indicators produced (daytime summaries, one per person per local calendar day)
* ``rmssd_median_ms``     : median RMSSD of the 5-minute segments between 09:00 and 23:00 local time.
* ``hr_low_daytime_bpm``  : low percentile (default 5th) of the 5-minute mean heart rate in the same
                            window. It is a daytime proxy, NOT a sleeping resting heart rate, hence
                            the different name.
"""
from __future__ import annotations

import sys

import pandas as pd

from . import common as C

# ASSUMPTION: file names as on Figshare (a prefix is tolerated by the leading wildcard; the raw-file
# pattern must not match the filtered file).
HRV_PATTERNS = ["sensor_hrv_filtered.csv", "*sensor_hrv_filtered*.csv"]
HRV_RAW_PATTERNS = ["sensor_hrv.csv", "*sensor_hrv.csv"]
DIARY_PATTERNS = ["sleep_diary.csv", "*sleep_diary*.csv"]
SURVEY_PATTERNS = ["survey.csv", "*survey*.csv"]
# Optional file written by the user when the diary ids are not the HRV device ids (columns userId, deviceId).
ID_MAP_PATTERNS = ["id_map.csv", "*id_map*.csv"]

# ASSUMPTION: column names of sensor_hrv_filtered.csv. deviceId, ts_start, ts_end and missingness_score
# are named in the data descriptor. The HRV columns are named there as HR and RMSSD (header case unknown,
# matching is case-insensitive). The authors' code names them bpm / mean_hr_samsung and rmssd.
COL_DEVICE = ["deviceId", "device_id", "deviceid", "userId", "user_id"]
COL_START = ["ts_start", "start", "start_ts", "ts_start_ms"]
COL_END = ["ts_end", "end", "end_ts", "ts_end_ms"]
COL_RMSSD = ["rmssd", "RMSSD"]
COL_HR = ["HR", "hr", "mean_hr_samsung", "heart_rate", "bpm"]
COL_MISSING = ["missingness_score", "missingness", "missingess_ppg"]
# ASSUMPTION: ts_start / ts_end are Unix epoch in MILLISECONDS, UTC (descriptor: epoch ms; code: UTC + 9 h).
# ASSUMPTION: participants lived in South Korea, so local time is Asia/Seoul (UTC+9, no DST).
LOCAL_TZ = "Asia/Seoul"
# ASSUMPTION: RMSSD is in milliseconds and HR in beats per minute.
# ASSUMPTION: sleep_diary.csv has one row per person per date, keyed by userId and date, and the date is the
# day the diary was filled in, so it describes the night that ended that morning.
# ASSUMPTION: userId in the diary equals deviceId in the HRV file. If not, the loader tries a mapping from
# survey.csv (a column with user ids and one with device ids) or from an `id_map.csv` written by the user,
# and fails loudly when no id overlaps.
COL_DIARY_ID = ["userId", "user_id", "deviceId", "device_id", "id"]
COL_DIARY_DATE = ["date", "day"]
COL_MAP_USER = ["userId", "user_id"]
COL_MAP_DEVICE = ["deviceId", "device_id", "deviceid"]

HR_LOW = "hr_low_daytime_bpm"
DAY_START, DAY_END = 9.0, 23.0  # window the dataset authors focus on
MAX_MISSINGNESS = 0.35  # threshold used by the authors for the filtered file


def _read_hrv(data_dir, filtered=True, max_missingness=MAX_MISSINGNESS):
    path = C.find_one(data_dir, HRV_PATTERNS if filtered else HRV_RAW_PATTERNS, "the 5-minute HRV CSV")
    df = pd.read_csv(path, low_memory=False)
    dev = C.pick_column(df, COL_DEVICE, path, "device id")
    st = C.pick_column(df, COL_START, path, "segment start")
    rm = C.pick_column(df, COL_RMSSD, path, "RMSSD")
    ts = pd.to_numeric(df[st], errors="coerce")
    med = ts.median()
    if not (1e11 < med < 1e13):
        raise C.DataFormatError(
            f"File {path}: column '{st}' has median {med!r}, which does not look like epoch MILLISECONDS "
            f"(expected about 1.6e12 to 1.8e12). Check the unit and fix the ASSUMPTION in baigutanova.py."
        )
    local = pd.to_datetime(ts, unit="ms", utc=True).dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    out = pd.DataFrame({"person_id": df[dev].astype(str), "local": local,
                        "rmssd": pd.to_numeric(df[rm], errors="coerce")})
    lower = {str(c).lower(): c for c in df.columns}
    hr = next((lower[c.lower()] for c in COL_HR if c.lower() in lower), None)
    out["hr"] = pd.to_numeric(df[hr], errors="coerce") if hr else float("nan")
    if hr is None:
        print(f"[baigutanova] no heart-rate column among {COL_HR}; '{HR_LOW}' is skipped.", file=sys.stderr)
    if not filtered and max_missingness is not None:
        mcol = next((lower[c.lower()] for c in COL_MISSING if c.lower() in lower), None)
        if mcol is None:
            print(f"[baigutanova] raw file without a missingness column among {COL_MISSING}; no filter applied.",
                  file=sys.stderr)
        else:
            # ASSUMPTION: segments are kept when missingness_score <= 0.35 (the descriptor does not say < or <=).
            out = out[pd.to_numeric(df[mcol], errors="coerce").to_numpy() <= max_missingness]
    return out.dropna(subset=["local"]), path


def load(data_dir, min_segments: int = 12, day_start: float = DAY_START, day_end: float = DAY_END,
         hr_quantile: float = 0.05, filtered: bool = True, max_missingness: float = MAX_MISSINGNESS,
         rmssd_range=(1.0, 300.0), hr_range=(25.0, 220.0)) -> pd.DataFrame:
    """min_segments: minimum number of 5-minute segments in the daytime window (12 = 1 hour)."""
    s, _ = _read_hrv(data_dir, filtered, max_missingness)
    s = s[C.in_clock_window(s["local"], day_start, day_end)].copy()
    s["period"] = s["local"].dt.date
    parts = [C.summarize_periods(s[s["rmssd"].between(*rmssd_range)], "rmssd", C.RMSSD, "median", min_segments)]
    if s["hr"].notna().any():
        parts.append(C.summarize_periods(s[s["hr"].between(*hr_range)], "hr", HR_LOW, "quantile",
                                         min_segments, q=hr_quantile))
    return C.finalize_tidy(pd.concat(parts, ignore_index=True))


def _id_map(data_dir) -> dict | None:
    """userId -> deviceId from id_map.csv (preferred) or survey.csv, when both id columns exist."""
    for pats in (ID_MAP_PATTERNS, SURVEY_PATTERNS):
        for f in C.find_files(data_dir, pats):
            d = pd.read_csv(f, low_memory=False)
            lower = {str(c).lower(): c for c in d.columns}
            u = next((lower[c.lower()] for c in COL_MAP_USER if c.lower() in lower), None)
            v = next((lower[c.lower()] for c in COL_MAP_DEVICE if c.lower() in lower), None)
            if u is not None and v is not None and u != v:
                m = d[[u, v]].dropna().astype(str)
                return dict(zip(m[u], m[v]))
    return None


def load_self_reports(data_dir, hrv_ids=None) -> pd.DataFrame:
    """Sleep diary as (person_id, period, item, value); every numeric diary column becomes an item.

    hrv_ids: person ids of the tidy HRV table. When given, the diary ids are checked against them and
    mapped through ``id_map.csv`` / ``survey.csv`` if they do not overlap.
    """
    path = C.find_one(data_dir, DIARY_PATTERNS, "the sleep diary CSV")
    d = pd.read_csv(path, low_memory=False)
    pid = C.pick_column(d, COL_DIARY_ID, path, "participant id")
    dt = C.pick_column(d, COL_DIARY_DATE, path, "diary date")
    period = pd.to_datetime(d[dt], errors="coerce").dt.date
    if period.isna().all():
        raise C.DataFormatError(f"File {path}: column '{dt}' could not be parsed as dates.")
    ids = d[pid].astype(str)
    if hrv_ids is not None:
        hrv_ids = set(map(str, hrv_ids))
        if not hrv_ids & set(ids):
            mapping = _id_map(data_dir)
            mapped = ids.map(mapping) if mapping else None
            if mapped is None or not hrv_ids & set(mapped.dropna()):
                raise C.DataFormatError(
                    f"File {path}: none of the diary ids in column '{pid}' (e.g. {list(ids.unique()[:3])}) matches "
                    f"the HRV device ids (e.g. {sorted(hrv_ids)[:3]}), and no mapping was found in survey.csv or "
                    f"id_map.csv. Write id_map.csv with columns userId,deviceId next to the data and tell the advisor."
                )
            print(f"[baigutanova] diary ids mapped to device ids through a userId/deviceId table", file=sys.stderr)
            ids = mapped
    parts = []
    for c in d.columns:
        if c in (pid, dt):
            continue
        v = pd.to_numeric(d[c], errors="coerce")
        if v.notna().sum() == 0:
            continue  # clock-time strings and free text are skipped
        t = pd.DataFrame({"person_id": ids, "period": period, "value": v}).dropna()
        t = t.groupby(["person_id", "period"], as_index=False)["value"].mean()
        t["item"] = "diary_" + str(c)
        parts.append(t)
    if not parts:
        raise C.DataFormatError(f"File {path}: no numeric diary column found. Columns: {list(d.columns)}")
    return pd.concat(parts, ignore_index=True)[C.REPORT_COLUMNS]


WEEKLY_ITEMS: tuple = ()


def load_survey(data_dir) -> pd.DataFrame:
    """One row per participant and wave, returned as is (only used for description, not by the detector)."""
    path = C.find_one(data_dir, SURVEY_PATTERNS, "the survey CSV")
    return pd.read_csv(path, low_memory=False)


def inspect(data_dir) -> None:
    C.list_tree(data_dir)
    files = []
    for pats in (HRV_PATTERNS, HRV_RAW_PATTERNS, DIARY_PATTERNS, SURVEY_PATTERNS, ID_MAP_PATTERNS):
        files += C.find_files(data_dir, pats)
    C.inspect_files(list(dict.fromkeys(files)))


def main(argv=None):
    p = C.base_parser(__doc__.splitlines()[0])
    p.add_argument("--min-segments", type=int, default=12)
    p.add_argument("--unfiltered", action="store_true", help="use sensor_hrv.csv instead of the filtered file")
    a = p.parse_args(argv)
    if a.inspect:
        return inspect(a.data_dir)
    C.cli_finish(load(a.data_dir, min_segments=a.min_segments, filtered=not a.unfiltered), a.out)


if __name__ == "__main__":
    main()
