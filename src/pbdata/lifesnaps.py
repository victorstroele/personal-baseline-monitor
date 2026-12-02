"""Loader for the LifeSnaps CSV release (Zenodo, DOI 10.5281/zenodo.6826682, CC BY 4.0).

Format assumptions are tagged ``# ASSUMPTION:``. If a release of the files differs, check it with
``python -m pbdata.lifesnaps --data-dir ... --inspect``.

Format notes: the Zenodo record lists one archive
``rais_anonymized.zip`` with the folders ``csv_rais_anonymized`` (files
``daily_fitbit_sema_df_unprocessed.csv`` and ``hourly_fitbit_sema_df_unprocessed.csv``),
``scored_surveys`` and ``mongo_rais_anonymized`` (``fitbit.bson``, ``sema``, ``surveys``). The
notebooks of the authors' EDA repository (github.com/Datalab-AUTH/LifeSnaps-EDA) build the daily CSV
with the columns ``id``, ``date``, ``rmssd`` and ``nremhr`` (type "Daily Heart Rate Variability
Summary"), ``resting_hr`` (type "resting_heart_rate", zeros removed) and one 0/1 column per SEMA mood,
and write it with ``to_csv`` keeping the index. The hourly CSV has no HRV ("not applicable at hourly
granularity"). The 5-minute HRV (44 users in the data descriptor) is therefore only in the MongoDB
dump. ``python -m pbdata.lifesnaps_bson`` exports it to ``lifesnaps_hrv_details.csv``.

Indicators produced
-------------------
* ``resting_hr_bpm``   : Fitbit daily resting heart rate (daily CSV), one value per calendar day.
* ``rmssd_daily_ms``   : Fitbit's own nightly RMSSD summary from the daily CSV. It is NOT a median of
                         5-minute windows, so it gets a different name on purpose.
* ``rmssd_median_ms``  : median of the 5-minute RMSSD windows of the night, only when the exported
                         5-minute HRV file is present (see ``HRV_DETAIL_PATTERNS``).
"""
from __future__ import annotations

import sys

import pandas as pd

from . import common as C

# ASSUMPTION: the daily / hourly CSVs keep the names listed on Zenodo (a prefix such as a folder name
# or "synthetic_" in test fixtures is tolerated by the leading wildcard).
DAILY_PATTERNS = ["daily_fitbit_sema_df_unprocessed.csv", "*daily_fitbit_sema*.csv"]
HOURLY_PATTERNS = ["hourly_fitbit_sema_df_unprocessed.csv", "*hourly_fitbit_sema*.csv"]
# ASSUMPTION: the 5-minute HRV ("Heart Rate Variability Details") is NOT in the CSV release. The user
# exports it from mongo_rais_anonymized/fitbit.bson with `python -m pbdata.lifesnaps_bson`, which writes
# `lifesnaps_hrv_details.csv` with columns id, timestamp, rmssd, coverage, low_frequency, high_frequency.
HRV_DETAIL_PATTERNS = ["*hrv_details*.csv", "*heart_rate_variability_details*.csv"]
# ASSUMPTION: the scored S-STAI is `scored_surveys/stai.csv` (EDA notebook: `users_stai.to_csv("data/surveys/stai.csv")`).
STAI_PATTERNS = ["stai.csv", "*stai*.csv"]

# ASSUMPTION: column names in the daily CSV (EDA notebook): id, date, rmssd, nremhr, resting_hr.
COL_ID = ["id", "user_id", "participant_id"]
COL_DATE = ["date"]
COL_RESTING_HR = ["resting_hr", "restingHeartRate", "resting_heart_rate"]
COL_DAILY_RMSSD = ["rmssd", "daily_rmssd"]
# ASSUMPTION: SEMA moods are one 0/1 column per mood in the daily CSV (EDA notebook: pd.get_dummies of
# data.MOOD after mapping SADNESS->SAD and JOY->HAPPY, then max per id and date).
MOOD_COLUMNS = ["ALERT", "HAPPY", "NEUTRAL", "RESTED/RELAXED", "SAD", "TENSE/ANXIOUS", "TIRED"]
# ASSUMPTION: 5-minute HRV columns follow the Fitbit export (timestamp, rmssd, coverage, low_frequency,
# high_frequency). The data descriptor states that LifeSnaps timestamps are stored in local time, so
# they are read as naive local wall-clock time.
COL_HRV_TS = ["timestamp", "dateTime", "datetime"]
COL_HRV_RMSSD = ["rmssd"]
COL_HRV_COVERAGE = ["coverage"]
# ASSUMPTION: scored S-STAI columns (EDA notebook): user_id, type, submitdate, stai_stress, stai_stress_category.
COL_STAI_ID = ["user_id", "id"]
COL_STAI_DATE = ["submitdate", "submit_date", "date"]
COL_STAI_SCORE = ["stai_stress", "stai", "stai_score", "score"]

RMSSD_DAILY = "rmssd_daily_ms"


def _read_daily(data_dir):
    path = C.find_one(data_dir, DAILY_PATTERNS, "the LifeSnaps daily CSV")
    df = pd.read_csv(path, low_memory=False)
    pid = C.pick_column(df, COL_ID, path, "participant id")
    date = C.pick_column(df, COL_DATE, path, "date")
    # ASSUMPTION: `date` in the daily CSV is a local calendar date (YYYY-MM-DD). For the HRV summary and
    # the resting heart rate, Fitbit assigns the night to the date of waking up.
    df["_period"] = pd.to_datetime(df[date], errors="coerce").dt.date
    if df["_period"].isna().all():
        raise C.DataFormatError(f"File {path}: column '{date}' could not be parsed as dates.")
    df["_pid"] = df[pid].astype(str)
    return df.dropna(subset=["_period"]), path


def read_hrv_details(data_dir, min_coverage: float = 0.0, rmssd_range=(1.0, 300.0)) -> pd.DataFrame | None:
    """5-minute HRV windows as columns person_id, local, rmssd. None when no exported file exists."""
    detail_files = C.find_files(data_dir, HRV_DETAIL_PATTERNS)
    if not detail_files:
        return None
    frames = []
    for f in detail_files:
        d = pd.read_csv(f, low_memory=False)
        pid = C.pick_column(d, COL_ID, f, "participant id")
        ts = C.pick_column(d, COL_HRV_TS, f, "timestamp")
        rm = C.pick_column(d, COL_HRV_RMSSD, f, "rmssd")
        local = pd.to_datetime(d[ts], errors="coerce")
        if local.isna().mean() > 0.05:
            raise C.DataFormatError(f"File {f}: column '{ts}' could not be parsed as timestamps; first "
                                    f"values {list(d[ts].head(3))}")
        if getattr(local.dt, "tz", None) is not None:
            # ASSUMPTION: a timestamp written with an offset is converted to the wall-clock time of that offset.
            local = local.dt.tz_localize(None)
        s = pd.DataFrame({"person_id": d[pid].astype(str), "local": local,
                          "rmssd": pd.to_numeric(d[rm], errors="coerce")})
        if min_coverage > 0:
            cov = C.pick_column(d, COL_HRV_COVERAGE, f, "coverage")
            s = s[pd.to_numeric(d[cov], errors="coerce") >= min_coverage]
        frames.append(s.dropna())
    s = pd.concat(frames, ignore_index=True)
    return s[s["rmssd"].between(*rmssd_range)]


def load(data_dir, min_hrv_windows: int = 12, min_coverage: float = 0.0,
         rmssd_range=(1.0, 300.0), hr_range=(25.0, 150.0)) -> pd.DataFrame:
    """Return the tidy table for LifeSnaps.

    min_hrv_windows: minimum number of 5-minute windows in a night for ``rmssd_median_ms``
    (12 windows = 1 hour of valid HRV). min_coverage: minimum Fitbit ``coverage`` of a window (0 = no filter).
    """
    df, path = _read_daily(data_dir)
    parts = []

    col = C.pick_column(df, COL_RESTING_HR, path, "resting heart rate")
    # ASSUMPTION: resting heart rate is in bpm; values outside hr_range (including the zeros Fitbit
    # writes for missing days) are treated as missing.
    t = pd.DataFrame({"person_id": df["_pid"], "period": df["_period"],
                      "value": pd.to_numeric(df[col], errors="coerce")})
    t = t[t["value"].between(*hr_range)]
    t = t.groupby(["person_id", "period"], as_index=False)["value"].median()
    t["indicator"], t["n_samples"] = C.RESTING_HR, 1
    parts.append(t)

    col = C.pick_column(df, COL_DAILY_RMSSD, path, "daily RMSSD")
    # ASSUMPTION: daily `rmssd` is Fitbit's nightly RMSSD of the main sleep, in milliseconds; 0 means missing.
    t = pd.DataFrame({"person_id": df["_pid"], "period": df["_period"],
                      "value": pd.to_numeric(df[col], errors="coerce")})
    t = t[t["value"].between(*rmssd_range)]
    t = t.groupby(["person_id", "period"], as_index=False)["value"].median()
    t["indicator"], t["n_samples"] = RMSSD_DAILY, 1
    parts.append(t)

    s = read_hrv_details(data_dir, min_coverage, rmssd_range)
    if s is not None:
        # ASSUMPTION: Fitbit computes 5-minute HRV only during the main sleep, so every window is nocturnal
        # and a night is labelled with the date of the morning (windows from 18:00 on count for the next date).
        s["period"] = C.night_period(s["local"])
        parts.append(C.summarize_periods(s, "rmssd", C.RMSSD, "median", min_hrv_windows))
    else:
        print("[lifesnaps] no 5-minute HRV file found (patterns "
              f"{HRV_DETAIL_PATTERNS}); only '{RMSSD_DAILY}' from the daily CSV is produced. "
              "Export it with `python -m pbdata.lifesnaps_bson`.", file=sys.stderr)

    return C.finalize_tidy(pd.concat(parts, ignore_index=True))


def load_self_reports(data_dir) -> pd.DataFrame:
    """Self-reports as (person_id, period, item, value): SEMA moods (daily CSV) and S-STAI if found."""
    df, path = _read_daily(data_dir)
    parts = []
    lower = {str(c).lower(): c for c in df.columns}
    found = [lower[m.lower()] for m in MOOD_COLUMNS if m.lower() in lower]
    if not found:
        print(f"[lifesnaps] none of the mood columns {MOOD_COLUMNS} found in {path}", file=sys.stderr)
    for c in found:
        v = pd.to_numeric(df[c], errors="coerce")
        t = pd.DataFrame({"person_id": df["_pid"], "period": df["_period"], "value": v}).dropna()
        # duplicated (id, date) rows: keep the fraction of rows reporting that mood (0/1 when unique)
        t = t.groupby(["person_id", "period"], as_index=False)["value"].mean()
        t["item"] = "mood_" + str(c).lower().replace("/", "_")
        parts.append(t)
    stai = C.find_files(data_dir, STAI_PATTERNS)
    if stai:
        f = stai[0]
        d = pd.read_csv(f, low_memory=False)
        pid = C.pick_column(d, COL_STAI_ID, f, "participant id")
        dt = C.pick_column(d, COL_STAI_DATE, f, "submission date")
        sc = C.pick_column(d, COL_STAI_SCORE, f, "S-STAI score")
        # ASSUMPTION: the S-STAI score column is numeric (total score 20 to 80), higher = more state anxiety.
        t = pd.DataFrame({"person_id": d[pid].astype(str),
                          "period": pd.to_datetime(d[dt], errors="coerce").dt.date,
                          "value": pd.to_numeric(d[sc], errors="coerce")}).dropna()
        t = t.groupby(["person_id", "period"], as_index=False)["value"].mean()
        t["item"] = "stai_state"
        parts.append(t)
    else:
        print(f"[lifesnaps] no S-STAI file found (patterns {STAI_PATTERNS})", file=sys.stderr)
    if not parts:
        return pd.DataFrame(columns=C.REPORT_COLUMNS)
    return pd.concat(parts, ignore_index=True)[C.REPORT_COLUMNS]


# Items reported once a week; E5 relates them to the alerts of the preceding 7 periods.
WEEKLY_ITEMS = ("stai_state",)


def inspect(data_dir) -> None:
    C.list_tree(data_dir)
    files = []
    for pats in (DAILY_PATTERNS, HOURLY_PATTERNS, HRV_DETAIL_PATTERNS, STAI_PATTERNS):
        files += C.find_files(data_dir, pats)
    C.inspect_files(list(dict.fromkeys(files)))


def main(argv=None):
    p = C.base_parser(__doc__.splitlines()[0])
    p.add_argument("--min-hrv-windows", type=int, default=12)
    p.add_argument("--min-coverage", type=float, default=0.0)
    a = p.parse_args(argv)
    if a.inspect:
        return inspect(a.data_dir)
    C.cli_finish(load(a.data_dir, min_hrv_windows=a.min_hrv_windows, min_coverage=a.min_coverage), a.out)


if __name__ == "__main__":
    main()
