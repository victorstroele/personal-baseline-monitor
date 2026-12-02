"""Loader for a simple heart-rate CSV with ``date, time, heartRate`` columns (subject A, wristband).

Format assumptions are tagged ``# ASSUMPTION:``; run ``--inspect`` if a file differs.

Indicator produced: ``resting_hr_bpm`` = low percentile (default 5th) of the heart rate recorded
during the night window (default 23:00 to 07:00 local time). The night is labelled with the date
of the morning.
"""
from __future__ import annotations

import pandas as pd

from . import common as C

# ASSUMPTION: any *.csv in the folder is a heart-rate file with the same three columns; several
# files are concatenated.
FILE_PATTERNS = ["*.csv"]
# ASSUMPTION: column names (matched case-insensitively).
COL_DATE = ["date", "data"]
COL_TIME = ["time", "hora"]
COL_HR = ["heartRate", "heart_rate", "hr", "bpm"]
# ASSUMPTION: date + time are LOCAL wall-clock time of the wearer (no time zone conversion needed),
# date is ISO (YYYY-MM-DD) unless --dayfirst is passed, and heartRate is in beats per minute.

# ASSUMPTION: the nightly resting heart rate is the 5th percentile of the heart rate recorded between 23:00
# and 07:00 local time, labelled with the date of the morning (operational definition of this study).
NIGHT_START, NIGHT_END = 23.0, 7.0


def read_samples(data_dir, dayfirst: bool = False, sep: str | None = None) -> pd.DataFrame:
    files = C.find_files(data_dir, FILE_PATTERNS)
    if not files:
        raise C.DataFormatError(f"No CSV file found under {data_dir}")
    frames = []
    for f in files:
        # ASSUMPTION: separator is a comma; sep=None lets pandas sniff ';' or tab if that is wrong.
        df = pd.read_csv(f, sep=sep, engine="python")
        d = C.pick_column(df, COL_DATE, f, "date")
        t = C.pick_column(df, COL_TIME, f, "time")
        h = C.pick_column(df, COL_HR, f, "heart rate")
        local = pd.to_datetime(df[d].astype(str) + " " + df[t].astype(str), errors="coerce", dayfirst=dayfirst)
        bad = float(local.isna().mean())
        if bad > 0.05:
            raise C.DataFormatError(
                f"File {f}: {bad:.0%} of the date+time values could not be parsed "
                f"(first raw values: {list((df[d].astype(str) + ' ' + df[t].astype(str)).head(3))}). "
                f"Try --dayfirst or fix the ASSUMPTION about the date format."
            )
        frames.append(pd.DataFrame({"local": local, "hr": pd.to_numeric(df[h], errors="coerce")}).dropna())
    return pd.concat(frames, ignore_index=True).drop_duplicates("local").sort_values("local")


def nightly_resting_hr(samples: pd.DataFrame, person_id: str, night_start: float = NIGHT_START,
                       night_end: float = NIGHT_END, quantile: float = 0.05, min_samples: int = 10,
                       hr_range=(25.0, 220.0)) -> pd.DataFrame:
    """samples: columns local (naive local datetime), hr (bpm)."""
    s = samples[samples["hr"].between(*hr_range)]
    s = s[C.in_clock_window(s["local"], night_start, night_end)].copy()
    s["period"] = C.night_period(s["local"])
    s["person_id"] = person_id
    return C.summarize_periods(s, "hr", C.RESTING_HR, "quantile", min_samples, q=quantile)


def load(data_dir, person_id: str = "A", dayfirst: bool = False, **kw) -> pd.DataFrame:
    return C.finalize_tidy(nightly_resting_hr(read_samples(data_dir, dayfirst), person_id, **kw))


def inspect(data_dir) -> None:
    C.list_tree(data_dir)
    C.inspect_files(C.find_files(data_dir, FILE_PATTERNS)[:5], sep=None, engine="python")


def main(argv=None):
    p = C.base_parser(__doc__.splitlines()[0])
    p.add_argument("--person-id", default="A")
    p.add_argument("--dayfirst", action="store_true", help="dates are DD/MM/YYYY")
    p.add_argument("--min-samples", type=int, default=10)
    a = p.parse_args(argv)
    if a.inspect:
        return inspect(a.data_dir)
    C.cli_finish(load(a.data_dir, a.person_id, a.dayfirst, min_samples=a.min_samples), a.out)


if __name__ == "__main__":
    main()
