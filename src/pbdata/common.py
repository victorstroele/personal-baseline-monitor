"""Shared helpers for the pbdata loaders.

Every loader returns a *tidy* DataFrame with exactly the columns in
``TIDY_COLUMNS``: one row per person, per period (day or night), per indicator.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

TIDY_COLUMNS = ["person_id", "period", "indicator", "value", "n_samples"]
REPORT_COLUMNS = ["person_id", "period", "item", "value"]

RMSSD = "rmssd_median_ms"
RESTING_HR = "resting_hr_bpm"


class DataFormatError(RuntimeError):
    """Raised when a real file does not match the format a loader assumes."""


def find_files(root: str | Path, patterns: Sequence[str]) -> list[Path]:
    """Recursively find files under ``root`` matching any glob pattern (case-insensitive)."""
    root = Path(root)
    if not root.exists():
        raise DataFormatError(f"Data directory does not exist: {root}")
    if root.is_file():
        return [root]
    import fnmatch

    hits = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and any(fnmatch.fnmatch(p.name.lower(), pat.lower()) for pat in patterns):
            hits.append(p)
    return hits


def find_one(root: str | Path, patterns: Sequence[str], what: str) -> Path:
    hits = find_files(root, patterns)
    if not hits:
        raise DataFormatError(
            f"Could not find {what} under {root}. Expected a file matching one of {list(patterns)}. "
            f"Run the loader with --inspect to see which files are there."
        )
    if len(hits) > 1:
        print(f"[pbdata] WARNING: {len(hits)} files match {what}; using {hits[0]}", file=sys.stderr)
    return hits[0]


def require_columns(df: pd.DataFrame, columns: Iterable[str], path: str | Path) -> None:
    """Fail loudly when an expected column is missing."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise DataFormatError(
            f"File {path} is missing expected column(s) {missing}.\n"
            f"Columns found: {list(df.columns)}\n"
            f"Fix the matching '# ASSUMPTION:' in the loader (or pass the column name on the command line) "
            f"and tell the advisor which assumption was wrong."
        )


def pick_column(df: pd.DataFrame, candidates: Sequence[str], path: str | Path, what: str) -> str:
    """Return the first candidate column present (case-insensitive); fail loudly otherwise."""
    lower = {str(c).lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    raise DataFormatError(
        f"File {path}: no column found for {what}. Tried {list(candidates)}.\n"
        f"Columns found: {list(df.columns)}"
    )


def inspect_files(paths: Sequence[Path], nrows: int = 5, **read_kwargs) -> None:
    """Print path, columns and first rows of each CSV, without interpreting anything."""
    if not paths:
        print("No files found.")
        return
    with pd.option_context("display.max_columns", 200, "display.width", 250):
        for p in paths:
            print("=" * 100)
            print(f"FILE: {p}  ({p.stat().st_size / 1e6:.2f} MB)")
            try:
                head = pd.read_csv(p, nrows=nrows, **read_kwargs)
            except Exception as exc:  # inspection must never crash on one odd file
                print(f"  could not parse as CSV: {exc}")
                with open(p, "r", errors="replace") as fh:
                    for _ in range(nrows):
                        print("  " + fh.readline().rstrip())
                continue
            print(f"COLUMNS ({len(head.columns)}): {list(head.columns)}")
            print(head.to_string(index=False))


def list_tree(root: str | Path, limit: int = 200) -> None:
    root = Path(root)
    if not root.exists():
        print(f"Data directory does not exist: {root}")
        return
    files = sorted(p for p in root.rglob("*") if p.is_file())
    print(f"{len(files)} file(s) under {root}")
    for p in files[:limit]:
        print(f"  {p.relative_to(root)}  ({p.stat().st_size / 1e6:.2f} MB)")
    if len(files) > limit:
        print(f"  ... {len(files) - limit} more")


def finalize_tidy(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce types, drop non-finite values, sort, and validate the tidy schema."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=TIDY_COLUMNS)
    out = df[TIDY_COLUMNS].copy()
    out["person_id"] = out["person_id"].astype(str)
    out["period"] = pd.to_datetime(out["period"]).dt.date
    out["value"] = pd.to_numeric(out["value"], errors="coerce").astype(float)
    out["n_samples"] = pd.to_numeric(out["n_samples"], errors="coerce").fillna(0).astype(int)
    out = out[np.isfinite(out["value"])]
    out = out.sort_values(["person_id", "indicator", "period"]).reset_index(drop=True)
    validate_tidy(out)
    return out


def validate_tidy(df: pd.DataFrame) -> None:
    if list(df.columns) != TIDY_COLUMNS:
        raise DataFormatError(f"Tidy frame must have columns {TIDY_COLUMNS}, got {list(df.columns)}")
    dup = df.duplicated(["person_id", "period", "indicator"])
    if dup.any():
        raise DataFormatError(
            f"{int(dup.sum())} duplicated (person, period, indicator) rows, e.g.\n{df[dup].head()}"
        )


def summarize_periods(
    samples: pd.DataFrame,
    value_col: str,
    indicator: str,
    how: str = "median",
    min_samples: int = 1,
    q: float = 0.05,
) -> pd.DataFrame:
    """Collapse raw samples (columns person_id, period, <value_col>) into one row per person-period.

    ``how`` is 'median', 'mean' or 'quantile' (uses ``q``). Periods with fewer than
    ``min_samples`` finite samples are dropped (they are *missing*, not zero).
    """
    s = samples[["person_id", "period", value_col]].copy()
    s[value_col] = pd.to_numeric(s[value_col], errors="coerce")
    s = s.dropna(subset=[value_col])
    if s.empty:
        return pd.DataFrame(columns=TIDY_COLUMNS)
    g = s.groupby(["person_id", "period"])[value_col]
    if how == "median":
        val = g.median()
    elif how == "mean":
        val = g.mean()
    elif how == "quantile":
        val = g.quantile(q)
    else:
        raise ValueError(how)
    out = pd.DataFrame({"value": val, "n_samples": g.size()}).reset_index()
    out = out[out["n_samples"] >= min_samples]
    out["indicator"] = indicator
    return out[TIDY_COLUMNS]


def night_period(local_ts: pd.Series, shift_hours: int = 6) -> pd.Series:
    """Date of the morning a night belongs to: samples from 18:00 on count for the next date."""
    return (local_ts + pd.Timedelta(hours=shift_hours)).dt.date


def in_clock_window(local_ts: pd.Series, start_hour: float, end_hour: float) -> pd.Series:
    """Boolean mask for local clock time in [start, end); supports windows crossing midnight."""
    h = local_ts.dt.hour + local_ts.dt.minute / 60.0
    if start_hour <= end_hour:
        return (h >= start_hour) & (h < end_hour)
    return (h >= start_hour) | (h < end_hour)


def to_wide(tidy: pd.DataFrame, indicator: str) -> pd.DataFrame:
    """Pivot one indicator to a (period x person) table on a *complete daily calendar*.

    Missing periods are NaN, which is what the detector expects for absent data.
    """
    sub = tidy[tidy["indicator"] == indicator]
    if sub.empty:
        return pd.DataFrame()
    wide = sub.pivot(index="period", columns="person_id", values="value")
    idx = pd.date_range(min(wide.index), max(wide.index), freq="D").date
    return wide.reindex(idx)


def person_series(tidy: pd.DataFrame, indicator: str, min_periods: int = 1) -> dict[str, pd.Series]:
    """Dict person -> Series on that person's own complete daily calendar (NaN = missing)."""
    out = {}
    sub = tidy[tidy["indicator"] == indicator]
    for pid, g in sub.groupby("person_id"):
        s = g.set_index("period")["value"].sort_index()
        if s.notna().sum() < min_periods:
            continue
        idx = pd.date_range(s.index.min(), s.index.max(), freq="D").date
        out[str(pid)] = s.reindex(idx)
    return out


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data-dir", required=True, help="Folder with the downloaded files of this dataset")
    p.add_argument("--inspect", action="store_true",
                   help="Only print the files found, their columns and first rows. Loads nothing else.")
    p.add_argument("--out", default=None, help="Optional path to save the tidy table as CSV")
    return p


def cli_finish(tidy: pd.DataFrame, out: str | None) -> None:
    print(f"{len(tidy)} rows, {tidy['person_id'].nunique()} person(s)")
    if len(tidy):
        print(tidy.groupby("indicator").agg(persons=("person_id", "nunique"), periods=("value", "size"),
                                            first=("period", "min"), last=("period", "max")).to_string())
        print(tidy.head(10).to_string(index=False))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        tidy.to_csv(out, index=False)
        print(f"saved {out}")
