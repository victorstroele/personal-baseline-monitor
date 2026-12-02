"""pbdata: loaders that turn each data source into the tidy per-period table used by the experiments.

Datasets are registered by name; ``load_dataset(name, data_root)`` looks in ``data_root/<name>``.
Every loader returns the columns ``person_id, period, indicator, value, n_samples`` (one row per
person, per day or night, per indicator). The loader modules are imported lazily so that
``python -m pbdata.<loader>`` runs without a runpy warning.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd

from .common import DataFormatError, REPORT_COLUMNS, RESTING_HR, RMSSD, TIDY_COLUMNS, person_series, to_wide

# name -> description of the period. The folder under --data-dir must have the same name.
DATASETS = {
    "lifesnaps": "night for HRV, calendar day for resting HR (Fitbit Sense)",
    "baigutanova": "day 09:00-23:00 (Galaxy Watch Active 2)",
    "subject_a": "night 23:00-07:00 (wristband, 1-min HR)",
    "subject_b": "night (Samsung wearables, Samsung Health export)",
}
_MODULES = {"lifesnaps": "lifesnaps", "baigutanova": "baigutanova", "subject_a": "generic_hr_csv",
            "subject_b": "samsung_health"}
HAS_SELF_REPORTS = ("lifesnaps", "baigutanova")
LONG_TERM = ("subject_a", "subject_b")
PUBLIC_COHORTS = ("lifesnaps", "baigutanova")

RMSSD_DAILY = "rmssd_daily_ms"  # LifeSnaps: Fitbit's own nightly RMSSD summary (see lifesnaps.py)
HR_LOW_DAYTIME = "hr_low_daytime_bpm"  # Baigutanova: daytime low percentile of HR (see baigutanova.py)
# Heart-rate indicators (the persistence-residual rule only applies to these).
HR_INDICATORS = (RESTING_HR, HR_LOW_DAYTIME)
INDICATOR_UNITS = {RMSSD: "ms", RMSSD_DAILY: "ms", RESTING_HR: "bpm", HR_LOW_DAYTIME: "bpm"}


def module(name: str):
    """Loader module of a registered dataset."""
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Known: {list(DATASETS)}")
    return importlib.import_module(f".{_MODULES[name]}", __name__)


def available(data_root) -> list[str]:
    """Dataset names whose folder exists (and is not empty) under data_root."""
    root = Path(data_root)
    return [n for n in DATASETS if (root / n).is_dir() and any((root / n).iterdir())]


def load_dataset(name: str, data_root, **kwargs) -> pd.DataFrame:
    return module(name).load(Path(data_root) / name, **kwargs)


def load_self_reports(name: str, data_root, **kwargs) -> pd.DataFrame:
    if name not in HAS_SELF_REPORTS:
        raise KeyError(f"Dataset '{name}' has no self-report loader. Available: {HAS_SELF_REPORTS}")
    return module(name).load_self_reports(Path(data_root) / name, **kwargs)


def weekly_items(name: str) -> tuple:
    """Self-report items collected once a week (related to the alerts of the preceding 7 periods)."""
    return tuple(getattr(module(name), "WEEKLY_ITEMS", ()))


def inspect_dataset(name: str, data_root) -> None:
    module(name).inspect(Path(data_root) / name)
