#!/usr/bin/env python3
"""Coverage of every dataset: valid periods per person and indicator, dates, longest gap, counts >= 14/30/60.

Outputs (in --out-dir): coverage_per_person.csv, coverage_summary.csv, README.md and, with --save-tidy,
tidy_<dataset>.csv (day-level tables: do not publish them for data you are not allowed to share).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pbdata import runner  # noqa: E402

SCRIPT = Path(__file__).name


def person_coverage(tidy: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (pid, ind), g in tidy.groupby(["person_id", "indicator"]):
        d = pd.to_datetime(pd.Series(sorted(g["period"].unique())))
        gaps = d.diff().dt.days.dropna() - 1
        span = int((d.iloc[-1] - d.iloc[0]).days) + 1
        rows.append({
            "person_id": pid, "indicator": ind, "n_valid_periods": len(d),
            "first_date": d.iloc[0].date().isoformat(), "last_date": d.iloc[-1].date().isoformat(),
            "span_days": span, "coverage_fraction": len(d) / span,
            "longest_gap_days": int(gaps.max()) if len(gaps) else 0,
            "n_gaps": int((gaps > 0).sum()) if len(gaps) else 0,
            "median_samples_per_period": float(g["n_samples"].median()),
        })
    return pd.DataFrame(rows)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    p = runner.base_parser(__doc__.splitlines()[0])
    p.add_argument("--thresholds", type=int, nargs="+", default=[14, 30, 60])
    p.add_argument("--save-tidy", action="store_true", help="also save the tidy table of each dataset")
    a = p.parse_args(argv)
    ctx = runner.start_run(SCRIPT, argv, a)
    tidy = runner.load_all(ctx)

    per, summ = [], []
    outputs = {}
    for ds, t in tidy.items():
        if t.empty:
            ctx.warn(f"{ds}: the loader returned no valid period")
            continue
        c = person_coverage(t)
        c.insert(0, "dataset", ds)
        per.append(c)
        for ind, g in c.groupby("indicator"):
            row = {"dataset": ds, "indicator": ind, "n_people": len(g),
                   "total_valid_periods": int(g["n_valid_periods"].sum()),
                   "median_valid_periods": float(g["n_valid_periods"].median()),
                   "q1_valid_periods": float(g["n_valid_periods"].quantile(0.25)),
                   "q3_valid_periods": float(g["n_valid_periods"].quantile(0.75)),
                   "max_valid_periods": int(g["n_valid_periods"].max()),
                   "median_longest_gap_days": float(g["longest_gap_days"].median()),
                   "first_date": g["first_date"].min(), "last_date": g["last_date"].max()}
            for th in a.thresholds:
                row[f"n_people_ge_{th}"] = int((g["n_valid_periods"] >= th).sum())
            summ.append(row)
        if a.save_tidy:
            outputs[runner.save_csv(ctx, t, f"tidy_{ds}.csv")] = f"tidy per-period table of {ds}"
    per = pd.concat(per, ignore_index=True) if per else pd.DataFrame()
    summ = pd.DataFrame(summ)
    outputs = {runner.save_csv(ctx, per, "coverage_per_person.csv"):
               "one row per dataset, person and indicator: valid periods, first and last date, span, "
               "coverage fraction, longest gap (days without a valid period), number of gaps",
               runner.save_csv(ctx, summ, "coverage_summary.csv"):
               "one row per dataset and indicator: people, valid periods (median, quartiles) and people with at "
               "least " + ", ".join(map(str, a.thresholds)) + " valid periods", **outputs}
    print(summ.to_string(index=False) if len(summ) else "no data")
    runner.write_readme(ctx, "Coverage of the longitudinal datasets",
                        "Counts of valid periods (days or nights with a summary value) per person and indicator, "
                        "computed from the tidy tables returned by the pbdata loaders. No detector is involved.",
                        outputs)
    return summ


if __name__ == "__main__":
    main()
