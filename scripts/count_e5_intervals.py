"""Count, in results/e5/e5_summary.csv, the 95 % bootstrap intervals that exclude zero, by dataset.

For each statistic (rho_z = Spearman of the item with signed z, rho_abs_z = with |z|, std_diff_alerted =
standardised difference between alerted and non-alerted periods) and dataset: number of intervals, number
excluding zero, the number expected by chance (5 %), and the same counts restricted to intervals computed
over at least --min-people people (intervals with fewer people, such as the weekly S-STAI with 4 people,
are not interpretable). Also by indicator. Writes results/e5/e5_interval_counts.csv.
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--summary", default="results/e5/e5_summary.csv")
    p.add_argument("--out", default="results/e5/e5_interval_counts.csv")
    p.add_argument("--min-people", type=int, default=10)
    a = p.parse_args()
    d = pd.read_csv(a.summary)
    rows = []
    for stat in ("rho_z", "rho_abs_z", "std_diff_alerted"):
        lo, hi, n = d[f"{stat}_ci_low"], d[f"{stat}_ci_high"], d[f"n_people_{stat}"]
        has = lo.notna() & hi.notna()
        excl = has & ((lo > 0) | (hi < 0))
        for scope, sel in (("all", has), (f"n_people >= {a.min_people}", has & (n >= a.min_people))):
            groups = ([(("all", "all"), d)] + [((k, "all"), g) for k, g in d.groupby("dataset")]
                      + [((k[0], k[1]), g) for k, g in d.groupby(["dataset", "indicator"])])
            for (ds, ind), g in groups:
                idx = g.index
                n_int = int(sel[idx].sum())
                n_ex = int((excl & sel)[idx].sum())
                rows.append(dict(statistic=stat, scope=scope, dataset=ds, indicator=ind, n_intervals=n_int,
                                 n_excluding_zero=n_ex, expected_by_chance=0.05 * n_int,
                                 items_excluding_zero="; ".join(
                                     f"{r['indicator']}/{r['item']}/{r['pairing']} ({r[f'{stat}_mean']:.2f}, n={int(r[f'n_people_{stat}'])})"
                                     for _, r in d.loc[idx][(excl & sel)[idx]].iterrows())))
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(out[["statistic", "scope", "dataset", "indicator", "n_intervals", "n_excluding_zero"]].to_string(index=False))


if __name__ == "__main__":
    main()
