"""E7 follow-up: camera RMSSD error split by frame-timestamp regularity.

Reads the existing E7 outputs (per_recording.csv and timestamp_diagnostics.csv)
and writes rmssd_error_by_timestamp_regularity.csv next to them. A recording is
"irregular" when more than 1% of its frame-to-frame steps are shorter than 20 ms
(short_step_frac > 0.01), the same criterion reported in results/e7_welltory/README.md.

Usage: python3 -I scripts/e7_timestamp_split.py --results results/e7_welltory
"""
import argparse
import os

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/e7_welltory")
    args = ap.parse_args()

    per = pd.read_csv(os.path.join(args.results, "per_recording.csv"))
    ts = pd.read_csv(os.path.join(args.results, "timestamp_diagnostics.csv"))
    ts = ts[["recording", "short_step_frac"]]
    ts["timestamps"] = ts["short_step_frac"].gt(0.01).map({True: "irregular", False: "regular"})

    rows = []
    for variant in sorted(per["variant"].unique()):
        sub = per[(per["variant"] == variant) & (per["duration"].astype(str) == "full")]
        sub = sub.merge(ts, on="recording", how="left")
        for subset, frame in (("all", sub), ("gate_pass", sub[sub["gate_pass"]])):
            for group, g in frame.groupby("timestamps"):
                err = g["err_nominal_rmssd"]
                rows.append({
                    "variant": variant, "subset": subset, "timestamps": group,
                    "n_recordings": int(err.size),
                    "mean_error_ms": round(float(err.mean()), 2),
                    "median_error_ms": round(float(err.median()), 2),
                    "mae_ms": round(float(err.abs().mean()), 2),
                    "n_error_above_20ms": int((err > 20).sum()),
                    "recordings": " ".join(g["recording"]),
                })
    out = os.path.join(args.results, "rmssd_error_by_timestamp_regularity.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).drop(columns="recordings").to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
