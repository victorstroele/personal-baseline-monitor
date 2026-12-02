"""Sensitivity of the smallest detectable deviation and of the false alerts of LifeSnaps resting HR to the
MAD floor. Reuses the per-person E2 results and the functions of scripts/run_e2.py, no new
simulation.

People are excluded when the floor of the MAD (1 % of the baseline median) replaced the MAD in more than 20 %
of their scored periods (results/diagnostic/diag_mad_floor_person.csv, written by scripts/diagnostics.py).
Two exclusion rules: floor fraction measured with the conventional monitor (personal_w30_cusum, tau 3) and
with the calibrated monitor with AR(1) innovations (personal_w30_cusum_cal_pw, tau 3). For each, the E2
person-level detection rates (results/e2/e2_person_level.csv) and false alerts on the original series
(results/e2/e2_false_alerts_clean.csv) of the remaining people are summarised as in run_e2.py (mean with
bootstrap CI over people, 2000 resamples, seed 0), and the smallest detectable deviation is recomputed with
run_e2.min_detectable (mean detection >= 0.8, most sensitive tau with mean false alerts <= 1 per 30), together
with the magnitude where the mean detection curve crosses 0.8 (linear interpolation, scripts/e2_crossing.py).
Writes results/diagnostic/mad_floor_sensitivity_min_detectable.csv and mad_floor_sensitivity_false_alerts.csv.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from pbdata import evaluation as E  # noqa: E402
import run_e2  # noqa: E402
from e2_crossing import crossing  # noqa: E402

DS, IND, CUT = "lifesnaps", "resting_hr_bpm", 0.20


def main():
    person = pd.read_csv(ROOT / "results/e2/e2_person_level.csv")
    clean = pd.read_csv(ROOT / "results/e2/e2_false_alerts_clean.csv")
    floor = pd.read_csv(ROOT / "results/diagnostic/diag_mad_floor_person.csv")
    person = person[(person.dataset == DS) & (person.indicator == IND)]
    clean = clean[(clean.dataset == DS) & (clean.indicator == IND)]
    fl = floor[(floor.dataset == DS) & (floor.indicator == IND)]
    a = SimpleNamespace(det_target=0.8, fa_budget=1.0)
    md_all, fa_all = [], []
    rules = {"all people": None,
             "floor <= 20% (conventional monitor)": fl[fl.method == "personal_w30_cusum"],
             "floor <= 20% (calibrated + AR(1) monitor)": fl[fl.method == "personal_w30_cusum_cal_pw"]}
    for name, f in rules.items():
        keep = set(person.person_id.astype(str)) if f is None else set(f[f.frac_floor <= CUT].person.astype(str))
        p = person[person.person_id.astype(str).isin(keep)]
        c = clean[clean.person_id.astype(str).isin(keep)]
        summ = E.summarize_people(p, run_e2.KEYS + ["magnitude", "duration"], ["detection_rate"], 2000, 0)
        cs = E.summarize_people(c, run_e2.KEYS, ["fa30_clean", "fa30_clean_point"], 2000, 0)
        units = p.drop_duplicates(["dataset", "indicator", "person_id"])[["dataset", "indicator", "person_id",
                                                                         "unit_scaled_mad"]]
        md = run_e2.min_detectable(summ, cs, units, a)
        cr = []
        for key, g in summ.groupby(run_e2.KEYS + ["duration"], sort=False):
            g = g.sort_values("magnitude")
            cr.append({**dict(zip(run_e2.KEYS + ["duration"], key)),
                       "crossing_robust_sd": crossing(g.magnitude, g.detection_rate_mean, 0.8)[0]})
        md = md.merge(pd.DataFrame(cr), on=run_e2.KEYS + ["duration"], how="left")
        md["crossing_in_unit"] = md.crossing_robust_sd * md.unit_scaled_mad_median
        md.insert(0, "people", name)
        md.insert(1, "n_people", len(keep & set(c.person_id.astype(str))))
        md_all.append(md)
        cs.insert(0, "people", name)
        fa_all.append(cs)
    md = pd.concat(md_all, ignore_index=True)
    fa = pd.concat(fa_all, ignore_index=True)
    out = ROOT / "results/diagnostic"
    md.to_csv(out / "mad_floor_sensitivity_min_detectable.csv", index=False)
    fa.to_csv(out / "mad_floor_sensitivity_false_alerts.csv", index=False)
    sel = md[md.selected_for_budget & md.method.str.startswith("personal_w30_cusum") & (md.duration == 3)]
    print(sel[["people", "n_people", "method", "threshold", "fa30_clean_mean", "min_detectable_scaled_mad",
               "min_detectable_in_unit_median", "crossing_robust_sd", "crossing_in_unit"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
