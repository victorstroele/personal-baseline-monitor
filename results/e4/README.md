# E4: stability of the alert rate and adaptation to regime changes

Part 1 uses the ORIGINAL series of subjects A and B. Every baseline form runs on each person-indicator
series and the alerts (point deviations or detected regime changes) are counted per calendar month as
alerts per 30 operating periods (pbdetect.metrics.alert_rate_per_block). The regime changes detected on the
original series are listed with their dates. Part 2 adds a SIMULATED sustained step or a linear ramp
(--ramp-length periods) to the original series at seeded random positions after --step-history valid
periods, with --horizon periods left after it, for each magnitude (robust SD units, 1.4826 * MAD of the
whole series) and both signs. For each run it records whether and when the baseline re-anchored (first
regime change at or after the step), the delay to the first alert, and the alert rate before the step,
in the first 30 periods after it and in the rest of the horizon (minus the same window of the original
series). Part 3 adds SIMULATED point episodes of 1, 3 and 7 periods and counts how often each regime test
declared a regime change during an episode or in the --guard periods after it (a point deviation mistaken
for a change of regime). Methods: personal-baseline detector with windows 14, 30, 60 and regime test none,
cusum or page_hinkley (other parameters at their defaults), fixed baseline (first 30 valid periods),
cumulative baseline and, for heart rate, the persistence residual rule (delta 15 bpm). With one person per
dataset, the confidence intervals are bootstrap intervals over repetitions (positions x seeds), not over
people.

## Command

```
python3 scripts/run_e4.py --data-dir <DATA_DIR> --out-dir results/e4 --loader-args '{"subject_b": {"min_hr_samples": 6}}'
```

Run started 2026-12-02 13:23:25 UTC, finished 2026-12-02 14:14:03 UTC.

## Inputs

Data root: `<DATA_DIR>`

- `subject_a`: 1 file(s), 10.9 MB in `<DATA_DIR>/subject_a`, loader arguments {}
  - `dataset.csv` (10918998 bytes, modified 2026-12-02 12:38 UTC)
- `subject_b`: 6007 file(s), 75.7 MB in `<DATA_DIR>/subject_b`, loader arguments {"min_hr_samples": 6}
  - `samsunghealth_stroele_20261202085906/com.samsung.health.hrv.20261202085906.csv` (1542948 bytes, modified 2026-12-02 09:02 UTC)
  - `samsunghealth_stroele_20261202085906/com.samsung.shealth.sleep.20261202085906.csv` (776731 bytes, modified 2026-12-02 09:01 UTC)
  - `samsunghealth_stroele_20261202085906/com.samsung.shealth.stress.20261202085906.csv` (17093 bytes, modified 2026-12-02 09:00 UTC)
  - `samsunghealth_stroele_20261202085906/com.samsung.shealth.tracker.heart_rate.20261202085906.csv` (17386686 bytes, modified 2026-12-02 09:01 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/00007c85-75df-48e1-8198-eb08f8e065b9.binning_data.json` (10460 bytes, modified 2026-12-02 09:00 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/00073b86-11d7-4a18-a873-b6709213d321.binning_data.json` (10471 bytes, modified 2026-12-02 09:00 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/0017b9f7-81b7-4b58-8fed-d5c558bd3daf.binning_data.json` (10587 bytes, modified 2026-12-02 09:00 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/00285e52-9d88-4b5a-b393-4095430f5845.binning_data.json` (10478 bytes, modified 2026-12-02 09:01 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/0030f83c-5e08-4360-a7ca-3898c04be847.binning_data.json` (5380 bytes, modified 2026-12-02 09:01 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/0038b3bc-6cf9-4602-bc68-3b93ae429e59.binning_data.json` (10505 bytes, modified 2026-12-02 09:01 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/003a28b6-cbd9-4d91-866f-155da834133e.binning_data.json` (10459 bytes, modified 2026-12-02 09:01 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/00441e9f-03b7-4df1-9e8f-e1ec29e10f5a.binning_data.json` (10553 bytes, modified 2026-12-02 09:00 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/00475bae-dc31-4988-a08b-9e1fb5febf75.binning_data.json` (10265 bytes, modified 2026-12-02 09:00 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/004c61d7-acf0-4b4f-9657-d9b598c6a59e.binning_data.json` (8530 bytes, modified 2026-12-02 09:00 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/004d36b8-a88c-41d1-ae44-ff0b663f5acd.binning_data.json` (10564 bytes, modified 2026-12-02 09:01 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/004f2087-79c4-4bcf-90f8-52faf45c0e9a.binning_data.json` (10498 bytes, modified 2026-12-02 09:00 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/0054e4e8-859a-4276-a96d-354258b4eccf.binning_data.json` (10459 bytes, modified 2026-12-02 09:00 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/005952f9-473f-4562-8f66-636b3438ad4a.binning_data.json` (265 bytes, modified 2026-12-02 09:01 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/00603d1a-7320-4f94-9d46-bac23e2658cf.binning_data.json` (2828 bytes, modified 2026-12-02 09:01 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/0062c311-5185-4da8-89b2-e1e842d12a6b.binning_data.json` (4572 bytes, modified 2026-12-02 09:01 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/0065660c-a764-4136-9ce8-a216557ce75c.binning_data.json` (6240 bytes, modified 2026-12-02 09:00 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/00753655-e8fb-4355-9228-4e09127c180f.binning_data.json` (1147 bytes, modified 2026-12-02 09:00 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/00797b1b-69b3-4c65-89f6-9ab847f9947d.binning_data.json` (10446 bytes, modified 2026-12-02 09:00 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/007ceb74-53e9-44d5-b620-e75f48024b2f.binning_data.json` (10588 bytes, modified 2026-12-02 09:01 UTC)
  - `samsunghealth_stroele_20261202085906/jsons/com.samsung.health.hrv/0/008c3e89-e9a6-4080-add6-0f6c2e50e1ec.binning_data.json` (10549 bytes, modified 2026-12-02 09:01 UTC)
  - ... 5982 more file(s)

## Parameters

```json
{
  "data_dir": "<DATA_DIR>",
  "out_dir": "results/e4",
  "seeds": [
    0,
    1,
    2,
    3,
    4
  ],
  "datasets": [
    "subject_a",
    "subject_b"
  ],
  "indicators": null,
  "min_periods": 14,
  "n_boot": 2000,
  "loader_args": "{\"subject_b\": {\"min_hr_samples\": 6}}",
  "no_figures": false,
  "windows": [
    14,
    30,
    60
  ],
  "regimes": [
    null,
    "cusum",
    "page_hinkley"
  ],
  "tau": 3.0,
  "n_min": 7,
  "fixed_ref": 30,
  "delta": 15.0,
  "magnitudes": [
    1.0,
    2.0,
    3.0,
    4.0
  ],
  "ramp_length": 30,
  "n_positions": 10,
  "step_history": 60,
  "horizon": 90,
  "point_durations": [
    1,
    3,
    7
  ],
  "point_magnitudes": [
    3.0,
    4.0,
    6.0
  ],
  "guard": 7,
  "min_month_periods": 10,
  "skip_simulation": false
}
```

## Environment

Python 3.13.18, numpy 2.5.3, pandas 3.0.5, matplotlib 3.11.2, platform Linux x86_64.

## Outputs

- `e4_monthly_alerts.csv`: alerts per 30 operating periods per calendar month, method and person-indicator series (original series)
- `e4_monthly_summary.csv`: per method: months with at least 10 operating periods, mean, median, quartiles, max, SD and CV of the monthly rate, fraction of months above 1 alert per 30 periods
- `e4_change_points.csv`: regime changes detected on the original series (date of detection and estimated start). Not included in the public repository (dated events of the individual series of subjects A and B); the command above regenerates it
- `e4_steps.csv`: one row per simulated step or ramp and method
- `e4_steps_summary.csv`: mean over repetitions (both signs, positions, seeds) with 95% bootstrap CI over repetitions
- `e4_point_vs_regime.csv`: per seed: detection of simulated point episodes and fraction of episodes that triggered a regime change
- `e4_point_vs_regime_summary.csv`: mean over seeds with bootstrap CI
- `e4_monthly_subject_a_resting_hr_bpm.png`: monthly alert rate of the main baseline forms on the original series, subject_a / resting_hr_bpm
- `e4_monthly_box_subject_a_resting_hr_bpm.png`: boxplots of the monthly alert rate per baseline form (one point per month), subject_a / resting_hr_bpm
- `e4_monthly_subject_b_resting_hr_bpm.png`: monthly alert rate of the main baseline forms on the original series, subject_b / resting_hr_bpm
- `e4_monthly_box_subject_b_resting_hr_bpm.png`: boxplots of the monthly alert rate per baseline form (one point per month), subject_b / resting_hr_bpm
- `e4_monthly_subject_b_rmssd_median_ms.png`: monthly alert rate of the main baseline forms on the original series, subject_b / rmssd_median_ms
- `e4_monthly_box_subject_b_rmssd_median_ms.png`: boxplots of the monthly alert rate per baseline form (one point per month), subject_b / rmssd_median_ms
- `e4_steps_subject_a_resting_hr_bpm.png`: left: delay until the regime test re-anchors after a simulated step; right: alerts per 30 periods after the first 30 periods of the step minus the original series, subject_a / resting_hr_bpm
- `e4_steps_subject_b_resting_hr_bpm.png`: left: delay until the regime test re-anchors after a simulated step; right: alerts per 30 periods after the first 30 periods of the step minus the original series, subject_b / resting_hr_bpm
- `e4_steps_subject_b_rmssd_median_ms.png`: left: delay until the regime test re-anchors after a simulated step; right: alerts per 30 periods after the first 30 periods of the step minus the original series, subject_b / rmssd_median_ms

## Notes

- Deviations, steps and ramps added to the series are SIMULATIONS (pbdetect.inject). They are added to real series and must be described as simulated in any text.
- Seeds [0, 1, 2, 3, 4], 10 positions per seed.
- Part 1 uses no simulation.
