# personal-baseline-monitor

Code, tests, calibration table and result files of the article

> Nazareth, L.G.F.; Viol, R.D.; Ströele, V.; Braga, R.; David, J.M.
> **What Can a Personal Baseline Detect? Calibrating Self-Monitoring on Daily Wearable Data and Smartphone-Camera Captures.**
> Submitted to *Applied Sciences* (MDPI), 2026.

The repository implements a personal-baseline monitor that runs on one value per day or night (for
example the nightly resting heart rate or the nightly median RMSSD from a consumer wearable, or a
smartphone-camera capture) and evaluates what it can detect on public and long-term data.

## Method in short

- For each period t, the baseline is the median m and the MAD d of the last W accepted values before t
  (strictly causal, W = 30 by default, scoring starts after 7 values). The score is
  z = (x - m) / (1.4826 max(d, 0.01 |m|)). Flagged periods do not enter the baseline.
- Point rule: |z| > tau. With a short history a fixed tau gives several times the nominal false-alarm
  rate, so the **calibrated rule** treats tau as nominal and applies the threshold that restores the
  nominal rate for the current history size h (table `src/pbdetect/tau_calibration.json`, h = 7 to 60,
  obtained by simulation on Gaussian noise, no real data).
- Regime test: two-sided CUSUM (k = 0.5, h = 8) or Page-Hinkley on z clipped to +/-3, optionally on the
  **AR(1) innovations** of the score for autocorrelated indicators. On detection the baseline is
  re-anchored and point alerts are suppressed for 7 periods.
- Comparison methods: fixed, cumulative and leave-one-out population baselines and a persistence rule.
- The detector needs only numpy and pandas and keeps a state bounded by the window.

Packages in `src/`:

| Package | Content |
| --- | --- |
| `pbdetect` | Detector, threshold calibration, comparison methods, injection of simulated deviations, evaluation measures ([README](src/pbdetect/README.md)) |
| `pbdata` | Loaders that turn each data source into a tidy per-period table, experiment helpers, plots |
| `camppg` | Smartphone-camera PPG pipeline: beats, RR intervals, HRV, signal quality, alignment with a reference |

## Minimal use

```python
import numpy as np, pandas as pd
from pbdetect import DetectorConfig, PersonalBaselineDetector

rng = np.random.default_rng(0)
nights = pd.Series(rng.normal(58, 2, 120), index=pd.date_range("2026-01-01", periods=120))
nights.iloc[90:93] += 12                      # a simulated 3-night deviation
cfg = DetectorConfig(window=30, tau=3.0, calibrate=True, prewhiten=True)  # calibrated rule + AR(1)
out = PersonalBaselineDetector(cfg).run(nights)
print(out[out.point_flag | out.regime_change][["value", "z", "state"]])
```

For streaming use (one call per period, as on a phone) call `reset()` once and then `step(value)`.

## Installation

Python 3.9 or later. Tested with Python 3.13 and numpy 2.5, pandas 3.0, scipy 1.18, matplotlib 3.11,
and also with numpy 2.1, pandas 2.2, scipy 1.14, matplotlib 3.9.

```bash
git clone https://github.com/victorstroele/personal-baseline-monitor.git
cd personal-baseline-monitor
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .            # optional, the scripts and tests also work without it
```

`wfdb` is only needed for the BUT PPG experiment. `pymongo` is optional (a built-in BSON reader is used
when it is absent).

## Tests

```bash
python3 -m pytest -q
```

112 tests, about one minute. They use only synthetic data generated inside the tests and never write to
`results/` (the runners refuse to write synthetic outputs there).

## Data

No data are distributed in this repository. Download each source and place it under one root folder,
passed to the scripts as `--data-dir`:

| Folder | Source | Where to get it | License |
| --- | --- | --- | --- |
| `lifesnaps/` | LifeSnaps (Fitbit Sense, 71 people, 2021 to 2022) | Zenodo, https://doi.org/10.5281/zenodo.6826682 (`rais_anonymized.zip`) | CC BY 4.0 |
| `baigutanova/` | Baigutanova et al. 2025, smartwatch HRV and sleep diary (Galaxy Watch Active 2, about four weeks) | Figshare, https://doi.org/10.6084/m9.figshare.28509740 | CC BY 4.0 |
| `subject_a/` | Subject A, one person, wristband heart rate at one sample per minute (2022 to 2023) | https://github.com/gabrielfsil/dataset-heartrate-location | see the repository |
| `subject_b/` | Subject B, one person, nightly indicators from Samsung wearables (the device changed over the years), 2020 to 2026 | Zenodo, https://doi.org/10.5281/zenodo.24760005 (`daily_indicators.csv`) | CC BY 4.0 |
| `welltory-ppg-dataset/` | Welltory PPG dataset, 21 smartphone-camera recordings with a Polar H10 reference | https://github.com/Welltory/welltory-ppg-dataset | CC0 |
| `but_ppg/` | Brno University of Technology Smartphone PPG Database (BUT PPG) v2.0.0 | PhysioNet, https://physionet.org/content/butppg/2.0.0/ (DOI 10.13026/tn53-8153) | CC BY 4.0 |

Expected layout (only the files the loaders read are listed):

```
DATA_DIR/
├── lifesnaps/
│   ├── rais_anonymized/
│   │   ├── csv_rais_anonymized/daily_fitbit_sema_df_unprocessed.csv
│   │   ├── csv_rais_anonymized/hourly_fitbit_sema_df_unprocessed.csv
│   │   ├── scored_surveys/stai.csv  (and the other scored surveys)
│   │   └── mongo_rais_anonymized/fitbit.bson
│   └── lifesnaps_hrv_details.csv      <- written by scripts/export_lifesnaps_hrv.py (see below)
├── baigutanova/
│   ├── sensor_hrv_filtered.csv
│   ├── sensor_hrv.csv
│   ├── sleep_diary.csv
│   └── survey.csv
├── subject_a/
│   └── <heart-rate CSV of the repository above, columns date, time, heartRate>
├── subject_b/
│   └── daily_indicators.csv           <- from the Zenodo deposit
├── welltory-ppg-dataset/data/subject_01 ... subject_21/   (PPG.csv, RR.txt)
└── but_ppg/brno-university-of-technology-smartphone-ppg-database-but-ppg-2.0.0/
```

Notes.

- The LifeSnaps CSV release has only Fitbit's nightly RMSSD summary. The 5-minute RMSSD windows are in the
  MongoDB dump and are exported once (about 10 GB are streamed, no MongoDB server needed):
  ```bash
  python3 scripts/export_lifesnaps_hrv.py \
      --bson DATA_DIR/lifesnaps/rais_anonymized/mongo_rais_anonymized/fitbit.bson \
      --out DATA_DIR/lifesnaps/lifesnaps_hrv_details.csv
  ```
- Subject B. The article used the full Samsung Health export of the author, which is not public. The
  loader (`pbdata.samsung_health`) reads that export when present and otherwise reads the public
  `daily_indicators.csv`, which was computed from the same export by the same loader with
  `min_hr_samples=6`. Values in the deposit are rounded to two decimals, so results computed from it may
  differ from the published ones in the last digits.
- Run `python3 scripts/inspect_data.py --data-dir DATA_DIR` first to check that every folder is found and
  readable.

## Reproducing the article

All commands are run from the repository root. Every experiment script writes its CSVs, plots and a
README.md (command, inputs, parameters, environment) to `--out-dir`. The loader argument
`--loader-args '{"subject_b": {"min_hr_samples": 6}}'` was used in every run of the article. Times were
measured on a 2-core Linux machine.

| Step | Command | Time |
| --- | --- | --- |
| Calibration table (Table 3) | `python3 scripts/make_tau_calibration.py` (writes `src/pbdetect/tau_calibration.json`) | about 6 min |
| Null simulations (Q1) | `python3 scripts/validate_calibration.py --out-dir results/calibration` | about 3 min |
| Coverage | `python3 scripts/count_coverage.py --data-dir DATA_DIR --out-dir results/coverage --loader-args '{"subject_b": {"min_hr_samples": 6}}'` | 10 s |
| E1, variability (Q2) | `python3 scripts/run_e1.py --data-dir DATA_DIR --out-dir results/e1 --loader-args '{"subject_b": {"min_hr_samples": 6}}'` | 1 min |
| Diagnostics (autocorrelation, MAD floor, AR(1) surrogates, subject A nights) | `python3 scripts/diagnostics.py --data-dir DATA_DIR --out-dir results/diagnostic --loader-args '{"subject_b": {"min_hr_samples": 6}}'` | 30 s |
| E2, detection vs false alarms (Q3) | `python3 scripts/run_e2.py --data-dir DATA_DIR --out-dir results/e2 --loader-args '{"subject_b": {"min_hr_samples": 6}}' --jobs 2 --magnitudes 0.5 1 1.5 2 3 4 4.5 5 5.5 6` | 22 min |
| E2, 0.8 crossing | `python3 scripts/e2_crossing.py` | seconds |
| MAD-floor sensitivity | `python3 scripts/mad_floor_sensitivity.py` (needs `results/e2/e2_person_level.csv` from E2) | seconds |
| E3, history needed (Q4) | `python3 scripts/run_e3.py --data-dir DATA_DIR --out-dir results/e3 --loader-args '{"subject_b": {"min_hr_samples": 6}}'` | 9 min |
| E4, long-term use (Q5) | `python3 scripts/run_e4.py --data-dir DATA_DIR --out-dir results/e4 --loader-args '{"subject_b": {"min_hr_samples": 6}}'` | 51 min |
| E5, self-reports (Q7) | `python3 scripts/run_e5.py --data-dir DATA_DIR --out-dir results/e5 --loader-args '{"subject_b": {"min_hr_samples": 6}}'` | 10 s |
| E5, interval counts | `python3 scripts/count_e5_intervals.py` | seconds |
| E7, Welltory camera vs strap (Q6) | `python3 -I scripts/run_e7_welltory.py --data DATA_DIR/welltory-ppg-dataset/data --out results/e7_welltory` | 10 s |
| E7, timestamp split | `python3 -I scripts/e7_timestamp_split.py --results results/e7_welltory` | seconds |
| E7, BUT PPG camera vs ECG (Q6) | `python3 -I scripts/run_e7_butppg.py --data-dir DATA_DIR/but_ppg/brno-university-of-technology-smartphone-ppg-database-but-ppg-2.0.0 --out-dir results/e7_butppg` | 1.5 min |
| Camera variance model | `python3 scripts/camera_variance_model.py` (from E1 and E7 outputs) | seconds |
| Supplementary numbers | `python3 scripts/extra_numbers.py` (from E2 and E3 outputs) | seconds |
| Figures 1 to 9 | `python3 scripts/make_figures.py` (from `results/`, writes `figures/`) | seconds |
| On-device cost (optional) | `python3 scripts/measure_device_cost.py --data-dir DATA_DIR --dataset subject_b --out-dir results/e6 --device-label "<phone, OS, app>" --loader-args '{"subject_b": {"min_hr_samples": 6}}'` (run on the phone, e.g. in Termux; see the script's help) | minutes |

`results/` already holds the outputs used in the article, so `make_figures.py`, `e2_crossing.py`,
`extra_numbers.py`, `camera_variance_model.py` and `validate_calibration.py` can be run without any data.
Deviations, steps and ramps added to the series in E2 to E4 are simulations.

## Where each table and figure comes from

| Article | Script | File(s) |
| --- | --- | --- |
| Table 2, coverage | `count_coverage.py` | `results/coverage/coverage_summary.csv` |
| Table 3, calibrated thresholds | `make_tau_calibration.py` | `src/pbdetect/tau_calibration.json` (key `tau`) |
| Table 4, null rates on AR(1) noise | `validate_calibration.py` | `results/calibration/null_rates_ar1.csv` |
| Table 5, in-control ARL of the CUSUM | `validate_calibration.py` | `results/calibration/cusum_arl.csv` |
| Table 6, variability and lag-1 autocorrelation | `run_e1.py`, `diagnostics.py` | `results/e1/e1_summary.csv`, `results/diagnostic/diag_autocorr_summary.csv` |
| Table 7, false alarms on the original series | `run_e2.py` | `results/e2/e2_false_alerts_summary.csv` |
| Table 8, detection and smallest detectable deviation | `run_e2.py`, `e2_crossing.py` | `results/e2/e2_summary.csv`, `e2_min_detectable.csv`, `e2_crossing_08.csv` |
| Table 9, monthly alert load | `run_e4.py` | `results/e4/e4_monthly_summary.csv` |
| Table 10, camera vs strap agreement | `run_e7_welltory.py` | `results/e7_welltory/summary.csv` |
| Figure 1, null rate and calibrated threshold | `validate_calibration.py`, `make_figures.py` | `results/calibration/null_rate_by_history_bins.csv`, `tau_calibration.json` |
| Figure 2, within-person CV and autocorrelation | `run_e1.py`, `diagnostics.py` | `results/e1/e1_per_person.csv`, `results/diagnostic/diag_per_series.csv` |
| Figure 3, false alarms per person | `run_e2.py` | `results/e2/e2_false_alerts_clean.csv` |
| Figure 4, detection curves | `run_e2.py` | `results/e2/e2_summary.csv` |
| Figure 5, history needed | `run_e3.py` | `results/e3/e3_detection_summary.csv`, `e3_false_alerts_summary.csv` |
| Figure 6, long-term load and re-anchoring | `run_e4.py` | `results/e4/e4_monthly_alerts.csv`, `e4_steps.csv` |
| Figure 7, Bland-Altman Welltory | `run_e7_welltory.py` | `results/e7_welltory/per_recording.csv` |
| Figure 8, RMSSD error by capture duration | `run_e7_welltory.py` | `results/e7_welltory/per_recording.csv` |
| Figure 9, Bland-Altman BUT PPG | `run_e7_butppg.py` | `results/e7_butppg/per_record.csv` |
| Section 4.5, subject A night classes | `diagnostics.py` | `results/diagnostic/diag_subject_a_weekend_test.csv`, `diag_subject_a_hourly_profile.csv` |
| Section 4.6, camera variance model | `camera_variance_model.py` | `results/diagnostic/camera_variance_model.csv` |
| Section 4.7, self-reports | `run_e5.py`, `count_e5_intervals.py` | `results/e5/e5_summary.csv`, `e5_interval_counts.csv` |

All figures of the article are in `figures/` (300 dpi PNG); [figures/README.md](figures/README.md)
gives the filters applied to each CSV. [results/README.md](results/README.md) lists the result folders
and the files that are not distributed.

## How to cite

Please cite the article (see `CITATION.cff`; GitHub shows it under "Cite this repository"). The daily
indicators of subject B can be cited as https://doi.org/10.5281/zenodo.24760005.

## Use of generative AI

Generative AI tools (Claude, by Anthropic) were used to support the implementation of the code and the
analysis. The authors reviewed the code, the analyses and the results and take full responsibility for
the content of this repository.

## License

MIT License, see [LICENSE](LICENSE). The data sources keep their own licenses.

## Contact

Victor Ströele, Universidade Federal de Juiz de Fora, victor.stroele@ufjf.br
