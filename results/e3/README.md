# E3: history needed by the personal baseline

For each history length k (--histories, 7 to 60 valid periods), a single SIMULATED episode is added to a
person's real series right after the k-th valid period (it starts on the (k+1)-th valid period), once
upwards and once downwards, for each magnitude (robust SD units, 1.4826 * MAD of the person's whole
series) and duration. The detection of that episode measures performance when the baseline has exactly k
periods of history. The false-alert rate as a function of history comes from the ORIGINAL series: each
period is binned by the number of valid periods before it, and alerts per 30 operating periods are
computed per bin. Methods: the personal-baseline detector with windows 14, 30 and 60 (n_min 7, CUSUM
defaults) and the cumulative baseline, all at tau = --tau. People enter a history bin only if their series
reaches it, so the number of people per bin is reported. Default datasets: lifesnaps and baigutanova.

## Command

```
python3 scripts/run_e3.py --data-dir <DATA_DIR> --out-dir results/e3 --loader-args '{"subject_b": {"min_hr_samples": 6}}'
```

Run started 2026-12-02 14:16:02 UTC, finished 2026-12-02 14:24:46 UTC.

## Inputs

Data root: `<DATA_DIR>`

- `lifesnaps`: 15 file(s), 10348.9 MB in `<DATA_DIR>/lifesnaps`, loader arguments {}
  - `lifesnaps_hrv_details.csv` (16543865 bytes, modified 2026-12-02 12:41 UTC)
  - `rais.zip` (615037493 bytes, modified 2026-12-02 12:38 UTC)
  - `rais_anonymized/csv_rais_anonymized/daily_fitbit_sema_df_unprocessed.csv` (2066609 bytes, modified 2022-10-20 15:48 UTC)
  - `rais_anonymized/csv_rais_anonymized/hourly_fitbit_sema_df_unprocessed.csv` (21137596 bytes, modified 2022-07-13 13:49 UTC)
  - `rais_anonymized/mongo_rais_anonymized/fitbit.bson` (9682652756 bytes, modified 2022-07-12 17:50 UTC)
  - `rais_anonymized/mongo_rais_anonymized/fitbit.metadata.json` (1628 bytes, modified 2022-07-12 17:48 UTC)
  - `rais_anonymized/mongo_rais_anonymized/sema.bson` (10705286 bytes, modified 2022-07-12 17:48 UTC)
  - `rais_anonymized/mongo_rais_anonymized/sema.metadata.json` (170 bytes, modified 2022-07-12 17:48 UTC)
  - `rais_anonymized/mongo_rais_anonymized/surveys.bson` (644889 bytes, modified 2022-07-12 17:48 UTC)
  - `rais_anonymized/mongo_rais_anonymized/surveys.metadata.json` (173 bytes, modified 2022-07-12 17:48 UTC)
  - `rais_anonymized/scored_surveys/breq.csv` (8831 bytes, modified 2022-10-20 15:48 UTC)
  - `rais_anonymized/scored_surveys/panas.csv` (13741 bytes, modified 2022-10-20 15:48 UTC)
  - `rais_anonymized/scored_surveys/personality.csv` (5456 bytes, modified 2022-10-20 15:48 UTC)
  - `rais_anonymized/scored_surveys/stai.csv` (17027 bytes, modified 2022-10-20 15:48 UTC)
  - `rais_anonymized/scored_surveys/ttm.csv` (17464 bytes, modified 2022-10-20 15:48 UTC)
- `baigutanova`: 5 file(s), 52.8 MB in `<DATA_DIR>/baigutanova`, loader arguments {}
  - `README.docx` (13558 bytes, modified 2026-12-02 12:38 UTC)
  - `sensor_hrv.csv` (35318568 bytes, modified 2026-12-02 12:38 UTC)
  - `sensor_hrv_filtered.csv` (17288962 bytes, modified 2026-12-02 12:38 UTC)
  - `sleep_diary.csv` (138047 bytes, modified 2026-12-02 12:38 UTC)
  - `survey.csv` (3562 bytes, modified 2026-12-02 12:38 UTC)

## Parameters

```json
{
  "data_dir": "<DATA_DIR>",
  "out_dir": "results/e3",
  "seeds": [
    0,
    1,
    2,
    3,
    4
  ],
  "datasets": [
    "lifesnaps",
    "baigutanova"
  ],
  "indicators": null,
  "min_periods": 8,
  "n_boot": 2000,
  "loader_args": "{\"subject_b\": {\"min_hr_samples\": 6}}",
  "no_figures": false,
  "histories": [
    7,
    10,
    14,
    21,
    28,
    35,
    45,
    60
  ],
  "magnitudes": [
    2.0,
    3.0,
    4.0
  ],
  "durations": [
    1,
    3
  ],
  "windows": [
    14,
    30,
    60
  ],
  "tau": 3.0,
  "n_min": 7
}
```

## Environment

Python 3.13.18, numpy 2.5.3, pandas 3.0.5, matplotlib 3.11.2, platform Linux x86_64.

## Outputs

- `e3_detection_person.csv`: per person, method, history k, duration and magnitude: detection of one simulated episode starting after k valid periods (mean of the up and down episode)
- `e3_detection_summary.csv`: mean over people with 95% bootstrap CI and median
- `e3_false_alerts_person.csv`: per person, method and history bin: false alerts per 30 operating periods on the original series
- `e3_false_alerts_summary.csv`: mean over people with 95% bootstrap CI and median
- `e3_history_lifesnaps_resting_hr_bpm.png`: left: detection of a simulated episode against history length per method; right: false alerts per person by history bin (lifesnaps / resting_hr_bpm)
- `e3_history_lifesnaps_rmssd_daily_ms.png`: left: detection of a simulated episode against history length per method; right: false alerts per person by history bin (lifesnaps / rmssd_daily_ms)
- `e3_history_lifesnaps_rmssd_median_ms.png`: left: detection of a simulated episode against history length per method; right: false alerts per person by history bin (lifesnaps / rmssd_median_ms)
- `e3_history_baigutanova_hr_low_daytime_bpm.png`: left: detection of a simulated episode against history length per method; right: false alerts per person by history bin (baigutanova / hr_low_daytime_bpm)
- `e3_history_baigutanova_rmssd_median_ms.png`: left: detection of a simulated episode against history length per method; right: false alerts per person by history bin (baigutanova / rmssd_median_ms)

## Notes

- Deviations, steps and ramps added to the series are SIMULATIONS (pbdetect.inject). They are added to real series and must be described as simulated in any text.
- E3 has no random draw (fixed positions, both signs); --seeds only sets the bootstrap seed (0).
