# E2: detection of simulated deviations against false alerts

For each dataset, indicator and person, episodes of 1, 3 or 7 periods are added to the person's real
series at seeded random positions (pbdetect.inject.inject_point_deviations). Magnitudes are in units of
the person's robust SD (1.4826 * MAD of the whole series, scale="scaled_mad", the scale of the detector's
z). Positions start after --min-history valid periods, about one episode per
--episode-spacing valid periods, separated by at least max(duration, --min-gap) untouched periods. The
same positions and signs are used for every magnitude of a given seed and duration.

Every method runs on the injected series and on the original series. An alert is a point deviation or a
detected regime change. Detection rate = fraction of evaluable episodes (method operating in at least one
period of the episode) with at least one alert inside the episode. Delay = periods from the episode start to
the first alert inside it. False alerts per 30 periods are counted on the ORIGINAL series over the periods
where the method operates (working hypothesis: the original periods are the person's usual pattern), and
also on the injected series outside the episodes and a guard interval. Person values are averaged over
seeds, then summarised across people (mean with 95% bootstrap CI over people, and median).

Methods: personal-baseline detector (window --windows, default 30, n_min 7, CUSUM k=0.5 h=8 z_clip 3,
suppress 7), fixed baseline (first 30 valid periods), cumulative baseline, leave-one-person-out population
threshold (needs at least two people), and the persistence residual rule with delta = 15 bpm for heart-rate
indicators only. The threshold tau is varied (--taus) for every method except the persistence rule.

## Command

```
python3 scripts/run_e2.py --data-dir <DATA_DIR> --out-dir results/e2 --loader-args '{"subject_b": {"min_hr_samples": 6}}' --jobs 2 --magnitudes 0.5 1 1.5 2 3 4 4.5 5 5.5 6
```

Run started 2026-12-02 15:56:06 UTC, finished 2026-12-02 16:18:00 UTC.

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
  "out_dir": "results/e2",
  "seeds": [
    0,
    1,
    2,
    3,
    4
  ],
  "datasets": null,
  "indicators": null,
  "min_periods": 14,
  "n_boot": 2000,
  "loader_args": "{\"subject_b\": {\"min_hr_samples\": 6}}",
  "no_figures": false,
  "magnitudes": [
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    4.5,
    5.0,
    5.5,
    6.0
  ],
  "durations": [
    1,
    3,
    7
  ],
  "taus": [
    2.0,
    2.5,
    3.0,
    3.5,
    4.0
  ],
  "windows": [
    30
  ],
  "regime": "cusum",
  "n_min": 7,
  "fixed_ref": 30,
  "delta": 15.0,
  "direction": "random",
  "scale": "scaled_mad",
  "min_history": 14,
  "episode_spacing": 30,
  "min_gap": 7,
  "guard": 7,
  "fa_budget": 1.0,
  "det_target": 0.8,
  "main_tau": 3.0,
  "tradeoff_magnitude": 3.0,
  "jobs": 2,
  "save_per_seed": false
}
```

## Environment

Python 3.13.18, numpy 2.5.3, pandas 3.0.5, matplotlib 3.11.2, platform Linux x86_64.

## Outputs

- `e2_person_level.csv`: one row per dataset, indicator, method, threshold, magnitude, duration and person (averaged over seeds): detection rate (any alert and point alerts only), mean delay, false alerts per 30 on the injected series, episodes, injection unit in the indicator unit
- `e2_false_alerts_clean.csv`: false alerts per 30 periods of each method and threshold on the ORIGINAL series of each person
- `e2_summary.csv`: per method, threshold, magnitude and duration: mean over people with 95% bootstrap CI and median
- `e2_false_alerts_summary.csv`: false alerts on the original series, mean over people with 95% bootstrap CI and median
- `e2_min_detectable.csv`: smallest simulated magnitude with mean detection >= 0.8, per method, threshold and duration, with the false-alert rate and the value in the indicator unit (magnitude x median robust SD of the people); selected_for_budget marks the most sensitive threshold with mean false alerts <= 1 per 30 periods
- `e2_detection_lifesnaps_resting_hr_bpm.png`: detection rate per person (boxplots) by simulated magnitude and duration, with the mean and its 95% bootstrap CI, lifesnaps / resting_hr_bpm
- `e2_tradeoff_lifesnaps_resting_hr_bpm.png`: mean detection rate (95% CI over people) against mean false alerts per 30 periods, one point per threshold (false alerts counted on the original series), magnitude 3, lifesnaps / resting_hr_bpm
- `e2_false_alerts_lifesnaps_resting_hr_bpm.png`: false alerts per 30 periods per person on the original series, each method at tau 3 (persistence rule at delta 15 bpm), lifesnaps / resting_hr_bpm
- `e2_detection_lifesnaps_rmssd_daily_ms.png`: detection rate per person (boxplots) by simulated magnitude and duration, with the mean and its 95% bootstrap CI, lifesnaps / rmssd_daily_ms
- `e2_tradeoff_lifesnaps_rmssd_daily_ms.png`: mean detection rate (95% CI over people) against mean false alerts per 30 periods, one point per threshold (false alerts counted on the original series), magnitude 3, lifesnaps / rmssd_daily_ms
- `e2_false_alerts_lifesnaps_rmssd_daily_ms.png`: false alerts per 30 periods per person on the original series, each method at tau 3 (persistence rule at delta 15 bpm), lifesnaps / rmssd_daily_ms
- `e2_detection_lifesnaps_rmssd_median_ms.png`: detection rate per person (boxplots) by simulated magnitude and duration, with the mean and its 95% bootstrap CI, lifesnaps / rmssd_median_ms
- `e2_tradeoff_lifesnaps_rmssd_median_ms.png`: mean detection rate (95% CI over people) against mean false alerts per 30 periods, one point per threshold (false alerts counted on the original series), magnitude 3, lifesnaps / rmssd_median_ms
- `e2_false_alerts_lifesnaps_rmssd_median_ms.png`: false alerts per 30 periods per person on the original series, each method at tau 3 (persistence rule at delta 15 bpm), lifesnaps / rmssd_median_ms
- `e2_detection_baigutanova_hr_low_daytime_bpm.png`: detection rate per person (boxplots) by simulated magnitude and duration, with the mean and its 95% bootstrap CI, baigutanova / hr_low_daytime_bpm
- `e2_tradeoff_baigutanova_hr_low_daytime_bpm.png`: mean detection rate (95% CI over people) against mean false alerts per 30 periods, one point per threshold (false alerts counted on the original series), magnitude 3, baigutanova / hr_low_daytime_bpm
- `e2_false_alerts_baigutanova_hr_low_daytime_bpm.png`: false alerts per 30 periods per person on the original series, each method at tau 3 (persistence rule at delta 15 bpm), baigutanova / hr_low_daytime_bpm
- `e2_detection_baigutanova_rmssd_median_ms.png`: detection rate per person (boxplots) by simulated magnitude and duration, with the mean and its 95% bootstrap CI, baigutanova / rmssd_median_ms
- `e2_tradeoff_baigutanova_rmssd_median_ms.png`: mean detection rate (95% CI over people) against mean false alerts per 30 periods, one point per threshold (false alerts counted on the original series), magnitude 3, baigutanova / rmssd_median_ms
- `e2_false_alerts_baigutanova_rmssd_median_ms.png`: false alerts per 30 periods per person on the original series, each method at tau 3 (persistence rule at delta 15 bpm), baigutanova / rmssd_median_ms
- `e2_detection_subject_a_resting_hr_bpm.png`: detection rate per person (boxplots) by simulated magnitude and duration, with the mean and its 95% bootstrap CI, subject_a / resting_hr_bpm
- `e2_tradeoff_subject_a_resting_hr_bpm.png`: mean detection rate (95% CI over people) against mean false alerts per 30 periods, one point per threshold (false alerts counted on the original series), magnitude 3, subject_a / resting_hr_bpm
- `e2_false_alerts_subject_a_resting_hr_bpm.png`: false alerts per 30 periods per person on the original series, each method at tau 3 (persistence rule at delta 15 bpm), subject_a / resting_hr_bpm
- `e2_detection_subject_b_resting_hr_bpm.png`: detection rate per person (boxplots) by simulated magnitude and duration, with the mean and its 95% bootstrap CI, subject_b / resting_hr_bpm
- `e2_tradeoff_subject_b_resting_hr_bpm.png`: mean detection rate (95% CI over people) against mean false alerts per 30 periods, one point per threshold (false alerts counted on the original series), magnitude 3, subject_b / resting_hr_bpm
- `e2_false_alerts_subject_b_resting_hr_bpm.png`: false alerts per 30 periods per person on the original series, each method at tau 3 (persistence rule at delta 15 bpm), subject_b / resting_hr_bpm
- `e2_detection_subject_b_rmssd_median_ms.png`: detection rate per person (boxplots) by simulated magnitude and duration, with the mean and its 95% bootstrap CI, subject_b / rmssd_median_ms
- `e2_tradeoff_subject_b_rmssd_median_ms.png`: mean detection rate (95% CI over people) against mean false alerts per 30 periods, one point per threshold (false alerts counted on the original series), magnitude 3, subject_b / rmssd_median_ms
- `e2_false_alerts_subject_b_rmssd_median_ms.png`: false alerts per 30 periods per person on the original series, each method at tau 3 (persistence rule at delta 15 bpm), subject_b / rmssd_median_ms
- `e2_detection_by_source.png`: mean detection rate (95% CI band) against simulated magnitude for every dataset and indicator, main method and tau, shortest duration

## Notes

- Deviations, steps and ramps added to the series are SIMULATIONS (pbdetect.inject). They are added to real series and must be described as simulated in any text.
- Seeds [0, 1, 2, 3, 4]; bootstrap 2000 resamples of people, seed 0.
- fa30_clean is the false-alert rate used for the trade-off and for the budget.
- Warning during the run: lifesnaps/rmssd_daily_ms/621e332267b776a24092a584: no episode of 3 periods fits
- Warning during the run: lifesnaps/rmssd_daily_ms/621e332267b776a24092a584: no episode of 7 periods fits
- Warning during the run: baigutanova/hr_low_daytime_bpm/av54: 14 valid periods, none left after the history
- Warning during the run: baigutanova/hr_low_daytime_bpm/bp16: no episode of 7 periods fits
- Warning during the run: baigutanova/hr_low_daytime_bpm/it48: no episode of 7 periods fits
- Warning during the run: baigutanova/hr_low_daytime_bpm/pw85: no episode of 3 periods fits
- Warning during the run: baigutanova/hr_low_daytime_bpm/pw85: no episode of 7 periods fits
- Warning during the run: baigutanova/hr_low_daytime_bpm/rb86: no episode of 7 periods fits
- Warning during the run: baigutanova/hr_low_daytime_bpm/sp33: no episode of 3 periods fits
- Warning during the run: baigutanova/hr_low_daytime_bpm/sp33: no episode of 7 periods fits
- Warning during the run: baigutanova/hr_low_daytime_bpm/ya71: no episode of 7 periods fits
- Warning during the run: baigutanova/rmssd_median_ms/av54: 14 valid periods, none left after the history
- Warning during the run: baigutanova/rmssd_median_ms/bp16: no episode of 7 periods fits
- Warning during the run: baigutanova/rmssd_median_ms/it48: no episode of 7 periods fits
- Warning during the run: baigutanova/rmssd_median_ms/pw85: no episode of 3 periods fits
- Warning during the run: baigutanova/rmssd_median_ms/pw85: no episode of 7 periods fits
- Warning during the run: baigutanova/rmssd_median_ms/rb86: no episode of 7 periods fits
- Warning during the run: baigutanova/rmssd_median_ms/sp33: no episode of 3 periods fits
- Warning during the run: baigutanova/rmssd_median_ms/sp33: no episode of 7 periods fits
- Warning during the run: baigutanova/rmssd_median_ms/ya71: no episode of 7 periods fits

## Derived files

- `e2_crossing_08.csv` (written by `python3 scripts/e2_crossing.py`): magnitude, in robust SD and in the indicator unit (times the median robust SD of the people), at which the mean detection curve crosses 0.8 by linear interpolation, per dataset, indicator, method, threshold and duration, with the same crossing on the coarse grid 0.5, 1, 1.5, 2, 3, 4, 6, the false alerts on the original series and the budget flags of `e2_min_detectable.csv`.
- `e2_person_level.csv` (about 25 MB) is not included in the public repository because of its size. The command above regenerates it (it is needed by `scripts/mad_floor_sensitivity.py`).
