# E1: within-person and between-person variability

For every dataset and indicator, people with at least --min-periods valid periods are kept. Per person:
number of valid periods, median, MAD, 1.4826 * MAD (the detector scale, in the indicator unit), relative
MAD (MAD / median), mean, SD and within-person CV. Per dataset and indicator: ICC(1,1) (one-way random
effects, unbalanced), median within-person CV, between-person CV of the person means and median relative
MAD, each with a 95% percentile bootstrap CI obtained by resampling people. Single-person datasets
(subjects A and B) have no between-person quantities (NaN).

## Command

```
python3 scripts/run_e1.py --data-dir <DATA_DIR> --out-dir results/e1 --loader-args '{"subject_b": {"min_hr_samples": 6}}'
```

Run started 2026-12-02 12:41:36 UTC, finished 2026-12-02 12:42:32 UTC.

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
  "out_dir": "results/e1",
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
  "no_figures": false
}
```

## Environment

Python 3.13.18, numpy 2.5.3, pandas 3.0.5, matplotlib 3.11.2, platform Linux x86_64.

## Outputs

- `e1_per_person.csv`: per-person variability (one row per dataset, indicator and person)
- `e1_summary.csv`: ICC(1,1), median within-person CV, between-person CV, median relative MAD, median scaled MAD (indicator unit) and SD of the person medians, each with a 95% bootstrap CI over people (columns *_ci_low, *_ci_high)
- `e1_values_per_person_lifesnaps_resting_hr_bpm.png`: boxplot of the per-period values of each person (lifesnaps, resting_hr_bpm), people sorted by median
- `e1_values_per_person_lifesnaps_rmssd_daily_ms.png`: boxplot of the per-period values of each person (lifesnaps, rmssd_daily_ms), people sorted by median
- `e1_values_per_person_lifesnaps_rmssd_median_ms.png`: boxplot of the per-period values of each person (lifesnaps, rmssd_median_ms), people sorted by median
- `e1_values_per_person_baigutanova_hr_low_daytime_bpm.png`: boxplot of the per-period values of each person (baigutanova, hr_low_daytime_bpm), people sorted by median
- `e1_values_per_person_baigutanova_rmssd_median_ms.png`: boxplot of the per-period values of each person (baigutanova, rmssd_median_ms), people sorted by median
- `e1_values_per_person_subject_a_resting_hr_bpm.png`: boxplot of the per-period values of each person (subject_a, resting_hr_bpm), people sorted by median
- `e1_values_per_person_subject_b_resting_hr_bpm.png`: boxplot of the per-period values of each person (subject_b, resting_hr_bpm), people sorted by median
- `e1_values_per_person_subject_b_rmssd_median_ms.png`: boxplot of the per-period values of each person (subject_b, rmssd_median_ms), people sorted by median
- `e1_within_person_spread.png`: boxplots across people of the within-person relative MAD and CV, one box per dataset and indicator

## Notes

- Bootstrap: 2000 resamples of people (at most 1000 for the ICC), seed 0 (first value of --seeds).
- ICC(1,1) from pbdetect.metrics.icc_oneway; CV uses the sample SD (ddof 1).
