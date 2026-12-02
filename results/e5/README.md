# E5: association between alerts and self-reports

The personal-baseline detector (window --window, tau --tau, other parameters at their defaults) runs on the
ORIGINAL series of each person. Each operating period gets its z score and an alert flag (point deviation
or regime change). Self-reports come from the Baigutanova sleep diary (one entry per day, numeric columns
only) and from LifeSnaps (SEMA moods as 0/1 per day, weekly S-STAI score). Daily items are joined to the
period at lags 0 and +1 (item date = period date + lag). For LifeSnaps a night carries the date of the
morning, so lag 0 pairs a night with the moods of the following day. For Baigutanova a period is the
daytime window of a date and the diary of a date describes the night that ended that morning, so lag 0
pairs a day with the previous night and lag +1 with the following night. Weekly items are related to the
mean z and mean |z| of the 7 periods ending on the report date, and such a report counts as alerted when at
least one of those periods raised an alert.

Per person (at least --min-pairs pairs): Spearman correlation of the item with z (signed) and with |z|,
and the difference of the within-person standardised item between alerted and non-alerted periods (needs
at least one of each). Across people: mean of the per-person values with a 95% bootstrap CI over people.

## Command

```
python3 scripts/run_e5.py --data-dir <DATA_DIR> --out-dir results/e5 --loader-args '{"subject_b": {"min_hr_samples": 6}}'
```

Run started 2026-12-02 15:09:12 UTC, finished 2026-12-02 15:09:22 UTC.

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
  "out_dir": "results/e5",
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
  "min_periods": 14,
  "n_boot": 2000,
  "loader_args": "{\"subject_b\": {\"min_hr_samples\": 6}}",
  "no_figures": false,
  "window": 30,
  "n_min": 7,
  "tau": 3.0,
  "no_calibrate": false,
  "lags": [
    0,
    1
  ],
  "min_pairs": 7
}
```

## Environment

Python 3.13.18, numpy 2.5.3, pandas 3.0.5, matplotlib 3.11.2, platform Linux x86_64.

## Outputs

- `e5_person_level.csv`: per person, indicator, item and pairing: pairs, alerted pairs, Spearman rho of the item with z and |z|, standardised and raw item difference alerted minus not
- `e5_summary.csv`: mean over people with 95% bootstrap CI over people and median
- `e5_alert_counts.csv`: operating periods and alerts per dataset and indicator
- `e5_association_lifesnaps.png`: mean within-person Spearman correlation between z and each self-report item, lifesnaps
- `e5_alerted_difference_lifesnaps.png`: per-person difference of the standardised item between alerted and other periods, lifesnaps
- `e5_association_baigutanova.png`: mean within-person Spearman correlation between z and each self-report item, baigutanova
- `e5_alerted_difference_baigutanova.png`: per-person difference of the standardised item between alerted and other periods, baigutanova

## Notes

- Self-reports are not labels of deviation. The numbers describe association.
- Bootstrap 2000 resamples of people, seed 0; the detector itself is deterministic.

## Derived files

- `e5_interval_counts.csv` (written by `python3 scripts/count_e5_intervals.py`): number of 95 % bootstrap intervals in `e5_summary.csv` that exclude zero, by statistic, dataset and indicator, with the number expected by chance.
