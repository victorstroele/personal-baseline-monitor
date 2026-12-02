# Diagnostics

| File | Script | Content |
| --- | --- | --- |
| `diag_per_series.csv` | `diagnostics.py` | Per person and indicator: alerts per 30 operating periods of the conventional monitor (W 30, fixed tau 3, CUSUM) on the real series and on i.i.d. Gaussian, shuffled and AR(1) surrogates, lag-1 autocorrelation, tail fractions |
| `diag_log_rmssd.csv` | `diagnostics.py` | False alerts on raw and log RMSSD |
| `diag_autocorr.csv`, `diag_autocorr_summary.csv` | `diagnostics.py` | Lag-1 and lag-7 autocorrelation per person, and median and quartiles per source (Table 6) |
| `diag_mad_floor_person.csv`, `diag_mad_floor_summary.csv` | `diagnostics.py` | How often the MAD floor (1 % of the baseline median) replaced the MAD |
| `diag_ar1_surrogate_lifesnaps_hr_person.csv`, `diag_ar1_surrogate_lifesnaps_hr.csv` | `diagnostics.py` | LifeSnaps resting HR, real series against AR(1) and i.i.d. surrogates with each person's length, gaps, mean, SD and lag-1 coefficient |
| `diag_subject_a_hourly_profile.csv`, `diag_subject_a_weekend_test.csv` | `diagnostics.py` | Subject A, hourly HR profile of awake and normal nights (aggregated over nights) and Fisher test of weekend by night class |
| `mad_floor_sensitivity_min_detectable.csv`, `mad_floor_sensitivity_false_alerts.csv` | `mad_floor_sensitivity.py` | LifeSnaps resting HR without the people whose MAD floor was active in more than 20 % of the scored periods |
| `camera_variance_model.csv` | `camera_variance_model.py` | Inflation of the smallest detectable RMSSD deviation by the camera error, for 1, 3 and 7 averaged captures |

Command of `diagnostics.py` (about 30 s):

```
python3 scripts/diagnostics.py --data-dir <DATA_DIR> --out-dir results/diagnostic --loader-args '{"subject_b": {"min_hr_samples": 6}}'
```

It also writes `diag_subject_a_nights.csv` and `diag_subject_a_night_classes.csv` (night-by-night values
of one person), which are not distributed.
