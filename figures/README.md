# Figures

The nine PNG files (300 dpi, 14.6 to 17 cm wide, text at 7 to 9 pt, Okabe-Ito colours) are written by
`python3 scripts/make_figures.py` from the files in `results/` and `src/pbdetect/tau_calibration.json`,
in a few seconds. Single-series sources (subjects A and B) are drawn as one diamond instead of a box.
Boxes are Tukey boxplots (whiskers at 1.5 IQR).

Method names in the CSVs: `personal_w30_cusum` is the rolling 30-period baseline with the conventional
fixed threshold, `_cal` adds the threshold calibrated by history size, and `_pw` makes the regime test
(CUSUM or Page-Hinkley) use AR(1) innovations.

| File | Article | Source and filters |
| --- | --- | --- |
| `fig_null_rate.png` | Figure 1 | (a) `results/calibration/null_rate_by_history_bins.csv`, rules `fixed_tau3` and `calibrated_nominal3`, Wilson 95 % intervals times 30, nominal line 30 x 2(1 - Phi(3)) = 0.081. (b) `src/pbdetect/tau_calibration.json`, key `tau`, nominal tau 2 to 4, h = 7 to 60 |
| `fig_variability.png` | Figure 2 | (a) `results/e1/e1_per_person.csv`, `within_cv` x 100. (b) `results/diagnostic/diag_per_series.csv`, `lag1` |
| `fig_false_alarms.png` | Figure 3 | `results/e2/e2_false_alerts_clean.csv`, `threshold_kind == "tau"`, `threshold == 3.0`, methods `personal_w30_cusum`, `personal_w30_cusum_cal`, `personal_w30_cusum_cal_pw`, column `fa30_clean`; symlog x axis |
| `fig_detection.png` | Figure 4 | `results/e2/e2_summary.csv`, `threshold_kind == "tau"`, `threshold == 3.0`, `duration == 3`, `detection_rate_mean` with the 95 % bootstrap interval over people |
| `fig_history.png` | Figure 5 | `results/e3/e3_detection_summary.csv` (`dataset == "lifesnaps"`, `magnitude == 4`, `duration == 3`) and `results/e3/e3_false_alerts_summary.csv` (`dataset == "lifesnaps"`, x = `history_from`) |
| `fig_longterm.png` | Figure 6 | (a) `results/e4/e4_monthly_alerts.csv`, `dataset == "subject_b"`, `threshold == 3.0`, `n_periods >= 10`, `rate_per_30`. (b) `results/e4/e4_steps.csv`, `dataset == "subject_b"`, `kind == "step"`, `magnitude == 4`, methods `personal_w30_none_cal`, `personal_w30_cusum_cal_pw`, `personal_w30_ph_cal_pw`, `rate_after_rest` |
| `fig_welltory_bland_altman.png` | Figure 7 | `results/e7_welltory/per_recording.csv`, `variant == "raw"`, `duration == "full"`, columns `ref_nominal_*` and `err_nominal_*` |
| `fig_welltory_rmssd_by_duration.png` | Figure 8 | Same file, `variant == "raw"`, absolute `err_nominal_rmssd` by duration, all 21 recordings and those that pass the quality gate at every duration |
| `fig_butppg_bland_altman.png` | Figure 9 | `results/e7_butppg/per_record.csv`, main configuration with the 2 s edge (`cam_hr`, `ref_hr`, `err_hr`, `gate_pass`) |

Bias and limits of agreement in Figures 7 and 9 are computed from the plotted points and match
`results/e7_welltory/summary.csv` and `results/e7_butppg/agreement_summary.csv`.
