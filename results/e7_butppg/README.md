# E7: smartphone PPG heart rate against the ECG (BUT PPG v2.0.0)

Date of run: 2026-12-02

Command (run from the repository root):

```
python3 -I scripts/run_e7_butppg.py --data-dir <DATA_DIR>/but_ppg/brno-university-of-technology-smartphone-ppg-database-but-ppg-2.0.0 --out-dir results/e7_butppg
```

Input: `<DATA_DIR>/but_ppg/brno-university-of-technology-smartphone-ppg-database-but-ppg-2.0.0` (Brno University of Technology Smartphone PPG Database, BUT PPG, version 2.0.0, PhysioNet, CC BY 4.0, DOI 10.13026/tn53-8153). Each record is 10 s of smartphone PPG at 30 Hz (Xiaomi Mi9 or Huawei P20 Pro, index finger on the rear camera or ear on the front camera), a single-lead ECG at 1000 Hz with manually checked QRS annotations (`.qrs`), `quality-hr-ann.csv` (binary quality label and reference HR) and `subject-info.csv` (measurement site and motion code). 3888 records from 50 participants were analysed, all records in the folder. `sha256sum -c SHA256SUMS.txt` passed. Files were only read (Python started with `-I`).

Code: this script and `src/camppg/` (the same pipeline as `results/e7_welltory`). Parameters: bootstrap 2000 resamples of participants, seed 20261202.

## Files

- `per_record.csv`: one row per record. Camera pipeline output (`channel`, `sqi`, `snr_db`, `f0_bpm`, beats, intervals, `valid_frac`, `cam_hr`, `gate_pass`, `fail_reasons`, clipping fraction per channel), the same for the sensitivity configuration with a 1 s edge (`*_edge1`), the reference HR from the QRS annotations (`ref_hr`, median of 60/RR, and `ref_hr_mean_rr`), site, motion, participant group and errors (camera minus ECG). For the 48 version-1.0.0 records also `cam_hr_noclip`, `gate_pass_noclip`, `sqi_noclip` (decoding check, below). In the public repository the columns copied from the dataset files (`label_good`, `csv_hr`, `Gender`, `Age [years]`) and `csv_minus_qrs_hr` are removed from this file; the command above writes them.
- `agreement_summary.csv`: HR agreement by configuration (`primary` = 2 s edge, `edge1` = 1 s edge), population (`all`, `excl_142_149`, `subj_100_141`, `subj_142_149`) and subset. Number of records and participants, records without a camera HR, bias (mean of camera minus ECG), SD of the differences, 95 % limits of agreement (bias +/- 1.96 SD), MAE, median absolute error, fraction within 5 bpm, and percentile bootstrap 95 % CIs with participants as the resampling unit (records of a resampled participant enter together). Subsets that use the dataset's quality label are given per participant group only.
- `pass_fraction.csv`: fraction of records that pass our quality gate, overall and by site, motion code, dataset label and header layout, with participant-bootstrap CIs.
- `pass_by_participant.csv`: records, approved records, records with a camera HR, good-quality labels and median absolute HR error of approved records, per participant.
- `qc_vs_dataset_label.csv`: our gate against the dataset label (label 1 = positive), per participant group. Sensitivity = P(pass | label 1), specificity = P(fail | label 0), PPV, accuracy, Cohen's kappa, participant-bootstrap CIs.
- `csv_hr_vs_qrs.csv`: per participant (and pooled by group), agreement of the HR column of `quality-hr-ann.csv` with the QRS-derived HR, unshifted and with a 54-row shift.
- `bland_altman_hr.png`: Bland-Altman plots of HR, all records with a camera HR (left) and approved records (right).
- `abs_hr_error_by_participant.png`: boxplots of the absolute HR error of approved records, one box per participant, every record drawn as a dot, symlog axis.

## Analysis decisions

1. Reference HR. The HR of every record is the median of 60/RR computed from the QRS annotations (`.qrs`, 1000 Hz time base), which is the definition given for the reference HR in the dataset description, and not the `HR` column of `quality-hr-ann.csv`. Reason: for participants 100 to 141 the CSV column agrees with the QRS-derived HR within 1 bpm in 99.9 % of records (3036 records), but for participants 142 to 149 only in 7.9 % (852 records, differences up to 87 bpm). Compared with the QRS HR of the record 54 rows earlier in the file, 93.5 % of those rows agree within 1 bpm, which is consistent with the column being offset by 54 rows for these participants. An independent R-peak detection on the ECG of a sample of these records and the dominant frequency of their PPG agreed with the QRS annotations, not with the CSV column (checked during data inspection, not part of this script). See `csv_hr_vs_qrs.csv`. The main results use all participants, and a sensitivity analysis excludes participants 142 to 149.
2. Dataset quality label. Used as provided. Its alignment for participants 142 to 149 could not be confirmed, so every result that depends on it is reported separately for participants 100 to 141 and 142 to 149.
3. Header layouts. 3840 records (112001 on) have a standard header with three signals (R, G, B intensity) of 300 samples. The 48 records of version 1.0.0 (100001 to 111004) have a header that declares 300 signals of one sample each (signals and samples swapped). `wfdb` reads them as an array of shape (1, 300), which is the single PPG signal in sample order. Per the dataset description this is the red channel and it was inverted (values are negative), so it is negated to intensity before the pipeline. The ECG headers of these records have the same layout and are not used, since the reference comes from the `.qrs` files.
4. Channel and polarity. As in the camppg video pipeline (`camppg.analyze_rgb`), each available channel is a candidate unless it is flat or more than 50 % of its samples are within 1 unit of 0 or 255, the candidate with the highest autocorrelation SQI is analysed, and beats are the minima of light intensity (peaks of the inverted signal). Chosen channels (primary): R 1572, G 1319, B 848, none 149.
5. Quality gate on 10 s records. The camppg quality gate drops beats within 2 s of the ends and needs SQI >= 0.5, valid-RR fraction >= 0.85 and at least 10 valid intervals. The primary configuration keeps the camppg 2 s edge (6 s of beats) and its SQI and valid-fraction thresholds. Ten intervals do not fit in 6 s below 100 bpm, so the minimum number of valid intervals is lowered to 5. This is the lowest minimum the 2 s edge allows: the shortest Welltory capture (20 s, 16 s of beats) needed 10 intervals, i.e. 0.63 per s, and 6 s x 0.63 = 3.8, but `hrv_metrics` returns an HR only with at least 5 valid intervals. Five intervals need about 6 beats in 6 s, so records with an HR below about 60 bpm can fail for this reason alone. With a 10 s signal the SQI is computed on one window covering the whole record. Sensitivity configuration `edge1`: 1 s edge (8 s of beats) with the same 5-interval minimum.
6. Camera HR = 60000 / mean of the valid RR intervals (as in the camppg pipeline). Records with fewer than 5 valid intervals have no camera HR and fail the gate. They are counted in `n_without_estimate` and in the pass fractions, and they cannot enter the agreement statistics.
7. Statistics. Bland and Altman bias and 95 % limits of agreement, MAE. Records of one participant are not independent, so all CIs come from a bootstrap over participants. The limits of agreement are computed over pooled records without modelling repeated measures.
8. HRV. RMSSD and SDNN of 10 s (about 10 intervals) are not computed, because 10 s is too short for them to be meaningful.

## Key numbers (primary configuration, reference HR from QRS)

| Population | Subset | Records | Participants | No camera HR | Bias (95 % CI) | SD diff | 95 % LoA (CI of lower; upper) | MAE (95 % CI) | Within 5 bpm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | all_with_estimate | 1141 | 50 | 2747 | 1.1 (-0.5 to 3.2) | 14.6 | -27.6 to 29.8 (-32.7 to -23.1; 24.1 to 37.7) | 8.2 (6.6 to 10.3) | 58.6 % |
| all | gate_pass | 486 | 45 | 0 | 0.4 (-0.3 to 1.1) | 6.6 | -12.4 to 13.3 (-16.3 to -9.5; 10.3 to 17.1) | 3.5 (2.7 to 4.7) | 82.3 % |
| all | gate_fail_with_estimate | 655 | 49 | 2747 | 1.5 (-1.2 to 4.7) | 18.5 | -34.7 to 37.7 (-39.5 to -29.5; 30.2 to 46.6) | 11.8 (10.2 to 13.8) | 41.1 % |
| all | gate_pass_rest | 400 | 43 | 0 | 0.2 (-0.5 to 0.8) | 5.4 | -10.5 to 10.8 (-14.4 to -7.1; 7.7 to 14.6) | 3.0 (2.3 to 4.1) | 84.0 % |
| all | gate_pass_rest_finger | 317 | 28 | 0 | 0.1 (-0.6 to 0.8) | 5.3 | -10.3 to 10.6 (-15.0 to -6.3; 6.6 to 15.3) | 2.8 (2.0 to 4.0) | 86.4 % |
| all | gate_pass_finger | 391 | 28 | 0 | 0.1 (-0.8 to 0.7) | 5.9 | -11.4 to 11.6 (-16.0 to -8.3; 8.6 to 15.5) | 3.1 (2.3 to 4.3) | 84.9 % |
| all | gate_pass_ear | 95 | 17 | 0 | 1.8 (-0.3 to 4.0) | 8.7 | -15.3 to 18.9 (-22.3 to -9.7; 12.2 to 27.4) | 5.2 (3.4 to 8.3) | 71.6 % |
| excl_142_149 | all_with_estimate | 822 | 42 | 2214 | 1.6 (-0.6 to 4.4) | 16.0 | -29.7 to 33.0 (-34.6 to -24.6; 25.9 to 41.7) | 9.0 (7.0 to 11.3) | 58.4 % |
| excl_142_149 | gate_pass | 327 | 37 | 0 | 0.6 (-0.3 to 1.8) | 6.8 | -12.8 to 14.0 (-17.9 to -9.0; 9.9 to 19.5) | 3.4 (2.5 to 5.0) | 84.4 % |
| subj_100_141 | label_good | 389 | 39 | 245 | 0.9 (0.5 to 1.6) | 4.9 | -8.6 to 10.5 (-13.1 to -5.5; 7.0 to 15.9) | 2.7 (2.2 to 3.7) | 85.1 % |
| subj_100_141 | label_poor | 433 | 35 | 1969 | 2.3 (-1.9 to 6.9) | 21.6 | -40.0 to 44.5 (-45.4 to -33.7; 34.6 to 54.6) | 14.6 (12.3 to 17.3) | 34.4 % |
| subj_100_141 | gate_pass_and_label_good | 254 | 32 | 0 | 0.4 (0.1 to 0.8) | 2.6 | -4.6 to 5.4 (-5.8 to -3.7; 4.5 to 6.8) | 1.8 (1.5 to 2.4) | 94.1 % |
| subj_142_149 | all_with_estimate | 319 | 8 | 533 | -0.4 (-2.6 to 1.2) | 10.1 | -20.3 to 19.5 (-27.7 to -14.1; 14.2 to 25.5) | 6.2 (4.3 to 8.9) | 59.2 % |
| subj_142_149 | gate_pass | 159 | 8 | 0 | 0.1 (-2.4 to 0.9) | 6.0 | -11.7 to 11.9 (-18.8 to -8.1; 9.4 to 15.1) | 3.6 (2.6 to 6.0) | 78.0 % |
| subj_142_149 | label_good | 116 | 8 | 80 | -0.5 (-2.4 to 0.6) | 5.6 | -11.5 to 10.5 (-17.5 to -6.9; 7.2 to 15.2) | 3.8 (2.3 to 6.8) | 75.0 % |
| subj_142_149 | label_poor | 203 | 8 | 453 | -0.4 (-3.0 to 2.1) | 12.0 | -23.9 to 23.2 (-32.0 to -16.7; 16.5 to 30.1) | 7.6 (5.7 to 10.4) | 50.2 % |
| subj_142_149 | gate_pass_and_label_good | 73 | 7 | 0 | 0.6 (-1.1 to 2.5) | 3.9 | -7.2 to 8.3 (-13.8 to -3.7; 4.8 to 15.3) | 2.6 (1.6 to 6.2) | 84.9 % |

Approved records (primary, all participants): median absolute HR error 1.7 bpm (IQR 0.7 to 3.5), 11 of 486 records with an error above 20 bpm. With `ref_hr_mean_rr` as reference: bias 0.5 bpm, MAE 3.4 bpm.

Pass fraction of our quality gate (primary), with participant-bootstrap 95 % CI:

- all, none = all: 486/3888 = 12.5 % (8.0 to 17.5 %), 50 participants
- all, site = ear: 95/1962 = 4.8 % (2.9 to 7.1 %), 20 participants
- all, site = finger: 391/1926 = 20.3 % (12.6 to 29.2 %), 30 participants
- all, motion = 0 (rest): 400/2724 = 14.7 % (9.6 to 20.5 %), 50 participants
- all, motion = 1 (higher pressure): 15/144 = 10.4 % (5.6 to 15.8 %), 38 participants
- all, motion = 2 (moving on lens): 14/144 = 9.7 % (3.5 to 17.4 %), 38 participants
- all, motion = 2;3 (moving on lens; walking): 1/12 = 8.3 % (0.0 to 25.0 %), 12 participants
- all, motion = 3 (walking): 7/144 = 4.9 % (0.7 to 10.4 %), 38 participants
- all, motion = 4 (coughing): 14/144 = 9.7 % (3.5 to 16.7 %), 38 participants
- all, motion = 5 (laughing): 15/144 = 10.4 % (4.1 to 17.8 %), 38 participants
- all, motion = 6 (changing light): 5/288 = 1.7 % (0.3 to 3.7 %), 38 participants
- all, motion = 7 (talking): 15/144 = 10.4 % (4.8 to 17.1 %), 38 participants
- all, label_good = False: 159/3058 = 5.2 % (3.4 to 7.5 %), 49 participants
- all, label_good = True: 327/830 = 39.4 % (28.5 to 48.8 %), 50 participants
- all, layout = rgb: 468/3840 = 12.2 % (7.7 to 17.3 %), 38 participants
- all, layout = v1_single_inverted: 18/48 = 37.5 % (22.9 to 50.1 %), 12 participants
- excl_142_149, none = all: 327/3036 = 10.8 % (6.5 to 15.9 %), 42 participants
- excl_142_149, site = ear: 95/1962 = 4.8 % (2.9 to 7.1 %), 20 participants
- excl_142_149, site = finger: 232/1074 = 21.6 % (12.8 to 33.5 %), 22 participants
- excl_142_149, motion = 0 (rest): 270/2128 = 12.7 % (8.0 to 18.3 %), 42 participants
- excl_142_149, motion = 1 (higher pressure): 10/112 = 8.9 % (3.5 to 15.5 %), 30 participants
- excl_142_149, motion = 2 (moving on lens): 8/112 = 7.1 % (2.5 to 12.7 %), 30 participants
- excl_142_149, motion = 2;3 (moving on lens; walking): 1/12 = 8.3 % (0.0 to 25.0 %), 12 participants
- excl_142_149, motion = 3 (walking): 6/112 = 5.4 % (0.0 to 12.5 %), 30 participants
- excl_142_149, motion = 4 (coughing): 11/112 = 9.8 % (3.4 to 18.5 %), 30 participants
- excl_142_149, motion = 5 (laughing): 10/112 = 8.9 % (2.5 to 17.5 %), 30 participants
- excl_142_149, motion = 6 (changing light): 2/224 = 0.9 % (0.0 to 2.3 %), 30 participants
- excl_142_149, motion = 7 (talking): 9/112 = 8.0 % (3.6 to 13.0 %), 30 participants
- excl_142_149, label_good = False: 73/2402 = 3.0 % (2.2 to 4.0 %), 41 participants
- excl_142_149, label_good = True: 254/634 = 40.1 % (29.7 to 49.9 %), 42 participants
- excl_142_149, layout = rgb: 309/2988 = 10.3 % (6.1 to 15.6 %), 30 participants
- excl_142_149, layout = v1_single_inverted: 18/48 = 37.5 % (22.9 to 50.1 %), 12 participants

Per participant (primary): median pass fraction 9.3 %, range 0.0 to 75.0 %. Participants with no approved record: 105, 109, 113, 117, 119.

Our gate against the dataset quality label:

| Config | Participants | Records | TP | FN | TN | FP | Sensitivity (95 % CI) | Specificity (95 % CI) | PPV | Kappa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | 100-141 | 3036 | 254 | 380 | 2329 | 73 | 40.1 % (29.7 to 49.9) | 97.0 % (96.0 to 97.8) | 77.7 % | 0.45 |
| primary | 142-149 | 852 | 73 | 123 | 570 | 86 | 37.2 % (16.9 to 58.6) | 86.9 % (78.4 to 93.1) | 45.9 % | 0.26 |
| edge1 | 100-141 | 3036 | 295 | 339 | 2306 | 96 | 46.5 % (34.2 to 55.5) | 96.0 % (94.8 to 97.0) | 75.4 % | 0.50 |
| edge1 | 142-149 | 852 | 74 | 122 | 559 | 97 | 37.8 % (17.5 to 56.7) | 85.2 % (77.2 to 91.2) | 43.3 % | 0.24 |

Sensitivity configuration `edge1` (1 s edge): pass 562/3888 = 14.5 %, approved records bias -2.3 bpm, LoA -24.8 to 20.1 bpm, MAE 5.4 bpm (n = 562); approved resting records MAE 4.3 bpm (n = 457).

## Check of the version-1.0.0 records

With the camppg channel rule, 33 of the 48 records yield a camera HR and 18 pass the gate (the red channel sits near 255 and is excluded as clipped in 7 records). As a decoding check only, the same records were run without the clipping exclusion: 38 yield an HR, the median absolute difference to the ECG HR is 1.8 bpm and 31 are within 5 bpm (22 would pass the gate, and among them the median absolute difference is 0.9 bpm). This shows that the decoded signal and its polarity give a coherent HR. The check is not used in any result.

## Limitations

- Records last 10 s, so only HR is evaluated. HRV metrics and the camppg gate as specified for longer captures do not apply; the interval minimum of the gate is lowered for 10 s (decision 5).
- The phone model is not given per record, so no breakdown by device is possible. Site and motion codes are reported instead.
- 2534 of 3888 records (65.2 %) are not resting fingertip captures (ear, or a motion code other than rest), so the all-records numbers describe a harder setting than the capture the monitor assumes. The `gate_pass_rest_finger` subset (approved, rest, fingertip) is the closest to that use, followed by `gate_pass_rest` and `gate_pass_finger`.
- The reference HR is the median of 60/RR over the whole ECG segment, while the camera HR uses the mean interval over the beats inside the PPG span (edges dropped). Part of the difference is this definition, not measurement error (`ref_hr_mean_rr` is kept for comparison).
- The CSV HR column of participants 142 to 149 was replaced by the QRS-derived HR, and the alignment of their quality label could not be confirmed (decisions 1 and 2).
- Limits of agreement pool records of the same participant; the bootstrap CIs account for clustering but the limits themselves do not separate within- and between-participant variance.
- The gate thresholds come from the camppg pipeline and were not tuned on this dataset. The primary configuration keeps the camppg 2 s edge and lowers only the interval minimum, to the lowest value that yields an HR; the `edge1` configuration (1 s edge) is reported to show the effect of the edge.

