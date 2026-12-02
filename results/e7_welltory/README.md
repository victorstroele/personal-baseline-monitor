# E7: camera PPG against a chest-strap reference (Welltory PPG dataset)

Date of run: 2026-11-29

Command (run from the repository root):

```
python3 -I scripts/run_e7_welltory.py --data <DATA_DIR>/welltory-ppg-dataset/data --out results/e7_welltory
```

Input: `<DATA_DIR>/welltory-ppg-dataset/data` (Welltory PPG dataset, 21 recordings `subject_01` to `subject_21`, `PPG.csv` with frame time in ms and per-frame R, G, B means, `RR.txt` with RR intervals in ms from a Polar H10 strap; CC0). The dataset README states 13 healthy volunteers aged 25 to 35, one or two recordings each, on their own Android phones. The mapping of recordings to volunteers is not provided. The data were only read (Python started with `-I`), never modified.

Code: `src/camppg/` (pipeline, alignment, comparison) and this script `scripts/run_e7_welltory.py`. Tests: `PYTHONPATH=src python3 -m pytest -q tests/test_camppg.py` (synthetic fixtures only).

## Files

- `per_recording.csv`: one row per recording, time-base variant (`raw`, `dejitter`) and capture duration (`20`, `30`, `45`, `60`, `full`). Camera metrics (`cam_*`), quality indices and gate verdict, reference metrics and errors for the nominal window (`ref_nominal_*`, `err_nominal_*`) and for the aligned window (`ref_aligned_*`, `err_aligned_*`, empty when alignment is not reliable), alignment diagnostics, and for `full` rows the beat-to-beat statistics (`rr_*`, `matched_*`, `rmssd_white_noise_model`) and the reference sensitivity columns (`ref_n_flagged_by_cleaning`, `ref_cleaned_*`). Errors are camera minus reference.

- `summary.csv`: agreement by variant, window (`nominal`, `aligned`), duration, subset (`all`, `gate_pass` for captures that pass the gate at that duration, `gate_pass_all_durations` for recordings that pass at all five durations) and metric (`hr`, `rmssd`, `sdnn`, `pnn50`): number of recordings, mean error (equal to the Bland-Altman bias), SD of the differences, 95 % limits of agreement (bias +/- 1.96 SD), MAE, median absolute error, mean reference value and percentile bootstrap 95 % CI of bias and MAE (2000 resamples of recordings, seed 20261129). Rows with `metric = rr_interval` pool the beat-to-beat interval errors of the reliably aligned recordings (CI from a bootstrap over recordings).

- `quality_gate.csv`: number and fraction of captures that pass the gate, by variant and duration, with the failing recordings.

- `beat_to_beat_pairs.csv`: every matched pair of camera and reference intervals (reliably aligned recordings, full length, both variants). Not included in the public repository (beat-level intervals of the third-party recordings); the command above regenerates it.

- `timestamp_diagnostics.csv`: reference-free description of each recording's frame time base (see the decision on timestamps below).

- `bland_altman_hr_rmssd_full.png`: Bland-Altman plots of mean HR and RMSSD, full recording, primary variant, nominal (recording-level) comparison. Filled dots passed the quality gate, open dots failed it. Lines show the bias and the 95 % limits of agreement over all recordings.

- `rmssd_abs_error_by_duration.png`: boxplots (dots are recordings, whiskers 1.5 IQR) of the absolute RMSSD error by capture duration, nominal window, primary variant, for all recordings and for the recordings that pass the gate at every duration (same recordings in every box).

- `rr_error_by_recording.png`: boxplots of beat-to-beat interval error per reliably aligned recording, primary variant.

## Analysis decisions

1. Pipeline. The fingertip-video pipeline of `src/camppg/`: cubic-spline resampling of each channel to 200 Hz on the frame timestamps, linear detrend, zero-phase Butterworth band-pass of order 3 (0.7 to 3.5 Hz), beats as peaks of the inverted signal (minimum distance 60 / min(1.6 x dominant rate, 200 bpm) s, prominence 0.3 SD, parabolic refinement), beats within 2 s of either end dropped, RR intervals kept when inside 300 to 1500 ms and within 20 % of the running median of 5 intervals, and intervals that overlap a frame gap longer than 150 ms marked invalid. Frames less than 5 ms apart are merged. HRV uses valid intervals and successive differences only between valid neighbours. These parameters are the defaults of `src/camppg/` and none was tuned against the reference.

2. Channel choice. Each of R, G and B is a candidate unless it is flat or has more than 50 % of frames within 1 unit of 0 or 255 (clipped). The candidate with the highest autocorrelation SQI (median over 10 s windows, 5 s step, of the highest autocorrelation peak at lags of 0.3 to 1.5 s) is analysed. The chosen channel is in the `channel` column. In `subject_20` and `subject_21` the red channel is saturated (mean 255.0 and 254.9) and green is used. In many recordings green and blue are close to 0 and are excluded as clipped.

3. Quality gate. Pass when SQI >= 0.5, valid-RR fraction >= 0.85 and at least 10 valid intervals. These thresholds are the pipeline defaults and were not tuned against the reference. The gate is evaluated separately for each capture duration.

4. Reference. `RR.txt` is used as recorded, without cleaning, because the Polar H10 is the reference. Applying the camera's cleaning rule to the reference would flag 3 interval(s) in total (subject_01, RMSSD 127.0 ms as recorded and 120.1 ms cleaned). The cleaned reference RMSSD and SDNN are kept in `ref_cleaned_*` as a sensitivity check.

5. Recording-level comparison (`window = nominal`, `duration = full`). `RR.txt` has no timestamps, so the camera metrics of the whole recording are compared with the metrics of the whole `RR.txt`. The two series do not cover exactly the same heartbeats (camera beats within 2 s of the ends are dropped and the first strap beat lies 0.2 to 2.9 s before the start of the camera series according to the alignment offsets `align_offset_s`, which also contain the pulse arrival delay).

6. Capture duration. A capture of N s (N = 20, 30, 45, 60) is simulated by keeping the frames of the first N s and running the whole pipeline on them, edges included, so a 20 s capture yields beats from about 2 to 18 s. Nominal window: compared with the reference intervals that end within the first N s of the cumulative reference time, assuming both series start together. Aligned window: compared with the reference intervals whose two beats fall inside the camera's beat-search span after alignment (same heartbeats).

7. Alignment. Camera beat times are matched to reference beat times (cumulative RR) by a grid search of the offset between -15 and +15 s in 10 ms steps, minimising the mean capped (150 ms) distance from each camera beat to the nearest shifted reference beat, followed by one refinement with the median residual. The offset absorbs the pulse arrival delay from the R peak to the fingertip. An alignment is reliable when at least 80 % of the camera beats inside the reference span have a partner within 150 ms, the median absolute residual is at most 40 ms and the best cost is at least 1.5 times lower than the best cost of any offset more than 0.3 s away. These criteria were in the code before the comparison was run and were not changed. The full-length alignment of each recording is reused for its shorter captures. Beat-to-beat interval error uses pairs of consecutive camera beats matched to consecutive reference beats, and only camera intervals marked valid.

   Excluded from beat-to-beat and aligned-window analyses because the alignment is not reliable (primary variant): subject_14. `subject_14` has matched fraction 0.79, residual MAD 12.9 ms and contrast 1.37, and its camera capture failed the gate (low valid-RR fraction). It stays in the recording-level (nominal) comparison. Recordings without camera HRV at full length: none.

8. Timestamps. The primary variant (`raw`) uses the recorded frame times, as the pipeline was specified. Recordings with very irregular frame times were examined without using the reference (`timestamp_diagnostics.csv`). In 9 of 21 recordings (subject_01, subject_02, subject_03, subject_08, subject_09, subject_12, subject_13, subject_18, subject_19) more than 1 % of frame steps are shorter than 20 ms (local jitter SD 6.8 to 17.2 ms), and the median frame-to-frame change after a short step is about as large as after a nominal step (`dx_ratio_short` 0.77 to 1.04). At the same time the change over two frames is about twice the change over one frame (`dx_ratio_lag2` 1.81 to 3.32), so the change is dominated by the pulse and not by noise. The change therefore grows with the number of frames elapsed but not with the recorded time step, which indicates that these timestamps mark frame delivery rather than exposure. In the recordings with regular timestamps and dropped frames, a recorded double step does carry about twice the change (`dx_ratio_double` 1.92 to 2.00). A second variant (`dejitter`) therefore replaces the timestamps by a running median (9 frames) of their residual from a regular grid. On the recordings with regular timestamps it moves no frame by more than 3 ms (integer-ms rounding of the recorded times), and on the jittery ones it moves frames by up to 69 ms. This variant is a post hoc sensitivity analysis, not the primary result. Its window was not varied against the reference.

9. Statistics. Bias and limits of agreement follow Bland and Altman (mean difference +/- 1.96 SD of the differences). Bootstrap intervals resample recordings and treat them as independent, which is optimistic because 8 of the 13 volunteers contributed two recordings and the mapping is unknown.

## Key numbers (primary variant `raw`)

Quality gate pass fraction by capture duration: 20 s 14/21 (67 %), 30 s 14/21 (67 %), 45 s 16/21 (76 %), 60 s 18/21 (86 %), full 17/21 (81 %).

Full recording, recording-level comparison (nominal window), all 21 recordings unless stated:

| Metric | Subset | n | Bias | 95 % LoA | MAE (95 % CI) | Mean reference |
| --- | --- | --- | --- | --- | --- | --- |
| hr (bpm) | all | 21 | 0.0 | -1.4 to 1.4 | 0.6 (0.4 to 0.8) | 73.2 |
| hr (bpm) | gate_pass | 17 | -0.3 | -1.1 to 0.6 | 0.4 (0.3 to 0.5) | 74.8 |
| rmssd (ms) | all | 21 | 13.7 | -12.7 to 40.1 | 14.5 (9.2 to 19.9) | 49.1 |
| rmssd (ms) | gate_pass | 17 | 9.7 | -11.9 to 31.4 | 10.8 (6.3 to 15.5) | 45.4 |
| sdnn (ms) | all | 21 | 5.7 | -12.1 to 23.5 | 7.9 (5.0 to 11.3) | 61.2 |
| sdnn (ms) | gate_pass | 17 | 2.9 | -10.0 to 15.8 | 5.7 (3.8 to 7.6) | 57.3 |
| pnn50 (%) | all | 21 | 9.5 | -8.1 to 27.2 | 9.7 (6.3 to 13.7) | 26.8 |
| pnn50 (%) | gate_pass | 17 | 7.9 | -5.7 to 21.4 | 8.0 (5.1 to 11.4) | 24.4 |

MAE of RMSSD (ms) by capture duration:

| Window | Subset | 20 s | 30 s | 45 s | 60 s | full |
| --- | --- | --- | --- | --- | --- | --- |
| nominal | all | 20.6 (n=21) | 23.8 (n=21) | 19.0 (n=21) | 18.8 (n=21) | 14.5 (n=21) |
| nominal | gate_pass | 7.9 (n=14) | 14.2 (n=14) | 15.0 (n=16) | 15.2 (n=18) | 10.8 (n=17) |
| nominal | gate_pass_all_durations | 8.4 (n=13) | 10.6 (n=13) | 10.1 (n=13) | 10.5 (n=13) | 8.4 (n=13) |
| aligned | all | 19.8 (n=20) | 23.6 (n=20) | 18.0 (n=20) | 18.1 (n=20) | 14.2 (n=20) |
| aligned | gate_pass | 7.5 (n=14) | 14.4 (n=14) | 14.7 (n=16) | 15.2 (n=18) | 10.9 (n=17) |
| aligned | gate_pass_all_durations | 7.5 (n=13) | 10.2 (n=13) | 9.3 (n=13) | 10.2 (n=13) | 8.2 (n=13) |

Bias [95 % limits of agreement] of RMSSD (ms) by capture duration:

| Window | Subset | 20 s | 30 s | 45 s | 60 s | full |
| --- | --- | --- | --- | --- | --- | --- |
| nominal | all | 19.1 [-31.7, 69.9] | 23.0 [-32.9, 79.0] | 17.8 [-20.3, 56.0] | 17.9 [-15.6, 51.4] | 13.7 [-12.7, 40.1] |
| nominal | gate_pass | 5.9 [-11.8, 23.5] | 13.0 [-22.8, 48.8] | 13.5 [-23.6, 50.7] | 14.2 [-15.4, 43.9] | 9.7 [-11.9, 31.4] |
| nominal | gate_pass_all_durations | 6.4 [-11.6, 24.3] | 9.3 [-15.5, 34.2] | 8.3 [-18.2, 34.7] | 9.2 [-17.6, 35.9] | 7.0 [-13.9, 27.9] |
| aligned | all | 19.0 [-33.6, 71.6] | 23.2 [-34.6, 80.9] | 17.5 [-21.7, 56.7] | 17.5 [-16.8, 51.8] | 13.5 [-13.1, 40.2] |
| aligned | gate_pass | 6.8 [-11.7, 25.3] | 13.7 [-25.6, 53.1] | 14.0 [-24.7, 52.7] | 14.5 [-16.0, 45.0] | 10.0 [-11.6, 31.6] |
| aligned | gate_pass_all_durations | 6.8 [-12.5, 26.0] | 9.5 [-15.4, 34.3] | 8.4 [-17.8, 34.6] | 9.2 [-17.7, 36.0] | 7.1 [-13.8, 28.0] |

Beat-to-beat interval error, full length, 20 reliably aligned recordings, 1734 valid matched intervals: bias -0.1 ms, 95 % LoA -41.6 to 41.4 ms, MAE 12.4 ms (95 % CI 9.2 to 16.6).

Where the RMSSD error comes from (full length, reliably aligned recordings, primary variant). Aligned-window bias of RMSSD: 13.5 ms. On the same matched heartbeats only (`matched_cam_rmssd` against `matched_ref_rmssd`) the camera RMSSD exceeds the reference by 10.1 ms on average. If the reference were observed through independent beat-time noise with the interval-error SD measured in each recording, RMSSD would rise to sqrt(RMSSD_ref^2 + 3 SD_err^2) (`rmssd_white_noise_model`), an average excess of 12.6 ms. Random beat-timing error of the measured size is therefore enough to explain the overestimation on matched beats. The rest of the recording-level error comes mainly from a few camera intervals outside the matched set that pass the 20 % cleaning rule. Example: in `subject_02` the largest successive difference between valid camera intervals is 340 ms against 123 ms in the reference, and the camera RMSSD is 50.0 ms over the recording against 35.3 ms on matched beats (reference 26.2 ms). The quality gate does not catch such isolated beats. The cleaning rule was not changed after this was seen.

Sensitivity, `dejitter` variant, full length, nominal window, all recordings: hr bias 0.0, MAE 0.6, rmssd bias 13.4, MAE 14.3, sdnn bias 6.4, MAE 8.7, pnn50 bias 8.6, MAE 8.7. Gate pass at full length: 18/21.

## Limitations

- 21 recordings from 13 volunteers aged 25 to 35 at rest, own Android phones. No information on phone model, lighting or posture, and no mapping of recordings to volunteers, so recordings are treated as independent.

- The camera gives pulse-to-pulse intervals at the fingertip and the strap gives R-to-R intervals. Part of the interval disagreement is physiological (beat-to-beat variation of the pulse arrival time) and cannot be separated from measurement error with this data.

- Frame rate is about 30 fps, and in 9 of 21 recordings the recorded frame times appear to be delivery times. Only one fiducial point (systolic peak of the inverted signal) was evaluated. Other fiducials (pulse foot, maximum slope) were not tried, to avoid choosing a method on the same 21 recordings used to report the error.

- Shorter captures are the first N s of longer recordings, not independent captures.

- The comparison with the smallest detectable deviation from E2 is not done here, since E2 has no real-data results yet.

## Error by timestamp regularity

Command: `python3 -I scripts/e7_timestamp_split.py --results results/e7_welltory`

Input: the `per_recording.csv` and `timestamp_diagnostics.csv` files above, full-length recordings, nominal window. Output: `rmssd_error_by_timestamp_regularity.csv`. A recording is irregular when more than 1% of its frame steps are shorter than 20 ms (`short_step_frac > 0.01`), the criterion used in this README. The split changes no pipeline parameter.
