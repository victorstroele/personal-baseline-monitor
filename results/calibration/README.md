# Calibration: null false-alarm rates on simulated noise

Written by `python3 scripts/validate_calibration.py --out-dir results/calibration` (about 3 min on two
cores, no real data, fixed seeds, see the script's docstring for every parameter). `--parts` runs a
subset (1 to 6).

| File | Part | Content |
| --- | --- | --- |
| `null_rate_by_history_fixed_tau.csv` | 1 | Point rule with fixed tau 3 on i.i.d. Gaussian noise, rate by number of values in the baseline (300 series of 120 periods, window 60, seed 7) |
| `null_rates_ar1.csv` | 2 | Alerts per 30 periods (point rule and CUSUM) on Gaussian AR(1) noise, phi 0, 0.3, 0.6 and 0.84, W = 30, fixed, calibrated and calibrated with AR(1) innovations (200 series of 150 periods, seed 11). Table 4 |
| `null_rate_by_exact_history.csv` | 3 | Point rule without regime test, fixed tau 3 and calibrated nominal tau 3, rate for every history size h = 7 to 60 (100,000 series of 200 periods per rule, window 60, seed 20261211), with Wilson 95 % intervals |
| `null_rate_by_history_bins.csv` | 3 | The same grouped in the bins of Figure 1a |
| `null_rate_steady_state.csv` | 3 | Rates with a full window of 30 and of 60 |
| `phi_estimator.csv` | 4 | Distribution of the detector's lag-1 estimator on AR(1) noise (300 series of 150 periods per phi, seed 20261213) |
| `cusum_arl.csv` | 5 | In-control run length of the CUSUM from an empty history (2,000 series per cell, seed 20261214). Table 5 |
| `engine_check.csv` | 6 | Divergences between the vectorised engine `scripts/nullsim.py` and the detector (all zero) |

The calibration table itself is `src/pbdetect/tau_calibration.json`, written by
`python3 scripts/make_tau_calibration.py` (3,000,000 draws per history size, seed 20261202, about 6 min).
