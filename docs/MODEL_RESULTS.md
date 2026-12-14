# Model results (real dataset)

Generated from model cards by `scripts/export_model_report.py`. All metrics are out-of-sample under time-ordered validation.

## DNF survival model (Cox PH, race distance)  (`dnf/cox_any`)

*Research question:* How does retirement risk evolve over race distance, and which pre-race factors shift it?  
*Target:* Time (fraction of race distance) to retirement; finishers right-censored  
*Architecture:* Kaplan-Meier + Cox proportional hazards (lifelines, L2 penalty 0.05)  
*Baseline:* Concordance 0.5 = random ordering of risk  
*Validation:* Train seasons < 2026, test season 2026 (concordance index).  
*Data:* {'rows': 5493, 'events': 861, 'seasons': [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]}  
*Trained:* 2026-11-05T19:55:10+00:00

* **test_season**: `2026`
* **any_dnf**: `{'c_index_test': 0.6523642732049036, 'summary': [{'covariate': 'grid', 'coef': 0.0281, 'exp(coef)': 1.0285, 'p': 0.0}, {'covariate': 'con_dnf_rate_l20', 'coef': 1.0752, 'exp(coef)': 2.9307, 'p': 0.0006}, {'covariate': 'drv_dnf_rate_l10', 'coef': 0.0565, 'exp(coef)': 1.0581, 'p': 0.8171}, {'covariate': 'circuit_dnf_prior', 'coef': 1.0791, 'exp(coef)': 2.9422, 'p': 0.0368}, {'covariate': 'drv_starts_log', 'coef': -0.0827, 'exp(coef)': 0.9206, 'p': 0.0017}]}`
* **mechanical**: `{'seasons': [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022], 'test_season': 2022, 'c_index_test': 0.5008667657256067, 'summary': [{'covariate': 'grid', 'coef': 0.0228, 'exp(coef)': 1.023, 'p': 0.0041}, {'covariate': 'con_dnf_rate_l20', 'coef': 0.8157, 'exp(coef)': 2.2608, 'p': 0.0494}, {'covariate': 'drv_dnf_rate_l10', 'coef': 0.1685, 'exp(coef)': 1.1835, 'p': 0.6022}, {'covariate': 'circuit_dnf_prior', 'coef': 0.7136, 'exp(coef)': 2.0413, 'p': 0.3182}, {'covariate': 'drv_starts_log', 'coef': -0.0694, 'exp(coef)': 0.9329, 'p': 0.0887}]}`
* **incident**: `{'seasons': [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022], 'test_season': 2022, 'c_index_test': 0.5437033653114055, 'summary': [{'covariate': 'grid', 'coef': 0.0233, 'exp(coef)': 1.0235, 'p': 0.0083}, {'covariate': 'con_dnf_rate_l20', 'coef': 0.4868, 'exp(coef)': 1.6271, 'p': 0.2868}, {'covariate': 'drv_dnf_rate_l10', 'coef': 0.3299, 'exp(coef)': 1.3909, 'p': 0.3528}, {'covariate': 'circuit_dnf_prior', 'coef': 0.2605, 'exp(coef)': 1.2975, 'p': 0.746}, {'covariate': 'drv_starts_log', 'coef': 0.01, 'exp(coef)': 1.01, 'p': 0.8303}]}`

Limitations:
* Proportional-hazards assumption is approximate (lap-1 incidents create an early spike).
* Jolpica stores most 2024+ retirements as 'Retired' without a cause; cause-specific models are restricted to seasons with recorded causes.
* Mechanical failures depend on unobserved component usage (power-unit mileage, penalties).

## Lap-time forecasting (next lap & 5-lap horizon)  (`lap_time/next_lap`)

*Research question:* Can sequential and feature-based models predict lap times and tyre degradation using historical F1 timing data?  
*Target:* Lap time of lap t+h (same stint, green flag), modelled as delta to the mean of the last 3 clean laps  
*Architecture:* Selected by validation MAE: lightgbm. Compared: naive, moving average, trend extrapolation, Ridge, Random Forest, LightGBM, XGBoost, ARIMA(1,0,0)+trend, LSTM, GRU, TCN, Transformer.  
*Baseline:* Naive (next lap = last lap), 3-lap moving average, linear trend extrapolation  
*Validation:* Chronological race split: 62 train / 13 validation / 13 test races.  
*Data:* {'races': 88, 'pairs': 302684, 'h1_pairs': 68549, 'test_races': ['2026_07', '2026_08', '2026_09', '2026_10', '2026_11', '2026_12', '2026_13', '2026_14', '2026_15', '2026_16', '2026_17', '2026_18', '2026_19']}  
*Trained:* 2026-11-05T19:54:10+00:00

| model | family | val_mae | test_mae | test_rmse | test_bias | n_test | naive_mae_same_windows | note | test_skill_vs_naive |
|---|---|---|---|---|---|---|---|---|---|
| naive_last_lap | baseline | 0.4156 | 0.4634 | 0.8252 | -0.0259 | 10511 | nan |  | 0.0000 |
| moving_average_3 | baseline | 0.4263 | 0.4718 | 0.7846 | -0.0212 | 10511 | nan |  | -0.0181 |
| linear_trend_extrapolation | baseline | 0.5183 | 0.5769 | 0.9234 | -0.0308 | 10511 | nan |  | -0.2449 |
| ridge | linear | 0.4020 | 0.4513 | 0.7593 | 0.0164 | 10511 | nan |  | 0.0260 |
| random_forest | tree | 0.3826 | 0.4123 | 0.7085 | -0.0174 | 10511 | nan |  | 0.1104 |
| lightgbm | tree | 0.3784 | 0.4041 | 0.7146 | -0.0835 | 10511 | nan |  | 0.1279 |
| xgboost | tree | 0.4290 | 0.4177 | 0.7234 | -0.0553 | 10511 | nan |  | 0.0986 |
| lstm | sequence (PyTorch) | 0.3659 | 0.4028 | 0.7043 | -0.0507 | 9273 | 0.4581 |  | 0.1308 |
| gru | sequence (PyTorch) | 0.3605 | 0.3960 | 0.7080 | -0.1061 | 9273 | 0.4581 |  | 0.1454 |
| tcn | sequence (PyTorch) | 0.3700 | 0.4063 | 0.7094 | -0.0388 | 9273 | 0.4581 |  | 0.1233 |
| transformer | sequence (PyTorch) | 0.3606 | 0.3944 | 0.7037 | -0.0972 | 9273 | 0.4581 |  | 0.1488 |
| arima_1_0_0_trend | statistical | nan | 0.5627 | 0.8724 | -0.0441 | 394 | nan | evaluated on a random sample of test origins | -0.2142 |

Limitations:
* Fuel load is not measured; its effect is absorbed by the lap-number / race-progress features and the pooled model's lap trend (which also contains track evolution).
* Traffic is approximated by the gap to the car ahead at the line; dirty air in corners is not observed.
* Driver intent (tyre management, push laps, lift-and-coast) is unobserved and confounds degradation.
* Weather is a single trackside feed; local conditions and wind are not modelled.
* Wet / intermediate laps are excluded from the forecasting models.

## Driver DNF probability (race-level) (post-qualifying)  (`race_prediction/dnf_post`)

*Research question:* Can driver/constructor reliability history predict retirement?  
*Target:* is_dnf  
*Architecture:* Selected: logreg (candidates: baseline, logreg, random_forest, lightgbm, xgboost)  
*Baseline:* BucketRateBaseline on 'grid'  
*Validation:* Season-based rolling origin: train on seasons < S, test on S for S in [2022, 2023, 2024, 2025, 2026].  
*Data:* {'rows': 5493, 'seasons': [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026], 'races': 271}  
*Trained:* 2026-11-05T19:45:47+00:00

| model | n | positives | base_rate | log_loss | brier | roc_auc | pr_auc | brier_skill | ece |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 2237 | 278 | 0.1243 | 0.3782 | 0.1103 | 0.5706 | 0.1399 | -0.0131 | 0.0444 |
| logreg | 2237 | 278 | 0.1243 | 0.3744 | 0.1092 | 0.5797 | 0.1473 | -0.0038 | 0.0215 |
| random_forest | 2237 | 278 | 0.1243 | 0.3783 | 0.1103 | 0.5673 | 0.1492 | -0.0131 | 0.0324 |
| lightgbm | 2237 | 278 | 0.1243 | 0.3855 | 0.1117 | 0.5541 | 0.1432 | -0.0268 | 0.0383 |
| xgboost | 2237 | 278 | 0.1243 | 0.3824 | 0.1110 | 0.5519 | 0.1448 | -0.0195 | 0.0376 |

Limitations:
* Car performance changes (upgrades, regulation resets such as 2014/2017/2022/2026) are only captured through lagged rolling form; the first races after a reset are hard to predict.
* Grid penalties applied after qualifying are reflected in 'grid' only for post-qualifying predictions.
* Weather forecasts, practice pace and tyre allocation are not used.
* Retirements are rare and largely random; expect low discrimination. Recent Jolpica data records most causes as plain 'Retired', so this model predicts any DNF, not a cause.

## Podium probability (post-qualifying)  (`race_prediction/podium_post`)

*Research question:* Can pre-race information predict which drivers finish on the podium?  
*Target:* podium  
*Architecture:* Selected: logreg (candidates: baseline, logreg, random_forest, lightgbm, xgboost)  
*Baseline:* BucketRateBaseline on 'grid'  
*Validation:* Season-based rolling origin: train on seasons < S, test on S for S in [2022, 2023, 2024, 2025, 2026].  
*Data:* {'rows': 5493, 'seasons': [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026], 'races': 271}  
*Trained:* 2026-11-05T19:44:15+00:00

| model | n | positives | base_rate | log_loss | brier | roc_auc | pr_auc | brier_skill | ece |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 2237 | 333 | 0.1489 | 0.2341 | 0.0692 | 0.9158 | 0.6717 | 0.4537 | 0.0143 |
| logreg | 2237 | 333 | 0.1489 | 0.2163 | 0.0676 | 0.9370 | 0.7128 | 0.4668 | 0.0135 |
| random_forest | 2237 | 333 | 0.1489 | 0.2167 | 0.0675 | 0.9403 | 0.6878 | 0.4669 | 0.0216 |
| lightgbm | 2237 | 333 | 0.1489 | 0.2266 | 0.0709 | 0.9333 | 0.6662 | 0.4405 | 0.0179 |
| xgboost | 2237 | 333 | 0.1489 | 0.2232 | 0.0693 | 0.9346 | 0.6606 | 0.4532 | 0.0162 |

Limitations:
* Car performance changes (upgrades, regulation resets such as 2014/2017/2022/2026) are only captured through lagged rolling form; the first races after a reset are hard to predict.
* Grid penalties applied after qualifying are reflected in 'grid' only for post-qualifying predictions.
* Weather forecasts, practice pace and tyre allocation are not used.

## Podium probability (pre-qualifying)  (`race_prediction/podium_pre`)

*Research question:* Can pre-race information predict which drivers finish on the podium?  
*Target:* podium  
*Architecture:* Selected: logreg (candidates: baseline, logreg, random_forest, lightgbm, xgboost)  
*Baseline:* BucketRateBaseline on 'drv_avg_finish_l5'  
*Validation:* Season-based rolling origin: train on seasons < S, test on S for S in [2022, 2023, 2024, 2025, 2026].  
*Data:* {'rows': 5493, 'seasons': [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026], 'races': 271}  
*Trained:* 2026-11-05T19:43:52+00:00

| model | n | positives | base_rate | log_loss | brier | roc_auc | pr_auc | brier_skill | ece |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 2237 | 333 | 0.1489 | 0.2890 | 0.0905 | 0.8733 | 0.4943 | 0.2858 | 0.0163 |
| logreg | 2237 | 333 | 0.1489 | 0.2582 | 0.0838 | 0.9038 | 0.5876 | 0.3389 | 0.0230 |
| random_forest | 2237 | 333 | 0.1489 | 0.2654 | 0.0845 | 0.9012 | 0.5743 | 0.3332 | 0.0222 |
| lightgbm | 2237 | 333 | 0.1489 | 0.2776 | 0.0896 | 0.8904 | 0.5440 | 0.2931 | 0.0262 |
| xgboost | 2237 | 333 | 0.1489 | 0.2692 | 0.0870 | 0.8965 | 0.5558 | 0.3136 | 0.0151 |

Limitations:
* Car performance changes (upgrades, regulation resets such as 2014/2017/2022/2026) are only captured through lagged rolling form; the first races after a reset are hard to predict.
* Grid penalties applied after qualifying are reflected in 'grid' only for post-qualifying predictions.
* Weather forecasts, practice pace and tyre allocation are not used.

## Points-finish probability (post-qualifying)  (`race_prediction/points_post`)

*Research question:* Can grid and form predict a top-10 finish?  
*Target:* points_finish  
*Architecture:* Selected: logreg (candidates: baseline, logreg, random_forest, lightgbm, xgboost)  
*Baseline:* BucketRateBaseline on 'grid'  
*Validation:* Season-based rolling origin: train on seasons < S, test on S for S in [2022, 2023, 2024, 2025, 2026].  
*Data:* {'rows': 5493, 'seasons': [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026], 'races': 271}  
*Trained:* 2026-11-05T19:44:34+00:00

| model | n | positives | base_rate | log_loss | brier | roc_auc | pr_auc | brier_skill | ece |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 2237 | 1110 | 0.4962 | 0.5030 | 0.1635 | 0.8307 | 0.8129 | 0.3459 | 0.0260 |
| logreg | 2237 | 1110 | 0.4962 | 0.4665 | 0.1503 | 0.8597 | 0.8435 | 0.3989 | 0.0151 |
| random_forest | 2237 | 1110 | 0.4962 | 0.4709 | 0.1512 | 0.8591 | 0.8298 | 0.3951 | 0.0291 |
| lightgbm | 2237 | 1110 | 0.4962 | 0.4747 | 0.1535 | 0.8561 | 0.8353 | 0.3861 | 0.0217 |
| xgboost | 2237 | 1110 | 0.4962 | 0.4745 | 0.1533 | 0.8557 | 0.8346 | 0.3868 | 0.0153 |

Limitations:
* Car performance changes (upgrades, regulation resets such as 2014/2017/2022/2026) are only captured through lagged rolling form; the first races after a reset are hard to predict.
* Grid penalties applied after qualifying are reflected in 'grid' only for post-qualifying predictions.
* Weather forecasts, practice pace and tyre allocation are not used.

## Pole position probability (pre-qualifying)  (`race_prediction/pole_pre`)

*Research question:* Can recent qualifying form predict pole position?  
*Target:* pole  
*Architecture:* Selected: logreg (candidates: baseline, logreg, random_forest, lightgbm, xgboost)  
*Baseline:* BucketRateBaseline on 'drv_quali_pos_l5'  
*Validation:* Season-based rolling origin: train on seasons < S, test on S for S in [2022, 2023, 2024, 2025, 2026].  
*Data:* {'rows': 5471, 'seasons': [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026], 'races': 271}  
*Trained:* 2026-11-05T19:46:03+00:00

| model | n | positives | base_rate | log_loss | brier | roc_auc | pr_auc | brier_skill | top1_accuracy | ece |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 2231 | 111 | 0.0498 | 0.1406 | 0.0406 | 0.8951 | 0.2763 | 0.1404 | 0.3333 | 0.0136 |
| logreg | 2231 | 111 | 0.0498 | 0.1308 | 0.0378 | 0.9121 | 0.3580 | 0.2003 | 0.3874 | 0.0091 |
| random_forest | 2231 | 111 | 0.0498 | 0.1411 | 0.0384 | 0.9004 | 0.3396 | 0.1888 | 0.3604 | 0.0098 |
| lightgbm | 2231 | 111 | 0.0498 | 0.1459 | 0.0410 | 0.8957 | 0.3248 | 0.1338 | 0.3514 | 0.0199 |
| xgboost | 2231 | 111 | 0.0498 | 0.1383 | 0.0395 | 0.8999 | 0.3251 | 0.1652 | 0.3604 | 0.0110 |

Limitations:
* Car performance changes (upgrades, regulation resets such as 2014/2017/2022/2026) are only captured through lagged rolling form; the first races after a reset are hard to predict.
* Grid penalties applied after qualifying are reflected in 'grid' only for post-qualifying predictions.
* Weather forecasts, practice pace and tyre allocation are not used.
* Probabilities are normalised within each race to sum to 1.

## Finishing position (post-qualifying)  (`race_prediction/position_post`)

*Research question:* How accurately can the classified finishing order be predicted?  
*Target:* position_order  
*Architecture:* Selected: ridge (candidates: baseline, ridge, random_forest, lightgbm, xgboost)  
*Baseline:* RankBaseline on 'grid'  
*Validation:* Season-based rolling origin: train on seasons < S, test on S for S in [2022, 2023, 2024, 2025, 2026].  
*Data:* {'rows': 5493, 'seasons': [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026], 'races': 271}  
*Trained:* 2026-11-05T19:45:27+00:00

| model | n | mae | rmse | bias | r2 | spearman_per_race |
|---|---|---|---|---|---|---|
| baseline | 2237 | 3.4354 | 4.9813 | 0.0764 | 0.2739 | 0.6370 |
| ridge | 2237 | 3.1923 | 4.2156 | -0.1325 | 0.4800 | 0.6796 |
| random_forest | 2237 | 3.2417 | 4.2632 | -0.1568 | 0.4681 | 0.6769 |
| lightgbm | 2237 | 3.2643 | 4.3254 | -0.1704 | 0.4525 | 0.6654 |
| xgboost | 2237 | 3.3526 | 4.3950 | 0.0159 | 0.4348 | 0.6505 |

Limitations:
* Car performance changes (upgrades, regulation resets such as 2014/2017/2022/2026) are only captured through lagged rolling form; the first races after a reset are hard to predict.
* Grid penalties applied after qualifying are reflected in 'grid' only for post-qualifying predictions.
* Weather forecasts, practice pace and tyre allocation are not used.

## Finishing position (pre-qualifying)  (`race_prediction/position_pre`)

*Research question:* How accurately can the classified finishing order be predicted?  
*Target:* position_order  
*Architecture:* Selected: ridge (candidates: baseline, ridge, random_forest, lightgbm, xgboost)  
*Baseline:* RankBaseline on 'drv_avg_finish_l5'  
*Validation:* Season-based rolling origin: train on seasons < S, test on S for S in [2022, 2023, 2024, 2025, 2026].  
*Data:* {'rows': 5493, 'seasons': [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026], 'races': 271}  
*Trained:* 2026-11-05T19:45:04+00:00

| model | n | mae | rmse | bias | r2 | spearman_per_race |
|---|---|---|---|---|---|---|
| baseline | 2237 | 3.9061 | 5.3181 | -0.0018 | 0.1724 | 0.5778 |
| ridge | 2237 | 3.5208 | 4.5161 | -0.1747 | 0.4032 | 0.6150 |
| random_forest | 2237 | 3.5842 | 4.5615 | -0.1678 | 0.3911 | 0.6043 |
| lightgbm | 2237 | 3.6191 | 4.6243 | -0.1257 | 0.3742 | 0.5889 |
| xgboost | 2237 | 3.7248 | 4.6983 | 0.0751 | 0.3540 | 0.5824 |

Limitations:
* Car performance changes (upgrades, regulation resets such as 2014/2017/2022/2026) are only captured through lagged rolling form; the first races after a reset are hard to predict.
* Grid penalties applied after qualifying are reflected in 'grid' only for post-qualifying predictions.
* Weather forecasts, practice pace and tyre allocation are not used.

## Qualifying lap-time gap to pole (%) (pre-qualifying)  (`race_prediction/quali_gap_pre`)

*Research question:* Can a driver's qualifying pace (gap to pole, %) be predicted before qualifying?  
*Target:* quali_gap_target  
*Architecture:* Selected: random_forest (candidates: baseline, ridge, random_forest, lightgbm, xgboost)  
*Baseline:* RankBaseline on 'drv_quali_gap_l5'  
*Validation:* Season-based rolling origin: train on seasons < S, test on S for S in [2022, 2023, 2024, 2025, 2026].  
*Data:* {'rows': 5393, 'seasons': [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026], 'races': 270}  
*Trained:* 2026-11-05T19:46:22+00:00

| model | n | mae | rmse | bias | r2 |
|---|---|---|---|---|---|
| baseline | 2191 | 1.0269 | 2.2776 | 0.0110 | -0.0407 |
| ridge | 2191 | 1.0431 | 2.0582 | 0.2264 | 0.1502 |
| random_forest | 2191 | 1.0045 | 2.0496 | 0.2104 | 0.1573 |
| lightgbm | 2191 | 1.1114 | 2.1637 | 0.2759 | 0.0608 |
| xgboost | 2191 | 1.2256 | 2.2731 | 0.4264 | -0.0366 |

Limitations:
* Car performance changes (upgrades, regulation resets such as 2014/2017/2022/2026) are only captured through lagged rolling form; the first races after a reset are hard to predict.
* Grid penalties applied after qualifying are reflected in 'grid' only for post-qualifying predictions.
* Weather forecasts, practice pace and tyre allocation are not used.

## Race winner probability (post-qualifying)  (`race_prediction/win_post`)

*Research question:* Can pre-race information predict the winner of a Grand Prix?  
*Target:* win  
*Architecture:* Selected: random_forest (candidates: baseline, logreg, random_forest, lightgbm, xgboost)  
*Baseline:* BucketRateBaseline on 'grid'  
*Validation:* Season-based rolling origin: train on seasons < S, test on S for S in [2022, 2023, 2024, 2025, 2026].  
*Data:* {'rows': 5493, 'seasons': [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026], 'races': 271}  
*Trained:* 2026-11-05T19:43:35+00:00

| model | n | positives | base_rate | log_loss | brier | roc_auc | pr_auc | brier_skill | top1_accuracy | ece |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 2237 | 111 | 0.0496 | 0.1126 | 0.0307 | 0.9304 | 0.4853 | 0.3493 | 0.5766 | 0.0052 |
| logreg | 2237 | 111 | 0.0496 | 0.0934 | 0.0282 | 0.9665 | 0.6265 | 0.4010 | 0.5495 | 0.0091 |
| random_forest | 2237 | 111 | 0.0496 | 0.0914 | 0.0273 | 0.9704 | 0.6435 | 0.4221 | 0.6216 | 0.0155 |
| lightgbm | 2237 | 111 | 0.0496 | 0.0944 | 0.0287 | 0.9657 | 0.5821 | 0.3908 | 0.6126 | 0.0100 |
| xgboost | 2237 | 111 | 0.0496 | 0.0925 | 0.0279 | 0.9672 | 0.5913 | 0.4078 | 0.6036 | 0.0094 |

Limitations:
* Car performance changes (upgrades, regulation resets such as 2014/2017/2022/2026) are only captured through lagged rolling form; the first races after a reset are hard to predict.
* Grid penalties applied after qualifying are reflected in 'grid' only for post-qualifying predictions.
* Weather forecasts, practice pace and tyre allocation are not used.
* Probabilities are normalised within each race to sum to 1.

## Race winner probability (pre-qualifying)  (`race_prediction/win_pre`)

*Research question:* Can pre-race information predict the winner of a Grand Prix?  
*Target:* win  
*Architecture:* Selected: logreg (candidates: baseline, logreg, random_forest, lightgbm, xgboost)  
*Baseline:* BucketRateBaseline on 'drv_avg_finish_l5'  
*Validation:* Season-based rolling origin: train on seasons < S, test on S for S in [2022, 2023, 2024, 2025, 2026].  
*Data:* {'rows': 5493, 'seasons': [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026], 'races': 271}  
*Trained:* 2026-11-05T19:43:16+00:00

| model | n | positives | base_rate | log_loss | brier | roc_auc | pr_auc | brier_skill | top1_accuracy | ece |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 2237 | 111 | 0.0496 | 0.1365 | 0.0390 | 0.8990 | 0.2697 | 0.1737 | 0.4054 | 0.0189 |
| logreg | 2237 | 111 | 0.0496 | 0.1148 | 0.0333 | 0.9372 | 0.4932 | 0.2931 | 0.4685 | 0.0050 |
| random_forest | 2237 | 111 | 0.0496 | 0.1216 | 0.0355 | 0.9303 | 0.4066 | 0.2477 | 0.4865 | 0.0091 |
| lightgbm | 2237 | 111 | 0.0496 | 0.1291 | 0.0371 | 0.9197 | 0.3703 | 0.2139 | 0.4595 | 0.0151 |
| xgboost | 2237 | 111 | 0.0496 | 0.1235 | 0.0358 | 0.9252 | 0.3870 | 0.2416 | 0.4324 | 0.0064 |

Limitations:
* Car performance changes (upgrades, regulation resets such as 2014/2017/2022/2026) are only captured through lagged rolling form; the first races after a reset are hard to predict.
* Grid penalties applied after qualifying are reflected in 'grid' only for post-qualifying predictions.
* Weather forecasts, practice pace and tyre allocation are not used.
* Probabilities are normalised within each race to sum to 1.

## Team-radio message classifier  (`radio_nlp/classifier`)

*Research question:* Can team radio reveal tyre degradation and strategic intent, and does it improve pit-stop prediction?  
*Target:* Message category (tyre_degradation, mechanical, strategy, pit_instruction, traffic, performance, driver_concern, safety, other)  
*Architecture:* Deployed: labeling_functions (mode 'rules'); compared labelling functions, TF-IDF+LogReg, TF-IDF+LinearSVM, rule/classifier hybrids, DistilBERT  
*Baseline:* Labelling functions (keyword rules; abstain -> 'other')  
*Validation:* Chronological race split (75/25); independent gold set  
*Data:* {'messages': 818, 'races': 8, 'gold_labelled': 150}  
*Trained:* 2026-11-06T05:35:06+00:00

* **label_source**: `weak (labelling functions)`
* **tfidf_logreg**: `{'test_vs_labels': {'n': 46, 'accuracy': 0.5434782608695652, 'macro_f1': 0.22712418300653597, 'weighted_f1': 0.45311167945439046, 'report': {'driver_concern': {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0, 'support': 2.0}, 'mechanical': {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0, 'support': 3.0}, 'performance': {'precision': 0.5714285714285714, 'recall': 0.9230769230769231, 'f1-score': 0.7058823529411765, 'support': 13.0}, 'pit_instruction': {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0, 'support': 2.0}, 'safety': {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0, 'support': 4.0`
* **tfidf_linear_svm**: `{'test_vs_labels': {'n': 46, 'accuracy': 0.6304347826086957, 'macro_f1': 0.3365800865800866, 'weighted_f1': 0.5648409561453039, 'report': {'driver_concern': {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0, 'support': 2.0}, 'mechanical': {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0, 'support': 3.0}, 'performance': {'precision': 0.6, 'recall': 0.9230769230769231, 'f1-score': 0.7272727272727273, 'support': 13.0}, 'pit_instruction': {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0, 'support': 2.0}, 'safety': {'precision': 0.6666666666666666, 'recall': 0.5, 'f1-score': 0.5714285714285714, '`
* **labeling_functions**: `{'coverage': 0.3960880195599022, 'per_function': [{'labeling_function': 'box_now', 'category': 'pit_instruction', 'coverage': 0.006112469437652812, 'overlap': 0.004889975550122249}, {'labeling_function': 'safety_terms', 'category': 'safety', 'coverage': 0.039119804400977995, 'overlap': 0.012224938875305624}, {'labeling_function': 'mech_terms', 'category': 'mechanical', 'coverage': 0.02689486552567237, 'overlap': 0.008557457212713936}, {'labeling_function': 'tyre_terms', 'category': 'tyre_degradation', 'coverage': 0.1332518337408313, 'overlap': 0.02444987775061125}, {'labeling_function': 'strat`
* **gold_set**: `{'n': 150, 'labeling_functions': {'n': 150, 'accuracy': 0.5933333333333334, 'macro_f1': 0.594464434038902, 'weighted_f1': 0.5972803015781739, 'report': {'driver_concern': {'precision': 0.5, 'recall': 0.6666666666666666, 'f1-score': 0.5714285714285714, 'support': 9.0}, 'mechanical': {'precision': 0.4, 'recall': 0.6, 'f1-score': 0.48, 'support': 10.0}, 'other': {'precision': 0.6046511627906976, 'recall': 0.5098039215686274, 'f1-score': 0.5531914893617021, 'support': 51.0}, 'performance': {'precision': 0.6842105263157895, 'recall': 0.65, 'f1-score': 0.6666666666666666, 'support': 20.0}, 'pit_inst`
* **distilbert**: `{'test_vs_labels': {'n': 46, 'accuracy': 0.5, 'macro_f1': 0.1562265566391598, 'weighted_f1': 0.3794970481750873, 'report': {'driver_concern': {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0, 'support': 2.0}, 'mechanical': {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0, 'support': 3.0}, 'performance': {'precision': 0.5555555555555556, 'recall': 0.7692307692307693, 'f1-score': 0.6451612903225806, 'support': 13.0}, 'pit_instruction': {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0, 'support': 2.0}, 'safety': {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0, 'support': 4.0}, 'strategy': {'`
* **deployed**: `{'selected': 'labeling_functions', 'mode': 'rules', 'classifier': 'tfidf_linear_svm'}`
* **pit_prediction_experiment**: `{'without_radio': {'n': 3588, 'positives': 182, 'base_rate': 0.050724637681159424, 'log_loss': 0.4835520843706109, 'brier': 0.158232824645621, 'roc_auc': 0.6748352938899034, 'pr_auc': 0.07945374372709793, 'brier_skill': -2.2861351281910647}, 'with_radio': {'n': 3588, 'positives': 182, 'base_rate': 0.050724637681159424, 'log_loss': 0.4601327956911054, 'brier': 0.14965440454143744, 'roc_auc': 0.6921705716479645, 'pr_auc': 0.08546808747661297, 'brier_skill': -2.107980894315305}, 'pr_auc_gain': 0.006014343749515039, 'pr_auc_gain_ci95': [-4.293227593540547e-05, 0.026573768097109957], 'train_races':`
* **tone_distribution**: `{'calm': 0.478, 'urgent': 0.3337, 'confident': 0.0941, 'concerned': 0.0623, 'frustrated': 0.0318}`
* **label_distribution**: `{'tyre_degradation': 104, 'performance': 103, 'strategy': 33, 'safety': 31, 'mechanical': 21, 'driver_concern': 16, 'traffic': 9, 'pit_instruction': 5, 'other': 2}`

Limitations:
* Only clips selected for broadcast are published, so radio is a biased sample of team communication.
* Transcripts are automatic (Whisper) and contain recognition errors, especially with engine noise.
* Weak labels encode the keyword rules; agreement with them is not accuracy. Gold-set scores are the meaningful estimate (single annotator, small sample).
* Tone labels are lexical heuristics, not psychological measurements.

## SC or VSC within next 5 laps (base features)  (`safety_car/y_any_base`)

*Research question:* Can historical race conditions, timing-derived features, circuit characteristics and race-control information help predict race disruptions?  
*Target:* SC or VSC deployment starting on laps t+1..t+5 (lap t green)  
*Architecture:* Selected by pooled PR-AUC: logreg  
*Baseline:* Circuit prior (earlier races, shrunk to global) spread uniformly over the race  
*Validation:* Season-based rolling origin  
*Data:* {'rows': 5021, 'positives': 319, 'races': 89}  
*Trained:* 2026-11-05T19:54:58+00:00

| model | n | positives | base_rate | log_loss | brier | roc_auc | pr_auc | brier_skill | ece | deployments | detected | event_recall | alert_rate | false_alerts | false_alerts_per_race | threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 3773 | 227 | 0.0602 | 0.2311 | 0.0573 | 0.5480 | 0.0736 | -0.0133 | 0.0249 | 58 | 46 | 0.7931 | 0.7206 | 2534 | 37.8209 | 0.0677 |
| logreg | 3773 | 227 | 0.0602 | 0.2370 | 0.0578 | 0.5669 | 0.0871 | -0.0214 | 0.0187 | 58 | 26 | 0.4483 | 0.1153 | 396 | 5.9104 | 0.1131 |
| random_forest | 3773 | 227 | 0.0602 | 0.2894 | 0.0682 | 0.5105 | 0.0778 | -0.2058 | 0.0679 | 58 | 23 | 0.3966 | 0.1431 | 507 | 7.5672 | 0.2437 |
| lightgbm | 3773 | 227 | 0.0602 | 0.2829 | 0.0688 | 0.5162 | 0.0750 | -0.2176 | 0.0603 | 58 | 17 | 0.2931 | 0.0888 | 301 | 4.4925 | 0.2418 |
| xgboost | 3773 | 227 | 0.0602 | 0.2816 | 0.0681 | 0.5053 | 0.0717 | -0.2045 | 0.0599 | 58 | 26 | 0.4483 | 0.1065 | 361 | 5.3881 | 0.2246 |

Limitations:
* Deployments are rare: a few dozen events per season, so metrics have wide uncertainty.
* Most Safety Cars are triggered by sudden crashes that leave no trace in the preceding laps; only the 'full' feature set sees yellow-flag messages, which can precede a deployment by seconds (a near-reactive signal rather than a forecast).
* Lap-level granularity; deployments within the current lap are not observable.

## SC or VSC within next 5 laps (full features)  (`safety_car/y_any_full`)

*Research question:* Can historical race conditions, timing-derived features, circuit characteristics and race-control information help predict race disruptions?  
*Target:* SC or VSC deployment starting on laps t+1..t+5 (lap t green)  
*Architecture:* Selected by pooled PR-AUC: logreg  
*Baseline:* Circuit prior (earlier races, shrunk to global) spread uniformly over the race  
*Validation:* Season-based rolling origin  
*Data:* {'rows': 5021, 'positives': 319, 'races': 89}  
*Trained:* 2026-11-05T19:55:04+00:00

| model | n | positives | base_rate | log_loss | brier | roc_auc | pr_auc | brier_skill | ece | deployments | detected | event_recall | alert_rate | false_alerts | false_alerts_per_race | threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 3773 | 227 | 0.0602 | 0.2311 | 0.0573 | 0.5480 | 0.0736 | -0.0133 | 0.0249 | 58 | 46 | 0.7931 | 0.7206 | 2534 | 37.8209 | 0.0677 |
| logreg | 3773 | 227 | 0.0602 | 0.2504 | 0.0595 | 0.5838 | 0.0951 | -0.0520 | 0.0198 | 58 | 28 | 0.4828 | 0.1217 | 407 | 6.0746 | 0.1127 |
| random_forest | 3773 | 227 | 0.0602 | 0.2802 | 0.0668 | 0.5210 | 0.0785 | -0.1807 | 0.0643 | 58 | 24 | 0.4138 | 0.1293 | 460 | 6.8657 | 0.2393 |
| lightgbm | 3773 | 227 | 0.0602 | 0.2926 | 0.0721 | 0.5070 | 0.0705 | -0.2749 | 0.0696 | 58 | 20 | 0.3448 | 0.1012 | 344 | 5.1343 | 0.2435 |
| xgboost | 3773 | 227 | 0.0602 | 0.2865 | 0.0698 | 0.5034 | 0.0749 | -0.2344 | 0.0649 | 58 | 25 | 0.4310 | 0.1214 | 408 | 6.0896 | 0.2232 |

Limitations:
* Deployments are rare: a few dozen events per season, so metrics have wide uncertainty.
* Most Safety Cars are triggered by sudden crashes that leave no trace in the preceding laps; only the 'full' feature set sees yellow-flag messages, which can precede a deployment by seconds (a near-reactive signal rather than a forecast).
* Lap-level granularity; deployments within the current lap are not observable.

## Safety Car within next 5 laps (base features)  (`safety_car/y_sc_base`)

*Research question:* Can historical race conditions, timing-derived features, circuit characteristics and race-control information help predict race disruptions?  
*Target:* Safety Car deployment starting on laps t+1..t+5 (lap t green)  
*Architecture:* Selected by pooled PR-AUC: logreg  
*Baseline:* Circuit prior (earlier races, shrunk to global) spread uniformly over the race  
*Validation:* Season-based rolling origin  
*Data:* {'rows': 5021, 'positives': 210, 'races': 89}  
*Trained:* 2026-11-05T19:54:38+00:00

| model | n | positives | base_rate | log_loss | brier | roc_auc | pr_auc | brier_skill | ece | deployments | detected | event_recall | alert_rate | false_alerts | false_alerts_per_race | threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 3773 | 157 | 0.0416 | 0.1756 | 0.0402 | 0.5361 | 0.0468 | -0.0092 | 0.0107 | 40 | 16 | 0.4000 | 0.3032 | 1083 | 16.1642 | 0.0580 |
| logreg | 3773 | 157 | 0.0416 | 0.1794 | 0.0403 | 0.6091 | 0.0688 | -0.0093 | 0.0147 | 40 | 9 | 0.2250 | 0.0268 | 90 | 1.3433 | 0.1523 |
| random_forest | 3773 | 157 | 0.0416 | 0.2011 | 0.0440 | 0.5601 | 0.0495 | -0.1044 | 0.0337 | 40 | 5 | 0.1250 | 0.0466 | 170 | 2.5373 | 0.1999 |
| lightgbm | 3773 | 157 | 0.0416 | 0.2033 | 0.0451 | 0.5814 | 0.0565 | -0.1321 | 0.0326 | 40 | 6 | 0.1500 | 0.0254 | 89 | 1.3284 | 0.2793 |
| xgboost | 3773 | 157 | 0.0416 | 0.2038 | 0.0452 | 0.5447 | 0.0564 | -0.1325 | 0.0278 | 40 | 11 | 0.2750 | 0.0459 | 154 | 2.2985 | 0.2105 |

Limitations:
* Deployments are rare: a few dozen events per season, so metrics have wide uncertainty.
* Most Safety Cars are triggered by sudden crashes that leave no trace in the preceding laps; only the 'full' feature set sees yellow-flag messages, which can precede a deployment by seconds (a near-reactive signal rather than a forecast).
* Lap-level granularity; deployments within the current lap are not observable.

## Safety Car within next 5 laps (full features)  (`safety_car/y_sc_full`)

*Research question:* Can historical race conditions, timing-derived features, circuit characteristics and race-control information help predict race disruptions?  
*Target:* Safety Car deployment starting on laps t+1..t+5 (lap t green)  
*Architecture:* Selected by pooled PR-AUC: logreg  
*Baseline:* Circuit prior (earlier races, shrunk to global) spread uniformly over the race  
*Validation:* Season-based rolling origin  
*Data:* {'rows': 5021, 'positives': 210, 'races': 89}  
*Trained:* 2026-11-05T19:54:43+00:00

| model | n | positives | base_rate | log_loss | brier | roc_auc | pr_auc | brier_skill | ece | deployments | detected | event_recall | alert_rate | false_alerts | false_alerts_per_race | threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 3773 | 157 | 0.0416 | 0.1756 | 0.0402 | 0.5361 | 0.0468 | -0.0092 | 0.0107 | 40 | 16 | 0.4000 | 0.3032 | 1083 | 16.1642 | 0.0580 |
| logreg | 3773 | 157 | 0.0416 | 0.1924 | 0.0422 | 0.6256 | 0.0679 | -0.0581 | 0.0203 | 40 | 15 | 0.3750 | 0.0570 | 195 | 2.9104 | 0.1126 |
| random_forest | 3773 | 157 | 0.0416 | 0.1984 | 0.0438 | 0.5634 | 0.0495 | -0.0977 | 0.0359 | 40 | 11 | 0.2750 | 0.0692 | 247 | 3.6866 | 0.1805 |
| lightgbm | 3773 | 157 | 0.0416 | 0.2047 | 0.0450 | 0.5709 | 0.0552 | -0.1282 | 0.0341 | 40 | 5 | 0.1250 | 0.0233 | 83 | 1.2388 | 0.2730 |
| xgboost | 3773 | 157 | 0.0416 | 0.2047 | 0.0459 | 0.5551 | 0.0574 | -0.1503 | 0.0244 | 40 | 11 | 0.2750 | 0.0623 | 216 | 3.2239 | 0.1810 |

Limitations:
* Deployments are rare: a few dozen events per season, so metrics have wide uncertainty.
* Most Safety Cars are triggered by sudden crashes that leave no trace in the preceding laps; only the 'full' feature set sees yellow-flag messages, which can precede a deployment by seconds (a near-reactive signal rather than a forecast).
* Lap-level granularity; deployments within the current lap are not observable.

## Virtual Safety Car within next 5 laps (base features)  (`safety_car/y_vsc_base`)

*Research question:* Can historical race conditions, timing-derived features, circuit characteristics and race-control information help predict race disruptions?  
*Target:* Virtual Safety Car deployment starting on laps t+1..t+5 (lap t green)  
*Architecture:* Selected by pooled PR-AUC: logreg  
*Baseline:* Circuit prior (earlier races, shrunk to global) spread uniformly over the race  
*Validation:* Season-based rolling origin  
*Data:* {'rows': 5021, 'positives': 123, 'races': 89}  
*Trained:* 2026-11-05T19:54:48+00:00

| model | n | positives | base_rate | log_loss | brier | roc_auc | pr_auc | brier_skill | ece | deployments | detected | event_recall | alert_rate | false_alerts | false_alerts_per_race | threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 3773 | 77 | 0.0204 | 0.1043 | 0.0204 | 0.5153 | 0.0226 | -0.0189 | 0.0143 | 20 | 15 | 0.7500 | 0.7021 | 2591 | 38.6716 | 0.0276 |
| logreg | 3773 | 77 | 0.0204 | 0.1349 | 0.0280 | 0.5625 | 0.0272 | -0.3991 | 0.0361 | 20 | 13 | 0.6500 | 0.1988 | 722 | 10.7761 | 0.0548 |
| random_forest | 3773 | 77 | 0.0204 | 0.1437 | 0.0244 | 0.4635 | 0.0202 | -0.2182 | 0.0354 | 20 | 3 | 0.1500 | 0.0310 | 114 | 1.7015 | 0.1779 |
| lightgbm | 3773 | 77 | 0.0204 | 0.1329 | 0.0256 | 0.4906 | 0.0204 | -0.2829 | 0.0217 | 20 | 2 | 0.1000 | 0.0246 | 91 | 1.3582 | 0.2568 |
| xgboost | 3773 | 77 | 0.0204 | 0.1281 | 0.0243 | 0.4903 | 0.0206 | -0.2167 | 0.0224 | 20 | 1 | 0.0500 | 0.0413 | 154 | 2.2985 | 0.1827 |

Limitations:
* Deployments are rare: a few dozen events per season, so metrics have wide uncertainty.
* Most Safety Cars are triggered by sudden crashes that leave no trace in the preceding laps; only the 'full' feature set sees yellow-flag messages, which can precede a deployment by seconds (a near-reactive signal rather than a forecast).
* Lap-level granularity; deployments within the current lap are not observable.

## Virtual Safety Car within next 5 laps (full features)  (`safety_car/y_vsc_full`)

*Research question:* Can historical race conditions, timing-derived features, circuit characteristics and race-control information help predict race disruptions?  
*Target:* Virtual Safety Car deployment starting on laps t+1..t+5 (lap t green)  
*Architecture:* Selected by pooled PR-AUC: logreg  
*Baseline:* Circuit prior (earlier races, shrunk to global) spread uniformly over the race  
*Validation:* Season-based rolling origin  
*Data:* {'rows': 5021, 'positives': 123, 'races': 89}  
*Trained:* 2026-11-05T19:54:53+00:00

| model | n | positives | base_rate | log_loss | brier | roc_auc | pr_auc | brier_skill | ece | deployments | detected | event_recall | alert_rate | false_alerts | false_alerts_per_race | threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 3773 | 77 | 0.0204 | 0.1043 | 0.0204 | 0.5153 | 0.0226 | -0.0189 | 0.0143 | 20 | 15 | 0.7500 | 0.7021 | 2591 | 38.6716 | 0.0276 |
| logreg | 3773 | 77 | 0.0204 | 0.1431 | 0.0285 | 0.5626 | 0.0309 | -0.4233 | 0.0346 | 20 | 12 | 0.6000 | 0.1781 | 650 | 9.7015 | 0.0662 |
| random_forest | 3773 | 77 | 0.0204 | 0.1411 | 0.0241 | 0.4815 | 0.0207 | -0.2069 | 0.0356 | 20 | 4 | 0.2000 | 0.0270 | 98 | 1.4627 | 0.1792 |
| lightgbm | 3773 | 77 | 0.0204 | 0.1310 | 0.0249 | 0.4890 | 0.0203 | -0.2475 | 0.0190 | 20 | 2 | 0.1000 | 0.0284 | 105 | 1.5672 | 0.2267 |
| xgboost | 3773 | 77 | 0.0204 | 0.1278 | 0.0243 | 0.4939 | 0.0206 | -0.2169 | 0.0221 | 20 | 1 | 0.0500 | 0.0435 | 163 | 2.4328 | 0.1809 |

Limitations:
* Deployments are rare: a few dozen events per season, so metrics have wide uncertainty.
* Most Safety Cars are triggered by sudden crashes that leave no trace in the preceding laps; only the 'full' feature set sees yellow-flag messages, which can precede a deployment by seconds (a near-reactive signal rather than a forecast).
* Lap-level granularity; deployments within the current lap are not observable.

## RL pit-strategy agent (PPO)  (`strategy/rl_ppo`)

*Research question:* Can a reinforcement-learning agent learn pit-stop decisions that approach the optimal policy of the calibrated race simulator and beat a rule-based strategy?  
*Target:* Minimise expected race time (single car, no traffic)  
*Architecture:* PPO (Stable-Baselines3), MLP 64x64, gamma 0.999  
*Baseline:* Rule-based 1-stop MEDIUM->HARD at linear-degradation crossover; DP optimum as reference  
*Validation:* 17 chronologically later held-out races x 40 episodes with common random numbers.  
*Data:* {'train_races': ['2023_01', '2023_02', '2023_03', '2023_04', '2023_05', '2023_06', '2023_07', '2023_08', '2023_09', '2023_10', '2023_11', '2023_12', '2023_13', '2023_14', '2023_15', '2023_16', '2023_17', '2023_18', '2023_19', '2023_20', '2023_21', '2023_22', '2024_01', '2024_02', '2024_03', '2024_04', '2024_05', '2024_06', '2024_07', '2024_08', '2024_09', '2024_10', '2024_11', '2024_12', '2024_13', '2024_14', '2024_15', '2024_16', '2024_17', '2024_18', '2024_19', '2024_20', '2024_21', '2024_22', '2024_23', '2024_24', '2025_01', '2025_02', '2025_03', '2025_04']}  
*Trained:* 2026-11-05T20:22:57+00:00

* **episodes**: `680`
* **rl_beats_rule_based_rate**: `0.43529411764705883`
* **rl_illegal_rate**: `0.0`
* **rl_forced_stop_rate**: `0.13823529411764707`
* **mean_time_s**: `{'dp': 5583.048091568825, 'rule_based': 5598.937421716035, 'rl_ppo': 5606.7501428672895}`
* **mean_regret_vs_dp_s**: `{'rule_based': 15.88933014721002, 'rl_ppo': 23.702051298464653}`

Limitations:
* The environment is a simplified single-car simulator (no traffic, no competitor reaction).
* DP is optimal *for this simulator*; RL regret vs DP measures learning quality, not real-world strategy quality.
* Parameters are calibrated estimates with uncertainty (see Strategy page).
