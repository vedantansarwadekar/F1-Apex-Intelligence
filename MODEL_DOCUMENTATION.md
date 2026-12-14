# Model documentation

Each model below has a machine-generated **model card** (`data/models/<dataset>/<group>/<name>.card.json`) with
the exact features, metrics per validation fold, calibration and limitations. Cards are rendered on the
**Model Evaluation** page; `python scripts/export_model_report.py` writes the current numbers to
`docs/MODEL_RESULTS.md`. No metric in this file is typed by hand.

## Race prediction
| Model | Research question | Target | Features | Baseline | Validation |
|---|---|---|---|---|---|
| `win_pre`, `win_post` | Can pre-race information predict the winner? | win (normalised per race) | driver/constructor rolling form, standings before race, circuit history (+ grid & qualifying for post) | P(win \| grid) or \| form rank | season rolling origin |
| `podium_pre/post`, `points_post` | Podium / top-10 | binary | same | bucket rate | same |
| `position_pre/post` | Finishing order | classified order | same; + LightGBM P10/P90 | grid (post) / form rank (pre) | same; MAE, Spearman per race, interval coverage |
| `pole_pre` | Pole position | quali P1 | pre-qualifying features | rank of recent qualifying | same; top-1 accuracy |
| `quali_gap_pre` | Qualifying lap-time gap | gap to pole (%) | pre-qualifying features | driver's recent mean gap | same |
| `dnf_post` | Race-level DNF | any retirement | reliability history, grid | P(DNF \| grid) | same |

Candidates: Logistic Regression / Ridge, Random Forest, LightGBM, XGBoost (+ baseline). Selection: pooled
log loss / MAE. Explanations: TreeSHAP from the LightGBM model of the same fold. Neural networks were not used
here: ~5 k tabular rows, and tree ensembles / linear models are the appropriate first choice.

## Lap-time forecasting (`lap_time/next_lap`, `multi_horizon`)
Naive, 3-lap mean, trend, Ridge, RF, LightGBM, XGBoost, ARIMA(1,0,0)+trend, LSTM, GRU, TCN, Transformer.
Target = lap t+h minus mean of last 3 clean laps; chronological race split; MAE / RMSE / skill vs naive by
horizon. Selection for inference is by validation MAE among the linear/tree models (scored on exactly the same
rows as the baselines); the PyTorch sequence models are reported on consecutive-lap windows (a slightly different
row set, with the naive MAE on the same windows) and are saved but not deployed, even if their test MAE is lower.

## Tyre degradation (`tire_degradation/*`)
Per-stint OLS (raw and fuel-corrected with an ASSUMPTION) and the pooled per-race regression with compound
offsets, compound-specific degradation and a race-lap trend. Outputs feed the strategy calibration.

## Strategy (`strategy/params_*`, `rl_ppo`)
Calibrated parameters per race (with provenance); DP policy (exact); PPO agent compared with DP and the
rule-based plan on held-out races (mean race time, regret, illegal-strategy rate).

## Race risk
* `safety_car/{y_sc,y_vsc,y_any}_{base,full}` - LR, RF, LightGBM, XGBoost vs circuit base rate; PR-AUC,
  ROC-AUC, Brier skill, ECE, event recall, false alerts per race.
* `dnf/cox_any` - Kaplan-Meier + Cox PH on race distance; concordance on the latest season; cause-specific
  variants where causes are recorded.

## Radio NLP (`radio_nlp/classifier`)
TF-IDF word+char n-grams with Logistic Regression / Linear SVM (DistilBERT optional); weak labels from
labelling functions (rows where no function fires are abstains, excluded from training); independent gold-set
evaluation of rules, classifiers, rule+classifier hybrids and DistilBERT. The **deployed predictor is whichever
scores the highest gold-set macro-F1** (recorded as `metrics.deployed`), which may be the keyword rules
themselves. Temporal alignment and pit-prediction experiments use the deployed predictor's labels.

## Monte Carlo race simulator
Not a trained model; its calibration checks are unit-tested (DNF rate matches input, total SC frequency
matches the calibrated hazard, probabilities sum to one, reproducible per seed).
