# Research methodology

This document describes how every model in the platform is specified, validated and reported. Results are not
copied here by hand: they are produced by the training runs and rendered from the model cards on the **Model
Evaluation** page and in `docs/MODEL_RESULTS.md` (`python scripts/export_model_report.py`).

## Principles

1. **Time-ordered validation only.** No random splits of temporally dependent rows.
2. **Information available at the prediction timestamp only.** Features are built from strictly earlier
   observations (shifted rolling windows, earlier races, laps <= t).
3. **Baselines first.** Every model is compared with a naive baseline evaluated on the same rows.
4. **Rare events evaluated as rare events.** PR-AUC (vs prevalence), ROC-AUC, Brier (+ skill vs base rate),
   expected calibration error, calibration curves, event-based recall - never accuracy alone.
5. **No fabricated numbers.** Untrained models are shown as "unavailable". Synthetic-data metrics are
   labelled as describing the generator, not real F1.
6. **Reproducibility.** Fixed seed (`models.random_seed`), seeded simulations, cached raw data, configuration
   in YAML, every run logged to SQLite (`experiment_runs`).

## Race & qualifying outcome models (`models/race_prediction`)

* **Unit:** driver x race. **Targets:** win, podium, points finish, classified order, DNF, pole, qualifying gap
  to pole (%).
* **Modes:** *pre-qualifying* (form, standings, circuit history, constructor form) and *post-qualifying*
  (+ grid, qualifying position, gap to pole, gap to teammate, front row).
* **Leakage controls:** rolling statistics use `shift(1)`; championship points before a race exclude the same
  weekend's sprint; grid-0 (pit-lane start) mapped to the back. A unit test tampers with all results of the
  final season and asserts that features of earlier races are unchanged; another reverses one race's finishing
  order and asserts that race's own features are unchanged.
* **Validation:** season-based rolling origin - for each test season S, train on all seasons < S. Pooled and
  per-season metrics. Model selection by pooled log loss (classification) / MAE (regression).
* **Candidates:** bucket-rate baseline (empirical P(target | grid) or | form rank), Logistic Regression,
  Random Forest, LightGBM, XGBoost (Ridge for regression). Winner/pole probabilities are normalised within the
  race. Optional Optuna tuning of LightGBM on validation seasons only (`--tune`).
* **Uncertainty:** probabilities; LightGBM quantile models (P10/P90) for finishing position with empirical
  interval coverage; calibration tables.
* **Explainability:** exact TreeSHAP of the LightGBM model of the *same* validation fold (out-of-sample).

## Lap-time forecasting & tyre degradation (`models/lap_time`, `models/tire_degradation`)

* **Setting:** at the end of lap t of a stint, forecast lap t+h (h = 1..5) of the same stint on green-flag laps.
* **Target:** lap time relative to the mean of the last 3 clean laps (models learn degradation / fuel /
  traffic effects, not circuit pace).
* **Validation:** chronological race split (earliest ~70 % train, next ~15 % validation, latest ~15 % test);
  no lap of a race appears in two splits; selection by validation MAE.
* **Models:** naive (last lap), 3-lap mean, trend extrapolation, Ridge, Random Forest, LightGBM, XGBoost,
  ARIMA(1,0,0)+trend (sampled origins), LSTM, GRU, TCN, Transformer (PyTorch, CPU, early stopping), and a
  direct multi-horizon LightGBM.
* **Degradation:** per-stint OLS slopes (raw and fuel-corrected with the configured ASSUMPTION) and a pooled
  per-race model `lap_time ~ driver + compound + compound:tyre_life + lap_number` (HC3 errors) identified by
  pit-stop resets. A unit test simulates laps with known slopes and checks recovery (and documents the bias of
  raw slopes).

## Strategy optimisation (`strategy/`)

* **Simulator:** single-car lap-time model with compound offsets, linear(+quadratic) degradation, fuel/track
  trend, pit loss (estimated from in+out laps), two-state Markov Safety Car (hazard from earlier races at the
  circuit, shrunk to the global rate), Gaussian lap noise. Each parameter carries provenance
  (estimated / assumption).
* **Methods:** rule-based crossover heuristic; exhaustive enumeration of 1- and 2-stop plans; Monte Carlo
  evaluation with common random numbers; finite-horizon MDP solved exactly by backward induction (optimal
  *within the simulator*); PPO agent (Stable-Baselines3) trained with domain randomisation over calibrated races
  and evaluated on held-out later races against DP and the rule-based baseline.
* **Tests:** with zero SC risk the DP value equals the exhaustive optimum; DP is never worse than the rule-based
  plan in Monte Carlo expectation; Monte Carlo is reproducible for a seed.

## Race risk (`models/safety_car`, `models/dnf`)

* **Safety Car:** rows = end of each green lap (t = 0 is the grid). Target: a new SC / VSC / either starting in
  laps t+1..t+5. Features from laps <= t only; two feature sets (with/without race-control messages) to expose
  near-reactive shortcuts. Season-based rolling origin. Baseline: circuit prior spread over the race.
  Event-based recall at a threshold chosen on training folds.
* **DNF:** race-level classification (in race prediction) plus survival analysis on race distance (finishers
  right-censored): Kaplan-Meier by constructor, Cox PH with pre-race covariates, concordance on the latest
  season. Cause-specific models only on seasons that record causes.
* **Incident maps:** yellow-flag messages by marshal sector and "TURN n" incident notes mapped onto MultiViewer
  circuit geometry.

## Radio NLP (`nlp/`, `models/radio_nlp`)

* **Data:** OpenF1-listed clips -> local Whisper transcripts -> lap alignment by lap start times.
* **Labels:** weak labels from transparent labelling functions (coverage/overlap reported); classifier
  evaluated on a hand-annotated gold set when available (single annotator; documented).
* **Models:** TF-IDF (word + char n-grams) + Logistic Regression / Linear SVM; optional DistilBERT fine-tune.
* **Research experiments:** (1) tyre age and laps-to-next-pit when each category is spoken; (2) does adding
  radio features improve "pit within 3 laps" prediction (LightGBM, chronological split, PR-AUC difference with
  a race-level bootstrap CI)?

## Monte Carlo race simulator (`simulation/`)

* All cars lap by lap, vectorised over simulations. One DNF probability per driver (from the race model or the
  constructor rate) -> constant per-lap hazard. Total SC hazard calibrated; incident retirements can trigger
  SCs, and the independent hazard is reduced so the total is not double counted (tested).
* Overtaking: hold-up with pass probability from pace difference and an estimated circuit overtaking ease.
* Outputs: win/podium/points/DNF probabilities, position distributions, scenario deltas under common random
  numbers.

## RAG & Race Engineer (`rag/`, `agents/`)

* Retrieval is evaluated with auto-generated race-report questions and hand-written knowledge questions
  (recall@5, MRR stored in the index manifest).
* Numerical answers come from tools; LLM answers pass a numeric grounding check against tool outputs.
