"""Training & season-based rolling-origin backtesting of race outcome models.

For each test season S: train on all seasons < S, predict S. Metrics are reported per season and pooled.
The best candidate (pooled log loss / MAE) is refit on all labelled data for upcoming-race predictions.
Out-of-sample predictions and TreeSHAP contributions of the LightGBM candidate are stored for the UI.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from apex.config import get_settings
from apex.data.catalog import DataCatalog
from apex.features.race_features import (
    FEATURE_DESCRIPTIONS,
    build_race_features,
    feature_columns,
    feature_min_season,
)
from apex.models.common import (
    ModelCard,
    RunTracker,
    calibration_table,
    classification_metrics,
    expected_calibration_error,
    race_normalise,
    race_spearman,
    race_top1_accuracy,
    regression_metrics,
    save_artifact,
    save_card,
    save_frame,
)
from apex.models.race_prediction.estimators import (
    BucketRateBaseline,
    RankBaseline,
    make_classifier,
    make_quantile,
    make_regressor,
    tree_contributions,
)
from apex.utils.logging import get_logger

log = get_logger(__name__)
GROUP = "race_prediction"

TASKS: dict[str, dict[str, Any]] = {
    "win": {"kind": "clf", "target": "win", "normalise": True, "modes": ["pre", "post"],
            "title": "Race winner probability",
            "question": "Can pre-race information predict the winner of a Grand Prix?"},
    "podium": {"kind": "clf", "target": "podium", "normalise": False, "modes": ["pre", "post"],
               "title": "Podium probability",
               "question": "Can pre-race information predict which drivers finish on the podium?"},
    "points": {"kind": "clf", "target": "points_finish", "normalise": False, "modes": ["post"],
               "title": "Points-finish probability",
               "question": "Can grid and form predict a top-10 finish?"},
    "position": {"kind": "reg", "target": "position_order", "modes": ["pre", "post"],
                 "title": "Finishing position",
                 "question": "How accurately can the classified finishing order be predicted?"},
    "dnf": {"kind": "clf", "target": "is_dnf", "normalise": False, "modes": ["post"],
            "title": "Driver DNF probability (race-level)",
            "question": "Can driver/constructor reliability history predict retirement?"},
    "pole": {"kind": "clf", "target": "pole", "normalise": True, "modes": ["pre"],
             "title": "Pole position probability",
             "question": "Can recent qualifying form predict pole position?"},
    "quali_gap": {"kind": "reg", "target": "quali_gap_target", "modes": ["pre"],
                  "title": "Qualifying lap-time gap to pole (%)",
                  "question": "Can a driver's qualifying pace (gap to pole, %) be predicted before qualifying?"},
}
CLF_CANDIDATES = ["baseline", "logreg", "random_forest", "lightgbm", "xgboost"]
REG_CANDIDATES = ["baseline", "ridge", "random_forest", "lightgbm", "xgboost"]


def _baseline(task: str, mode: str) -> Any:
    t = TASKS[task]
    if t["kind"] == "clf":
        if task in ("pole",):
            return BucketRateBaseline("drv_quali_pos_l5", rank_within_race=True)
        if task == "dnf":
            return BucketRateBaseline("grid", rank_within_race=False)
        return BucketRateBaseline("grid") if mode == "post" else BucketRateBaseline("drv_avg_finish_l5", True)
    if task == "quali_gap":
        return RankBaseline("drv_quali_gap_l5")
    return RankBaseline("grid") if mode == "post" else RankBaseline("drv_avg_finish_l5", rank_within_race=True)


def _make(task: str, mode: str, name: str, seed: int, params: dict[str, Any] | None = None) -> Any:
    if name == "baseline":
        return _baseline(task, mode)
    return (make_classifier if TASKS[task]["kind"] == "clf" else make_regressor)(name, seed, params)


def _fit_predict(model: Any, name: str, train: pd.DataFrame, test: pd.DataFrame, feats: list[str],
                 target: str, kind: str) -> np.ndarray:
    cols = feats + ["race_id"] if name == "baseline" else feats
    model.fit(train[cols], train[target].to_numpy())
    if kind == "clf":
        return model.predict_proba(test[cols])[:, 1]
    return model.predict(test[cols])


def _metrics(task: str, y: np.ndarray, p: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    t = TASKS[task]
    if t["kind"] == "clf":
        m = classification_metrics(y, p)
        if t.get("normalise"):
            m["top1_accuracy"] = race_top1_accuracy(y, p, groups)
        m["ece"] = expected_calibration_error(y, p)
        return m
    m = regression_metrics(y, p)
    if task == "position":
        m["spearman_per_race"] = race_spearman(y, p, groups)
    return m


def backtest_task(df: pd.DataFrame, task: str, mode: str, test_seasons: list[int], seed: int,
                  candidates: list[str] | None = None, params: dict[str, dict[str, Any]] | None = None,
                  min_train_seasons: int = 2) -> dict[str, Any]:
    t = TASKS[task]
    feats = feature_columns(mode)
    target = t["target"]
    data = df[df[target].notna() & ~df["is_pending"]].copy()
    candidates = candidates or (CLF_CANDIDATES if t["kind"] == "clf" else REG_CANDIDATES)
    seasons = sorted(data["season"].unique())
    oos, shap_frames, per_season = [], [], []
    for S in test_seasons:
        train = data[data["season"] < S]
        test = data[data["season"] == S]
        if test.empty or train["season"].nunique() < min_train_seasons:
            continue
        for name in candidates:
            model = _make(task, mode, name, seed, (params or {}).get(name))
            p = _fit_predict(model, name, train, test, feats, target, t["kind"])
            if t["kind"] == "clf" and t.get("normalise"):
                p = race_normalise(p, test["race_id"].to_numpy())
            m = _metrics(task, test[target].to_numpy(), p, test["race_id"].to_numpy())
            per_season.append({"season": int(S), "model": name, **m})
            oos.append(pd.DataFrame({"race_id": test["race_id"].to_numpy(), "driver_id": test["driver_id"].to_numpy(),
                                     "season": S, "task": task, "mode": mode, "model": name, "pred": p,
                                     "y": test[target].to_numpy()}))
            if name == "lightgbm":
                contrib = tree_contributions(model, test[feats])
                if contrib is not None:
                    sf = pd.DataFrame(contrib[:, :-1], columns=feats)
                    sf["expected_value"] = contrib[:, -1]
                    sf["race_id"] = test["race_id"].to_numpy()
                    sf["driver_id"] = test["driver_id"].to_numpy()
                    sf["task"], sf["mode"] = task, mode
                    shap_frames.append(sf)
        # quantile intervals for finishing position (LightGBM), evaluated for coverage
        if task == "position":
            lo, hi = make_quantile(0.1, seed), make_quantile(0.9, seed)
            lo.fit(train[feats], train[target])
            hi.fit(train[feats], train[target])
            plo, phi = lo.predict(test[feats]), hi.predict(test[feats])
            yy = test[target].to_numpy()
            per_season.append({"season": int(S), "model": "lightgbm_q10_q90", "n": len(yy),
                               "interval_coverage": float(np.mean((yy >= plo) & (yy <= phi))),
                               "mean_interval_width": float(np.mean(phi - plo))})
            oos.append(pd.DataFrame({"race_id": test["race_id"].to_numpy(), "driver_id": test["driver_id"].to_numpy(),
                                     "season": S, "task": task, "mode": mode, "model": "q10", "pred": plo,
                                     "y": yy}))
            oos.append(pd.DataFrame({"race_id": test["race_id"].to_numpy(), "driver_id": test["driver_id"].to_numpy(),
                                     "season": S, "task": task, "mode": mode, "model": "q90", "pred": phi,
                                     "y": yy}))
    oos_df = pd.concat(oos, ignore_index=True) if oos else pd.DataFrame()
    pooled = []
    for name in candidates:
        o = oos_df[oos_df["model"] == name] if not oos_df.empty else oos_df
        if o.empty:
            continue
        pooled.append({"model": name, **_metrics(task, o["y"].to_numpy(), o["pred"].to_numpy(), o["race_id"].to_numpy())})
    pooled_df = pd.DataFrame(pooled)
    best = None
    if not pooled_df.empty:
        key = "log_loss" if t["kind"] == "clf" else "mae"
        best = str(pooled_df.sort_values(key).iloc[0]["model"])
    calib = None
    if best and t["kind"] == "clf":
        o = oos_df[oos_df["model"] == best]
        calib = calibration_table(o["y"].to_numpy(), o["pred"].to_numpy(), n_bins=10)
    return {"task": task, "mode": mode, "features": feats, "per_season": pd.DataFrame(per_season),
            "pooled": pooled_df, "best": best, "oos": oos_df, "calibration": calib,
            "shap": pd.concat(shap_frames, ignore_index=True) if shap_frames else pd.DataFrame(),
            "train_seasons": seasons}


def tune_lightgbm(df: pd.DataFrame, task: str, mode: str, seasons: list[int], seed: int, n_trials: int) -> dict[str, Any]:
    """Optuna search for LightGBM hyper-parameters on validation seasons (the last test season is excluded)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    val_seasons = seasons[:-1] if len(seasons) > 1 else seasons
    kind = TASKS[task]["kind"]

    def objective(trial: optuna.Trial) -> float:
        params = {"num_leaves": trial.suggest_int("num_leaves", 4, 40),
                  "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                  "n_estimators": trial.suggest_int("n_estimators", 100, 700),
                  "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
                  "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
                  "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0)}
        res = backtest_task(df, task, mode, val_seasons, seed, ["lightgbm"], {"lightgbm": params})
        if res["pooled"].empty:
            return float("inf")
        return float(res["pooled"].iloc[0]["log_loss" if kind == "clf" else "mae"])

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return {"best_params": study.best_params, "best_value": study.best_value, "validation_seasons": val_seasons}


def train_race_models(catalog: DataCatalog, tune: bool = False, tasks: list[str] | None = None) -> dict[str, Any]:
    settings = get_settings()
    seed = settings.seed
    df = build_race_features(catalog.results(), catalog.qualifying(), catalog.races(), catalog.sprint_results(),
                             min_season=feature_min_season())
    seasons = sorted(df["season"].unique())
    cfg_test = settings.get("models.race_prediction.test_seasons", [])
    test_seasons = [s for s in cfg_test if s in seasons] if not catalog.is_synthetic else seasons[2:]
    if not test_seasons:
        test_seasons = seasons[2:]
    test_seasons = [int(s) for s in test_seasons]
    summary: dict[str, Any] = {"dataset": catalog.dataset, "test_seasons": test_seasons, "models": {}}
    all_oos, all_shap, all_season = [], [], []
    for task, spec in TASKS.items():
        if tasks and task not in tasks:
            continue
        for mode in spec["modes"]:
            name = f"{task}_{mode}"
            tracker = RunTracker(f"{GROUP}.{name}", catalog.dataset, {"test_seasons": test_seasons, "tune": tune})
            params: dict[str, dict[str, Any]] = {}
            tuning = None
            if tune and task in ("win", "position"):
                tuning = tune_lightgbm(df, task, mode, test_seasons, seed,
                                       int(settings.get("models.race_prediction.optuna_trials", 25)))
                params["lightgbm"] = tuning["best_params"]
            res = backtest_task(df, task, mode, test_seasons, seed, params=params)
            if res["best"] is None:
                log.warning("no backtest folds for %s", name)
                continue
            feats = res["features"]
            target = spec["target"]
            labelled = df[df[target].notna() & ~df["is_pending"]]
            final = _make(task, mode, res["best"], seed, params.get(res["best"]))
            cols = feats + ["race_id"] if res["best"] == "baseline" else feats
            final.fit(labelled[cols], labelled[target].to_numpy())
            explainer = make_classifier("lightgbm", seed, params.get("lightgbm")) if spec["kind"] == "clf" else \
                make_regressor("lightgbm", seed, params.get("lightgbm"))
            explainer.fit(labelled[feats], labelled[target].to_numpy())
            q = None
            if task == "position":
                q = (make_quantile(0.1, seed).fit(labelled[feats], labelled[target]),
                     make_quantile(0.9, seed).fit(labelled[feats], labelled[target]))
            save_artifact(catalog.dataset, GROUP, name, {
                "task": task, "mode": mode, "model_name": res["best"], "model": final, "explainer": explainer,
                "quantiles": q, "features": feats, "kind": spec["kind"], "normalise": spec.get("normalise", False),
                "trained_seasons": sorted(labelled["season"].unique().tolist()),
            })
            pooled = res["pooled"]
            best_row = pooled[pooled["model"] == res["best"]].iloc[0].to_dict()
            base_row = pooled[pooled["model"] == "baseline"].iloc[0].to_dict() if (pooled["model"] == "baseline").any() else {}
            shap = res["shap"]
            importance = (shap[feats].abs().mean().sort_values(ascending=False).round(5).to_dict()
                          if not shap.empty else {})
            card = ModelCard(
                name=name, group=GROUP, title=f"{spec['title']} ({'pre' if mode == 'pre' else 'post'}-qualifying)",
                research_question=spec["question"], dataset=catalog.dataset, target=target, features=feats,
                architecture=f"Selected: {res['best']} (candidates: {', '.join(pooled['model'])})",
                baseline=type(_baseline(task, mode)).__name__ + f" on '{_baseline(task, mode).feature}'",
                training_procedure=("Features computed from previous races only (shifted rolling windows). "
                                    "Final model refit on all labelled seasons."
                                    + (" LightGBM tuned with Optuna on validation seasons." if tuning else "")),
                validation=f"Season-based rolling origin: train on seasons < S, test on S for S in {test_seasons}.",
                metrics={"pooled": pooled.to_dict(orient="records"), "best": best_row, "baseline": base_row,
                         "per_season": res["per_season"].to_dict(orient="records"),
                         "calibration": res["calibration"].to_dict(orient="records") if res["calibration"] is not None else [],
                         "global_importance": importance, "tuning": tuning},
                limitations=_limitations(task, catalog),
                data_summary={"rows": int(len(labelled)), "seasons": [int(s) for s in sorted(labelled["season"].unique())],
                              "races": int(labelled["race_id"].nunique())},
                extra={"feature_descriptions": {f: FEATURE_DESCRIPTIONS.get(f, "") for f in feats}},
            )
            save_card(card)
            tracker.finish(best_row, notes=f"best={res['best']}")
            all_oos.append(res["oos"])
            if not shap.empty:
                all_shap.append(shap)
            ps = res["per_season"].copy()
            ps["task"], ps["mode"] = task, mode
            all_season.append(ps)
            summary["models"][name] = {"best": res["best"], "metrics": best_row, "baseline": base_row}
            log.info("%s: best=%s %s", name, res["best"],
                     {k: round(v, 4) for k, v in best_row.items() if isinstance(v, float)})
    if all_oos:
        save_frame(catalog.dataset, GROUP, "oos_predictions", pd.concat(all_oos, ignore_index=True))
    if all_shap:
        save_frame(catalog.dataset, GROUP, "oos_shap", pd.concat(all_shap, ignore_index=True))
    if all_season:
        save_frame(catalog.dataset, GROUP, "per_season_metrics", pd.concat(all_season, ignore_index=True))
    return summary


def _limitations(task: str, catalog: DataCatalog) -> list[str]:
    lim = [
        "Car performance changes (upgrades, regulation resets such as 2014/2017/2022/2026) are only captured "
        "through lagged rolling form; the first races after a reset are hard to predict.",
        "Grid penalties applied after qualifying are reflected in 'grid' only for post-qualifying predictions.",
        "Weather forecasts, practice pace and tyre allocation are not used.",
    ]
    if task == "dnf":
        lim.append("Retirements are rare and largely random; expect low discrimination. Recent Jolpica data "
                   "records most causes as plain 'Retired', so this model predicts any DNF, not a cause.")
    if task in ("win", "pole"):
        lim.append("Probabilities are normalised within each race to sum to 1.")
    if catalog.is_synthetic:
        lim.insert(0, "Trained on the SYNTHETIC demo dataset: metrics describe the generator, not real F1.")
    return lim
