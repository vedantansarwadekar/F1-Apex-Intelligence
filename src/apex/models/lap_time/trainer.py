"""Lap-time forecasting & tyre-degradation training / evaluation.

Research question: can sequential and feature-based models predict next-lap and 5-lap-ahead race lap
times (and hence tyre degradation) from historical timing data?

Validation: races are split chronologically (train = earliest ~70 %, validation = next ~15 %, test = latest
~15 %). Laps of one race never appear in two splits. Model selection uses validation MAE only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from apex.config import get_settings
from apex.data.catalog import DataCatalog
from apex.features.lap_features import (
    CAT_FEATURES,
    NUM_FEATURES,
    SEQ_FEATURES,
    build_forecast_pairs,
    chronological_split,
    prepare_laps,
    sequence_windows,
)
from apex.models.common import ModelCard, RunTracker, regression_metrics, save_artifact, save_card, save_frame
from apex.models.tire_degradation.degradation import pit_loss_estimate, pooled_race_model, stint_fits
from apex.utils.logging import get_logger

log = get_logger(__name__)
GROUP = "lap_time"
H1_FEATURES = [f for f in NUM_FEATURES if f != "horizon"]


def _design(df: pd.DataFrame, feats: list[str], cats: dict[str, list[str]] | None) -> pd.DataFrame:
    X = df[feats].copy()
    for c in ("SOFT", "MEDIUM", "HARD"):
        X[f"is_{c.lower()}"] = (df["compound"] == c).astype(float)
    if cats is not None:
        for c, levels in cats.items():
            X[c] = pd.Categorical(df[c], categories=levels)
    return X


def _fill(X: pd.DataFrame, med: pd.Series) -> pd.DataFrame:
    num = X.select_dtypes(include=[np.number]).columns
    X = X.copy()
    X[num] = X[num].fillna(med.reindex(num))
    return X


def arima_eval(test_df: pd.DataFrame, n_origins: int, seed: int, horizons: int = 5) -> pd.DataFrame:
    """ARIMA(1,0,0) with linear trend fitted on each stint prefix (>= 6 clean laps)."""
    import warnings

    from statsmodels.tsa.arima.model import ARIMA

    rng = np.random.default_rng(seed)
    origins = []
    for key, g in test_df[test_df["clean"]].groupby(["race_id", "driver_code", "stint"]):
        g = g.sort_values("lap_number")
        lt, ln = g["lap_time_s"].to_numpy(), g["lap_number"].to_numpy()
        for i in range(6, len(g)):
            origins.append((key, lt[:i], ln[:i], lt, ln))
    if not origins:
        return pd.DataFrame()
    pick = rng.choice(len(origins), size=min(n_origins, len(origins)), replace=False)
    rows = []
    for k in pick:
        key, hist, hist_ln, lt, ln = origins[k]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fit = ARIMA(hist, order=(1, 0, 0), trend="ct").fit()
                fc = fit.forecast(horizons)
            except Exception:
                continue
        last = hist_ln[-1]
        for h in range(1, horizons + 1):
            idx = np.where(ln == last + h)[0]
            if len(idx):
                rows.append({"horizon": h, "arima": float(fc[h - 1]), "naive": float(hist[-1]),
                             "actual": float(lt[idx[0]])})
    return pd.DataFrame(rows)


def train_lap_models(cat: DataCatalog) -> dict[str, Any]:
    settings = get_settings()
    seed = settings.seed
    laps = cat.laps()
    if laps.empty:
        raise RuntimeError("no lap data available - ingest OpenF1 laps first (`python -m apex ingest openf1`)")
    df = prepare_laps(laps, cat.weather(), cat.races())
    pairs = build_forecast_pairs(df)
    if pairs.empty:
        raise RuntimeError("not enough clean laps to build forecasting pairs")
    split = chronological_split(pairs)
    tracker = RunTracker(f"{GROUP}.forecast", cat.dataset, {"split_sizes": {k: len(v) for k, v in split.items()}})
    sets = {k: pairs[pairs["race_id"].isin(v)] for k, v in split.items()}
    h1 = {k: v[v["horizon"] == 1] for k, v in sets.items()}
    cats = {c: sorted(pairs[c].dropna().astype(str).unique()) for c in CAT_FEATURES}
    med = h1["train"][H1_FEATURES].median(numeric_only=True)

    results: list[dict[str, Any]] = []
    test_preds = pd.DataFrame({"race_id": h1["test"]["race_id"], "driver_code": h1["test"]["driver_code"],
                               "lap": h1["test"]["origin_lap"] + 1, "actual": h1["test"]["target_s"]})

    def record(name: str, family: str, pv: np.ndarray, pt: np.ndarray) -> None:
        mv = regression_metrics(h1["val"]["target_s"], pv)
        mt = regression_metrics(h1["test"]["target_s"], pt)
        results.append({"model": name, "family": family, "val_mae": mv["mae"], "test_mae": mt["mae"],
                        "test_rmse": mt["rmse"], "test_bias": mt["bias"], "n_test": mt["n"]})
        test_preds[name] = pt

    # baselines
    record("naive_last_lap", "baseline", h1["val"]["last_lap_s"].to_numpy(), h1["test"]["last_lap_s"].to_numpy())
    record("moving_average_3", "baseline", h1["val"]["ref_s"].to_numpy(), h1["test"]["ref_s"].to_numpy())
    trend = lambda d: (d["ref_s"] + d["stint_slope"] * 2).to_numpy()  # noqa: E731 - ref is centred 2 laps back
    record("linear_trend_extrapolation", "baseline", trend(h1["val"]), trend(h1["test"]))

    # feature-based models predicting delta to the reference
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge

    Xtr = _fill(_design(h1["train"], H1_FEATURES, None), med)
    Xva = _fill(_design(h1["val"], H1_FEATURES, None), med)
    Xte = _fill(_design(h1["test"], H1_FEATURES, None), med)
    ytr = h1["train"]["target_delta"].to_numpy()
    fitted: dict[str, Any] = {}
    ridge = Ridge(alpha=1.0).fit(Xtr, ytr)
    record("ridge", "linear", h1["val"]["ref_s"] + ridge.predict(Xva), h1["test"]["ref_s"] + ridge.predict(Xte))
    fitted["ridge"] = ridge
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, max_features=0.5, n_jobs=-1, random_state=seed)
    rf.fit(Xtr, ytr)
    record("random_forest", "tree", h1["val"]["ref_s"] + rf.predict(Xva), h1["test"]["ref_s"] + rf.predict(Xte))
    fitted["random_forest"] = rf

    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    Xtr_c = _fill(_design(h1["train"], H1_FEATURES, cats), med)
    Xva_c = _fill(_design(h1["val"], H1_FEATURES, cats), med)
    Xte_c = _fill(_design(h1["test"], H1_FEATURES, cats), med)
    lgb = LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.8,
                        subsample_freq=1, colsample_bytree=0.8, objective="huber", alpha=1.0, random_state=seed,
                        verbose=-1)
    lgb.fit(Xtr_c, ytr)
    record("lightgbm", "tree", h1["val"]["ref_s"] + lgb.predict(Xva_c), h1["test"]["ref_s"] + lgb.predict(Xte_c))
    fitted["lightgbm"] = lgb
    xgb = XGBRegressor(n_estimators=500, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                       objective="reg:pseudohubererror", tree_method="hist", enable_categorical=True,
                       random_state=seed, n_jobs=4)
    xgb.fit(Xtr_c, ytr)
    record("xgboost", "tree", h1["val"]["ref_s"] + xgb.predict(Xva_c), h1["test"]["ref_s"] + xgb.predict(Xte_c))
    fitted["xgboost"] = xgb

    # sequence models (h = 1) on consecutive clean-lap windows
    seq_info: dict[str, Any] = {}
    window = int(settings.get("models.lap_time.sequence_window", 5))
    try:
        Xs, ys, meta = sequence_windows(df, window)
        if len(Xs) > 500:
            from apex.models.lap_time.sequence import predict_sequence, train_sequence_model

            sm = {k: meta["race_id"].isin(v).to_numpy() for k, v in split.items()}
            for kind in ("lstm", "gru", "tcn", "transformer"):
                model, info = train_sequence_model(
                    kind, Xs[sm["train"]], ys[sm["train"]], Xs[sm["val"]], ys[sm["val"]], seed=seed,
                    max_epochs=int(settings.get("models.lap_time.max_epochs", 25)),
                    batch_size=int(settings.get("models.lap_time.batch_size", 256)))
                pv = meta.loc[sm["val"], "ref_s"].to_numpy() + predict_sequence(model, Xs[sm["val"]])
                pt = meta.loc[sm["test"], "ref_s"].to_numpy() + predict_sequence(model, Xs[sm["test"]])
                mv = regression_metrics(meta.loc[sm["val"], "target_s"], pv)
                mt = regression_metrics(meta.loc[sm["test"], "target_s"], pt)
                # naive on exactly the same windows for a like-for-like skill score
                naive_t = regression_metrics(meta.loc[sm["test"], "target_s"], meta.loc[sm["test"], "last_lap_s"])
                results.append({"model": kind, "family": "sequence (PyTorch)", "val_mae": mv["mae"],
                                "test_mae": mt["mae"], "test_rmse": mt["rmse"], "test_bias": mt["bias"],
                                "n_test": mt["n"], "naive_mae_same_windows": naive_t["mae"]})
                seq_info[kind] = {"epochs": info["epochs"], "best_val_mae": info["best_val_mae"]}
                save_artifact(cat.dataset, GROUP, f"seq_{kind}", {"state_dict": model.state_dict(), "kind": kind,
                                                                  "window": window, "features": SEQ_FEATURES})
    except ImportError as exc:
        seq_info["error"] = f"PyTorch unavailable: {exc}"

    # ARIMA on a sample of test origins
    arima = arima_eval(df[df["race_id"].isin(split["test"])], n_origins=400, seed=seed)
    arima_metrics: dict[str, Any] = {}
    if not arima.empty:
        for h, g in arima.groupby("horizon"):
            arima_metrics[int(h)] = {"arima_mae": float(np.mean(np.abs(g["arima"] - g["actual"]))),
                                     "naive_mae": float(np.mean(np.abs(g["naive"] - g["actual"]))), "n": len(g)}
        a1 = arima[arima["horizon"] == 1]
        results.append({"model": "arima_1_0_0_trend", "family": "statistical", "val_mae": np.nan,
                        "test_mae": float(np.mean(np.abs(a1["arima"] - a1["actual"]))),
                        "test_rmse": float(np.sqrt(np.mean((a1["arima"] - a1["actual"]) ** 2))),
                        "test_bias": float(np.mean(a1["arima"] - a1["actual"])), "n_test": len(a1),
                        "note": "evaluated on a random sample of test origins"})

    table = pd.DataFrame(results)
    naive_mae = float(table.loc[table["model"] == "naive_last_lap", "test_mae"].iloc[0])
    table["test_skill_vs_naive"] = 1 - table["test_mae"] / naive_mae
    selectable = table[table["family"].isin(["linear", "tree"]) & table["val_mae"].notna()]
    best = str(selectable.sort_values("val_mae").iloc[0]["model"])

    # multi-horizon direct LightGBM (horizon is a feature)
    Xm_tr = _fill(_design(sets["train"], NUM_FEATURES, cats), med.reindex(NUM_FEATURES))
    Xm_te = _fill(_design(sets["test"], NUM_FEATURES, cats), med.reindex(NUM_FEATURES))
    multi = LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, objective="huber", alpha=1.0, random_state=seed,
                          verbose=-1).fit(Xm_tr, sets["train"]["target_delta"])
    te = sets["test"].copy()
    te["pred_multi"] = te["ref_s"] + multi.predict(Xm_te)
    horizon_rows = []
    for h, g in te.groupby("horizon"):
        horizon_rows.append({
            "horizon": int(h), "n": len(g),
            "lightgbm_multi_mae": float(np.mean(np.abs(g["pred_multi"] - g["target_s"]))),
            "naive_mae": float(np.mean(np.abs(g["last_lap_s"] - g["target_s"]))),
            "moving_average_mae": float(np.mean(np.abs(g["ref_s"] - g["target_s"]))),
            "trend_mae": float(np.mean(np.abs(g["ref_s"] + g["stint_slope"] * (h + 1) - g["target_s"]))),
            **({"arima_mae": arima_metrics[int(h)]["arima_mae"]} if int(h) in arima_metrics else {}),
        })
    horizon_df = pd.DataFrame(horizon_rows)

    save_artifact(cat.dataset, GROUP, "next_lap", {"model": fitted[best], "name": best, "features": H1_FEATURES,
                                                   "cats": cats if best in ("lightgbm", "xgboost") else None,
                                                   "medians": med})
    save_artifact(cat.dataset, GROUP, "multi_horizon", {"model": multi, "features": NUM_FEATURES, "cats": cats,
                                                        "medians": med.reindex(NUM_FEATURES)})
    save_frame(cat.dataset, GROUP, "comparison", table)
    save_frame(cat.dataset, GROUP, "horizon_metrics", horizon_df)
    save_frame(cat.dataset, GROUP, "test_predictions_h1", test_preds)

    # ---------------- tyre degradation
    clean = df[df["clean"]]
    fits = stint_fits(clean)
    save_frame(cat.dataset, "tire_degradation", "stint_fits", fits)
    pooled, pit = [], []
    for rid in sorted(df["race_id"].unique()):
        m = pooled_race_model(clean, rid)
        if m:
            for c, v in m["degradation"].items():
                pooled.append({"race_id": rid, "compound": c, **v, "offset_s": m["compound_offsets"].get(c, 0.0),
                               "lap_trend_s_per_lap": m["lap_trend_s_per_lap"], "lap_trend_ci_low": m["lap_trend_ci"][0],
                               "lap_trend_ci_high": m["lap_trend_ci"][1], "r2": m["r2"], "n_laps": m["n_laps"],
                               "residual_std_s": m["residual_std_s"], "median_lap_s": m["intercept_median_s"],
                               "reference_compound": m["reference_compound"]})
        pl = pit_loss_estimate(laps, rid)
        pit.append({"race_id": rid, **{k: v for k, v in pl.items() if k != "iqr"}})
    pooled_df, pit_df = pd.DataFrame(pooled), pd.DataFrame(pit)
    save_frame(cat.dataset, "tire_degradation", "pooled_race_models", pooled_df)
    save_frame(cat.dataset, "tire_degradation", "pit_loss", pit_df)

    best_row = table[table["model"] == best].iloc[0].to_dict()
    card = ModelCard(
        name="next_lap", group=GROUP, title="Lap-time forecasting (next lap & 5-lap horizon)",
        research_question="Can sequential and feature-based models predict lap times and tyre degradation "
                          "using historical F1 timing data?",
        dataset=cat.dataset, target="Lap time of lap t+h (same stint, green flag), modelled as delta to the "
                                    "mean of the last 3 clean laps",
        features=H1_FEATURES + ["compound one-hot"] + [f"{c} (categorical, tree models)" for c in CAT_FEATURES],
        architecture=f"Selected by validation MAE: {best}. Compared: naive, moving average, trend extrapolation, "
                     "Ridge, Random Forest, LightGBM, XGBoost, ARIMA(1,0,0)+trend, LSTM, GRU, TCN, Transformer.",
        baseline="Naive (next lap = last lap), 3-lap moving average, linear trend extrapolation",
        training_procedure="Representative laps only (green flag, no pit in/out, not lap 1, dry compounds, "
                           "<=107% of driver median). Sequence models: Huber loss, Adam, early stopping on validation.",
        validation=f"Chronological race split: {len(split['train'])} train / {len(split['val'])} validation / "
                   f"{len(split['test'])} test races.",
        metrics={"comparison": table.to_dict(orient="records"), "best": best_row, "by_horizon": horizon_rows,
                 "arima_by_horizon": arima_metrics, "sequence_training": seq_info,
                 "degradation_summary": (pooled_df.groupby("compound")["slope_s_per_lap"].describe()
                                         .round(4).reset_index().to_dict(orient="records") if not pooled_df.empty else [])},
        limitations=[
            "Fuel load is not measured; its effect is absorbed by the lap-number / race-progress features and "
            "the pooled model's lap trend (which also contains track evolution).",
            "Traffic is approximated by the gap to the car ahead at the line; dirty air in corners is not observed.",
            "Driver intent (tyre management, push laps, lift-and-coast) is unobserved and confounds degradation.",
            "Weather is a single trackside feed; local conditions and wind are not modelled.",
            "Wet / intermediate laps are excluded from the forecasting models.",
        ] + (["Trained on the SYNTHETIC demo dataset."] if cat.is_synthetic else []),
        data_summary={"races": int(pairs["race_id"].nunique()), "pairs": int(len(pairs)),
                      "h1_pairs": int((pairs["horizon"] == 1).sum()), "test_races": split["test"]},
    )
    save_card(card)
    tracker.finish({"best": best, "test_mae": best_row["test_mae"], "naive_test_mae": naive_mae})
    log.info("lap models: best=%s test MAE %.3f (naive %.3f)", best, best_row["test_mae"], naive_mae)
    return {"best": best, "comparison": table.round(4).to_dict(orient="records"), "by_horizon": horizon_rows}
