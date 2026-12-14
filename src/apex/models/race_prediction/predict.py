"""Inference for race-outcome models.

* Historical race -> out-of-sample backtest predictions (model trained on earlier seasons only).
  Races in seasons used purely for training have no honest prediction and return "unavailable".
* Upcoming race   -> final models; entry list assumed equal to the most recent race's classification
  (ASSUMPTION - shown in the UI). Post-qualifying mode requires qualifying results for that race.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from apex.data.catalog import DataCatalog
from apex.features.race_features import build_race_features, feature_min_season
from apex.models.common import load_artifact, load_card, load_frame, race_normalise
from apex.models.race_prediction.estimators import tree_contributions
from apex.models.race_prediction.trainer import GROUP, TASKS

PRED_COLUMNS = {"win": "p_win", "podium": "p_podium", "points": "p_points", "dnf": "p_dnf", "pole": "p_pole",
                "position": "exp_position", "quali_gap": "exp_quali_gap_pct"}


def trained_models(dataset: str) -> list[str]:
    names = []
    for task, spec in TASKS.items():
        for mode in spec["modes"]:
            if load_card(dataset, GROUP, f"{task}_{mode}"):
                names.append(f"{task}_{mode}")
    return names


def _best_models(dataset: str) -> dict[str, str]:
    out = {}
    for name in trained_models(dataset):
        card = load_card(dataset, GROUP, name)
        if card:
            out[name] = card["metrics"].get("best", {}).get("model")
    return out


def _driver_info(cat: DataCatalog) -> pd.DataFrame:
    res = cat.results()
    return res.drop_duplicates("driver_id", keep="last")[["driver_id", "full_name", "driver_code"]]


def pending_lineup(cat: DataCatalog, race_id: str) -> pd.DataFrame:
    res = cat.results()
    last = res[res["race_id"] == res.sort_values("date")["race_id"].iloc[-1]]
    lineup = last[~last["status_category"].isin(["did_not_start", "withdrawn"])][["driver_id", "constructor_id"]]
    lineup = lineup.copy()
    lineup["race_id"] = race_id
    return lineup


def race_predictions(cat: DataCatalog, race_id: str, mode: str = "post") -> dict[str, Any]:
    """Return {'table': DataFrame, 'source': 'backtest'|'final'|None, 'message': str}."""
    races = cat.races()
    row = races[races["race_id"] == race_id]
    if row.empty:
        return {"table": pd.DataFrame(), "source": None, "message": "Unknown race."}
    has_results = bool(row.iloc[0].get("has_results", False))
    best = _best_models(cat.dataset)
    if not best:
        return {"table": pd.DataFrame(), "source": None,
                "message": "No race models trained yet. Run `python -m apex train race` (or use Settings -> Train)."}
    if has_results:
        return _historical(cat, race_id, mode, best)
    return _upcoming(cat, race_id, mode)


def _historical(cat: DataCatalog, race_id: str, mode: str, best: dict[str, str]) -> dict[str, Any]:
    oos = load_frame(cat.dataset, GROUP, "oos_predictions")
    if oos is None or oos.empty or race_id not in set(oos["race_id"]):
        return {"table": pd.DataFrame(), "source": None,
                "message": "This race belongs to a season used only for training, so no out-of-sample "
                           "prediction exists. Choose a race from a backtest season."}
    o = oos[(oos["race_id"] == race_id) & (oos["mode"] == mode)]
    table = None
    for task, col in PRED_COLUMNS.items():
        name = f"{task}_{mode}"
        if name not in best:
            continue
        sub = o[(o["task"] == task) & (o["model"] == best[name])][["driver_id", "pred"]].rename(columns={"pred": col})
        table = sub if table is None else table.merge(sub, on="driver_id", how="outer")
        if task == "position":
            for qn in ("q10", "q90"):
                qs = o[(o["task"] == task) & (o["model"] == qn)][["driver_id", "pred"]].rename(
                    columns={"pred": f"position_{qn}"})
                table = table.merge(qs, on="driver_id", how="left")
    if table is None or table.empty:
        return {"table": pd.DataFrame(), "source": None, "message": f"No {mode}-qualifying predictions for this race."}
    res = cat.results()
    actual = res[res["race_id"] == race_id][["driver_id", "full_name", "driver_code", "constructor_name", "grid",
                                             "position_order", "status"]]
    table = actual.merge(table, on="driver_id", how="right")
    sort_col = "p_win" if "p_win" in table else ("exp_position" if "exp_position" in table else table.columns[0])
    table = table.sort_values(sort_col, ascending=sort_col != "p_win").reset_index(drop=True)
    season = int(race_id.split("_")[0])
    return {"table": table, "source": "backtest",
            "message": f"Out-of-sample: models trained only on seasons before {season}."}


_UPCOMING_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def _upcoming(cat: DataCatalog, race_id: str, mode: str) -> dict[str, Any]:
    """Cached by (dataset, race, mode, results/qualifying/model mtimes)."""
    from apex.models.common import artifact_path

    stamp = tuple(p.stat().st_mtime if p.exists() else 0 for p in (
        cat.wh.table_path("results"), cat.wh.table_path("qualifying"),
        artifact_path(cat.dataset, GROUP, f"win_{mode}")))
    key = (cat.dataset, race_id, mode, stamp)
    if key not in _UPCOMING_CACHE:
        _UPCOMING_CACHE[key] = _upcoming_uncached(cat, race_id, mode)
    out = _UPCOMING_CACHE[key]
    return {**out, "table": out["table"].copy()}


def _upcoming_uncached(cat: DataCatalog, race_id: str, mode: str) -> dict[str, Any]:
    q = cat.qualifying()
    has_quali = not q.empty and (q["race_id"] == race_id).any()
    if mode == "post" and not has_quali:
        return {"table": pd.DataFrame(), "source": None,
                "message": "Qualifying has not taken place for this race yet - use pre-qualifying mode."}
    lineup = pending_lineup(cat, race_id)
    feats = build_race_features(cat.results(), q, cat.races(), cat.sprint_results(), include_pending=lineup,
                                min_season=feature_min_season())
    rows = feats[feats["race_id"] == race_id].copy()
    if mode == "post":
        qq = q[q["race_id"] == race_id][["driver_id", "position"]]
        rows["grid"] = rows["driver_id"].map(qq.set_index("driver_id")["position"])  # grid ~ quali (pre-penalty)
    table = rows[["driver_id", "constructor_id"]].copy()
    for task, col in PRED_COLUMNS.items():
        art = load_artifact(cat.dataset, GROUP, f"{task}_{mode}")
        if art is None:
            continue
        X = rows[art["features"] + (["race_id"] if art["model_name"] == "baseline" else [])]
        if art["kind"] == "clf":
            p = art["model"].predict_proba(X)[:, 1]
            if art["normalise"]:
                p = race_normalise(p, rows["race_id"].to_numpy())
            table[col] = p
        else:
            table[col] = art["model"].predict(X)
            if art.get("quantiles"):
                table["position_q10"] = art["quantiles"][0].predict(rows[art["features"]])
                table["position_q90"] = art["quantiles"][1].predict(rows[art["features"]])
    info = _driver_info(cat)
    cons = cat.constructors().rename(columns={"name": "constructor_name"})[["constructor_id", "constructor_name"]]
    table = table.merge(info, on="driver_id", how="left").merge(cons, on="constructor_id", how="left")
    sort_col = "p_win" if "p_win" in table else "p_pole" if "p_pole" in table else "exp_position"
    table = table.sort_values(sort_col, ascending=sort_col == "exp_position").reset_index(drop=True)
    return {"table": table, "source": "final", "features": rows,
            "message": "Upcoming race: final models trained on all completed races. Entry list ASSUMED equal to "
                       "the most recent race."}


def explain_prediction(cat: DataCatalog, race_id: str, mode: str, task: str, driver_id: str) -> pd.DataFrame:
    """TreeSHAP contributions (LightGBM) for one driver's prediction. Positive = pushes prediction up."""
    shap = load_frame(cat.dataset, GROUP, "oos_shap")
    if shap is not None and not shap.empty:
        s = shap[(shap["race_id"] == race_id) & (shap["driver_id"] == driver_id) & (shap["task"] == task)
                 & (shap["mode"] == mode)]
        if not s.empty:
            row = s.iloc[0]
            feats = [c for c in s.columns if c not in ("race_id", "driver_id", "task", "mode", "expected_value")
                     and not pd.isna(row[c])]
            out = pd.DataFrame({"feature": feats, "contribution": [float(row[f]) for f in feats]})
            out["expected_value"] = float(row["expected_value"])
            return out.reindex(out["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    art = load_artifact(cat.dataset, GROUP, f"{task}_{mode}")
    if art is None:
        return pd.DataFrame()
    pred = race_predictions(cat, race_id, mode)
    rows = pred.get("features")
    if rows is None or rows.empty:
        return pd.DataFrame()
    X = rows[rows["driver_id"] == driver_id][art["features"]]
    if X.empty:
        return pd.DataFrame()
    contrib = tree_contributions(art["explainer"], X)
    if contrib is None:
        return pd.DataFrame()
    out = pd.DataFrame({"feature": art["features"], "contribution": contrib[0, :-1], "value": X.iloc[0].to_numpy()})
    out["expected_value"] = float(contrib[0, -1])
    return out.reindex(out["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def global_importance(dataset: str, task: str, mode: str) -> pd.Series:
    card = load_card(dataset, GROUP, f"{task}_{mode}")
    if not card:
        return pd.Series(dtype=float)
    return pd.Series(card["metrics"].get("global_importance", {}), dtype=float)


def backtest_races(dataset: str) -> set[str]:
    oos = load_frame(dataset, GROUP, "oos_predictions")
    return set(oos["race_id"].unique()) if oos is not None else set()
