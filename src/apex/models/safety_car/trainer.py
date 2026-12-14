"""Safety Car / VSC deployment prediction (next-H-laps horizon) with rare-event evaluation.

Validation: season-based rolling origin when >= 2 seasons exist (train < S, test S), otherwise a
chronological race split. Metrics: PR-AUC (vs prevalence), ROC-AUC, Brier (+ skill vs base rate), ECE,
calibration curve and *event-based recall*: share of deployments preceded by >= 1 alert in the H laps before
it, at a probability threshold chosen on the training folds (max F1), together with the false-alert rate.
Two feature sets are compared to expose shortcut learning: ``base`` (no race-control messages) and
``full`` (+ yellow flags / incident notes of the last 3 laps).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from apex.config import get_settings
from apex.data.catalog import DataCatalog
from apex.features.risk_features import BASE_FEATURES, RC_FEATURES, build_sc_dataset
from apex.models.common import (
    ModelCard,
    RunTracker,
    calibration_table,
    classification_metrics,
    expected_calibration_error,
    save_artifact,
    save_card,
    save_frame,
)
from apex.utils.logging import get_logger

log = get_logger(__name__)
GROUP = "safety_car"
TARGETS = {"y_sc": "Safety Car", "y_vsc": "Virtual Safety Car", "y_any": "SC or VSC"}


def _baseline_prob(df: pd.DataFrame, target: str, horizon: int) -> np.ndarray:
    """Circuit prior deployments/race spread uniformly over the race -> P(>=1 in next H laps)."""
    per_race = df["circuit_sc_prior"] if target == "y_sc" else (
        df["circuit_vsc_prior"] if target == "y_vsc" else df["circuit_sc_prior"] + df["circuit_vsc_prior"])
    T = df["lap"] + df["laps_remaining"]
    rate = per_race / T.clip(lower=1)
    return (1 - np.exp(-rate * horizon)).to_numpy()


def _model(name: str, seed: int, pos_weight: float) -> Any:
    if name == "logreg":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                         ("m", LogisticRegression(C=0.3, max_iter=3000))])
    if name == "random_forest":
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("m", RandomForestClassifier(n_estimators=300, min_samples_leaf=15, max_features=0.6,
                                                      n_jobs=-1, random_state=seed))])
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=7, min_child_samples=30,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
                              random_state=seed, verbose=-1)
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(n_estimators=250, learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                             min_child_weight=5, eval_metric="logloss", tree_method="hist", random_state=seed, n_jobs=4)
    raise ValueError(name)


def event_recall(df: pd.DataFrame, p: np.ndarray, target: str, threshold: float, horizon: int) -> dict[str, float]:
    """Deployment-level recall: a deployment at lap s counts as detected if any row with lap in [s-H, s-1]
    of the same race has p >= threshold. False alerts: alert rows whose window contains no deployment."""
    d = df.assign(p=p, alert=p >= threshold)
    starts = d[d[target] == 1].copy()
    detected, total = 0, 0
    for _rid, g in d.groupby("race_id"):
        pos_rows = g[g[target] == 1]
        if pos_rows.empty:
            continue
        # deployment start = last positive row lap + 1 within each contiguous block of positive rows
        laps = sorted(pos_rows["lap"])
        blocks, cur = [], [laps[0]]
        for x in laps[1:]:
            if x == cur[-1] + 1:
                cur.append(x)
            else:
                blocks.append(cur)
                cur = [x]
        blocks.append(cur)
        for b in blocks:
            total += 1
            if g[g["lap"].isin(b)]["alert"].any():
                detected += 1
    alerts = d["alert"].sum()
    false_alerts = int((d["alert"] & (d[target] == 0)).sum())
    _ = starts
    return {"deployments": total, "detected": detected, "event_recall": detected / total if total else np.nan,
            "alert_rate": float(alerts / len(d)) if len(d) else np.nan, "false_alerts": false_alerts,
            "false_alerts_per_race": false_alerts / max(d["race_id"].nunique(), 1), "threshold": threshold}


def _folds(df: pd.DataFrame) -> list[tuple[str, np.ndarray, np.ndarray]]:
    seasons = sorted(df["season"].unique())
    if len(seasons) >= 2:
        return [(str(S), (df["season"] < S).to_numpy(), (df["season"] == S).to_numpy()) for S in seasons[1:]]
    races = df.drop_duplicates("race_id").sort_values("date")["race_id"].tolist()
    cut = races[int(len(races) * 0.7)]
    order = {r: i for i, r in enumerate(races)}
    idx = df["race_id"].map(order)
    return [("chronological", (idx < order[cut]).to_numpy(), (idx >= order[cut]).to_numpy())]


def train_safety_car_models(cat: DataCatalog) -> dict[str, Any]:
    seed = get_settings().seed
    H = int(get_settings().get("models.safety_car.horizon_laps", 5))
    df = build_sc_dataset(cat.laps(), cat.race_events(), cat.race_control(), cat.weather(), cat.races(), H)
    if df.empty or df["race_id"].nunique() < 6:
        raise RuntimeError("not enough races with lap data for Safety Car modelling")
    save_frame(cat.dataset, GROUP, "dataset", df)
    folds = _folds(df)
    out: dict[str, Any] = {"rows": len(df), "races": int(df["race_id"].nunique()), "folds": [f[0] for f in folds]}
    oos_all = []
    for target, label in TARGETS.items():
        for fset in ("base", "full"):
            feats = BASE_FEATURES + (RC_FEATURES if fset == "full" else [])
            name = f"{target}_{fset}"
            tracker = RunTracker(f"{GROUP}.{name}", cat.dataset, {"horizon": H, "features": feats})
            preds: dict[str, list[np.ndarray]] = {m: [] for m in ("baseline", "logreg", "random_forest", "lightgbm",
                                                                  "xgboost")}
            thresholds: dict[str, list[float]] = {m: [] for m in preds}
            test_frames = []
            for _fold, tr, te in folds:
                train, test = df[tr], df[te]
                if train[target].sum() < 5 or test.empty:
                    continue
                test_frames.append(test)
                pw = float((train[target] == 0).sum() / max(train[target].sum(), 1))
                preds["baseline"].append(_baseline_prob(test, target, H))
                pb_tr = _baseline_prob(train, target, H)
                thresholds["baseline"].append(_best_threshold(train[target].to_numpy(), pb_tr))
                for m in ("logreg", "random_forest", "lightgbm", "xgboost"):
                    model = _model(m, seed, pw).fit(train[feats], train[target])
                    preds[m].append(model.predict_proba(test[feats])[:, 1])
                    thresholds[m].append(_best_threshold(train[target].to_numpy(),
                                                         model.predict_proba(train[feats])[:, 1]))
            if not test_frames:
                continue
            test_all = pd.concat(test_frames, ignore_index=True)
            y = test_all[target].to_numpy()
            rows = []
            for m, plist in preds.items():
                p = np.concatenate(plist)
                met = classification_metrics(y, p)
                met["ece"] = expected_calibration_error(y, p)
                met.update(event_recall(test_all, p, target, float(np.mean(thresholds[m])), H))
                rows.append({"model": m, **met})
                oos_all.append(pd.DataFrame({"race_id": test_all["race_id"], "lap": test_all["lap"], "target": target,
                                             "feature_set": fset, "model": m, "p": p, "y": y}))
            table = pd.DataFrame(rows)
            ml = table[table["model"] != "baseline"]
            best = str(ml.sort_values("pr_auc", ascending=False).iloc[0]["model"])
            best_p = np.concatenate(preds[best])
            final = _model(best, seed, 1.0).fit(df[feats], df[target])
            importance = {}
            if hasattr(final, "feature_importances_"):
                importance = dict(zip(feats, map(float, final.feature_importances_), strict=False))
            elif hasattr(final, "named_steps") and hasattr(final.named_steps["m"], "coef_"):
                importance = dict(zip(feats, map(float, final.named_steps["m"].coef_[0]), strict=False))
            elif hasattr(final, "named_steps") and hasattr(final.named_steps["m"], "feature_importances_"):
                importance = dict(zip(feats, map(float, final.named_steps["m"].feature_importances_), strict=False))
            save_artifact(cat.dataset, GROUP, name, {"model": final, "features": feats, "target": target,
                                                     "model_name": best, "horizon": H,
                                                     "threshold": float(np.mean(thresholds[best]))})
            card = ModelCard(
                name=name, group=GROUP, title=f"{label} within next {H} laps ({fset} features)",
                research_question="Can historical race conditions, timing-derived features, circuit characteristics "
                                  "and race-control information help predict race disruptions?",
                dataset=cat.dataset, target=f"{label} deployment starting on laps t+1..t+{H} (lap t green)",
                features=feats, architecture=f"Selected by pooled PR-AUC: {best}",
                baseline="Circuit prior (earlier races, shrunk to global) spread uniformly over the race",
                training_procedure="Rows: end of each green lap (t=0 = grid). Features only from laps <= t.",
                validation="Season-based rolling origin" if folds[0][0] != "chronological" else "Chronological race split",
                metrics={"comparison": table.to_dict(orient="records"),
                         "best": table[table["model"] == best].iloc[0].to_dict(),
                         "baseline": table[table["model"] == "baseline"].iloc[0].to_dict(),
                         "calibration": calibration_table(y, best_p, 8).to_dict(orient="records"),
                         "importance": importance},
                limitations=[
                    "Deployments are rare: a few dozen events per season, so metrics have wide uncertainty.",
                    "Most Safety Cars are triggered by sudden crashes that leave no trace in the preceding laps; "
                    "only the 'full' feature set sees yellow-flag messages, which can precede a deployment by "
                    "seconds (a near-reactive signal rather than a forecast).",
                    "Lap-level granularity; deployments within the current lap are not observable.",
                ] + (["Trained on SYNTHETIC demo data."] if cat.is_synthetic else []),
                data_summary={"rows": len(df), "positives": int(df[target].sum()), "races": int(df["race_id"].nunique())},
            )
            save_card(card)
            tracker.finish(card.metrics["best"])
            out[name] = {"best": best, "pr_auc": float(table.loc[table["model"] == best, "pr_auc"].iloc[0]),
                         "baseline_pr_auc": float(table.loc[table["model"] == "baseline", "pr_auc"].iloc[0]),
                         "prevalence": float(y.mean())}
            log.info("%s: %s", name, out[name])
    if oos_all:
        save_frame(cat.dataset, GROUP, "oos_predictions", pd.concat(oos_all, ignore_index=True))
    return out


def _best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    if y.sum() == 0:
        return 0.5
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-9)
    return float(thr[int(np.argmax(f1))]) if len(thr) else 0.5


def race_sc_timeline(cat: DataCatalog, race_id: str, target: str = "y_any", feature_set: str = "base") -> pd.DataFrame:
    """Out-of-sample predicted probabilities along a race (if the race is in a test fold)."""
    from apex.models.common import load_frame

    oos = load_frame(cat.dataset, GROUP, "oos_predictions")
    if oos is None:
        return pd.DataFrame()
    from apex.models.common import load_card

    card = load_card(cat.dataset, GROUP, f"{target}_{feature_set}")
    best = card["metrics"]["best"]["model"] if card else "lightgbm"
    o = oos[(oos["race_id"] == race_id) & (oos["target"] == target) & (oos["feature_set"] == feature_set)]
    o = o[o["model"].isin([best, "baseline"])]
    return o.pivot_table(index="lap", columns="model", values="p").reset_index().assign(best_model=best)
