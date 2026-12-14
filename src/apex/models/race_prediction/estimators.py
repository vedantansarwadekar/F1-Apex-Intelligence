"""Candidate estimators and naive baselines for race-outcome prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class BucketRateBaseline(BaseEstimator):
    """P(y=1 | bucket of one feature), Laplace-smoothed. With ``rank_within_race`` the feature is first
    converted to its rank within the race (e.g. rank of recent form)."""

    def __init__(self, feature: str, rank_within_race: bool = False, max_bucket: int = 20, alpha: float = 1.0):
        self.feature = feature
        self.rank_within_race = rank_within_race
        self.max_bucket = max_bucket
        self.alpha = alpha

    def _bucket(self, X: pd.DataFrame) -> np.ndarray:
        v = X[self.feature]
        if self.rank_within_race:
            v = v.groupby(X["race_id"]).rank(method="first", na_option="bottom")
        return np.clip(np.nan_to_num(v.to_numpy(dtype=float), nan=self.max_bucket), 1, self.max_bucket).round()

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> BucketRateBaseline:
        b = self._bucket(X)
        y = np.asarray(y, dtype=float)
        self.prior_ = float(y.mean())
        df = pd.DataFrame({"b": b, "y": y}).groupby("b")["y"].agg(["sum", "count"])
        self.rates_ = ((df["sum"] + self.alpha * self.prior_) / (df["count"] + self.alpha)).to_dict()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.array([self.rates_.get(b, self.prior_) for b in self._bucket(X)])
        return np.column_stack([1 - p, p])


class RankBaseline(BaseEstimator):
    """Regression baseline: predict the target from one feature (optionally its within-race rank)."""

    def __init__(self, feature: str, rank_within_race: bool = False):
        self.feature = feature
        self.rank_within_race = rank_within_race

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> RankBaseline:
        self.fill_ = float(np.nanmedian(np.asarray(y, dtype=float)))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        v = X[self.feature]
        if self.rank_within_race:
            v = v.groupby(X["race_id"]).rank(method="first", na_option="bottom")
        return np.nan_to_num(v.to_numpy(dtype=float), nan=self.fill_)


def make_classifier(name: str, seed: int, params: dict[str, Any] | None = None) -> Any:
    params = params or {}
    if name == "logreg":
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                         ("model", LogisticRegression(C=params.get("C", 0.3), max_iter=3000))])
    if name == "random_forest":
        return Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=10, max_features=0.5,
                                                          n_jobs=-1, random_state=seed))])
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        base = dict(n_estimators=350, learning_rate=0.03, num_leaves=15, min_child_samples=25, subsample=0.8,
                    subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1)
        base.update(params)
        return LGBMClassifier(**base)
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(n_estimators=350, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                             min_child_weight=3, reg_lambda=1.0, eval_metric="logloss", tree_method="hist",
                             random_state=seed, n_jobs=4)
    raise ValueError(name)


def make_regressor(name: str, seed: int, params: dict[str, Any] | None = None) -> Any:
    params = params or {}
    if name == "ridge":
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                         ("model", Ridge(alpha=params.get("alpha", 3.0)))])
    if name == "random_forest":
        return Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("model", RandomForestRegressor(n_estimators=300, min_samples_leaf=10, max_features=0.5,
                                                         n_jobs=-1, random_state=seed))])
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        base = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=25, subsample=0.8,
                    subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1)
        base.update(params)
        return LGBMRegressor(**base)
    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                            min_child_weight=3, reg_lambda=1.0, tree_method="hist", random_state=seed, n_jobs=4)
    raise ValueError(name)


def make_quantile(alpha: float, seed: int) -> Any:
    from lightgbm import LGBMRegressor

    return LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=300, learning_rate=0.03, num_leaves=15,
                         min_child_samples=25, random_state=seed, verbose=-1)


def tree_contributions(model: Any, X: pd.DataFrame) -> np.ndarray | None:
    """Exact TreeSHAP contributions (last column = expected value) for LightGBM / XGBoost models."""
    name = type(model).__name__
    if name.startswith("LGBM"):
        return np.asarray(model.predict(X, pred_contrib=True))
    if name.startswith("XGB"):
        import xgboost as xgb

        return np.asarray(model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True))
    return None
