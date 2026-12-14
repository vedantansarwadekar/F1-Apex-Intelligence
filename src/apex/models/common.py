"""Shared model infrastructure: metrics, artifact storage, model cards and run tracking."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn import metrics as skm

from apex.data.storage import MetadataStore
from apex.utils.paths import get_paths


# ------------------------------------------------------------------ metrics
def classification_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    out: dict[str, float] = {"n": int(len(y)), "positives": int(y.sum()), "base_rate": float(y.mean()) if len(y) else np.nan}
    if len(np.unique(y)) < 2:
        out.update({"log_loss": np.nan, "brier": float(np.mean((p - y) ** 2)), "roc_auc": np.nan, "pr_auc": np.nan})
        return out
    out["log_loss"] = float(skm.log_loss(y, p))
    out["brier"] = float(skm.brier_score_loss(y, p))
    out["roc_auc"] = float(skm.roc_auc_score(y, p))
    out["pr_auc"] = float(skm.average_precision_score(y, p))
    # Brier skill vs predicting the base rate
    ref = float(np.mean((y.mean() - y) ** 2))
    out["brier_skill"] = float(1 - out["brier"] / ref) if ref > 0 else np.nan
    return out


def regression_metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    y, yhat = np.asarray(y, dtype=float), np.asarray(yhat, dtype=float)
    m = ~(np.isnan(y) | np.isnan(yhat))
    y, yhat = y[m], yhat[m]
    if not len(y):
        return {"n": 0, "mae": np.nan, "rmse": np.nan}
    return {"n": int(len(y)), "mae": float(np.mean(np.abs(y - yhat))), "rmse": float(np.sqrt(np.mean((y - yhat) ** 2))),
            "bias": float(np.mean(yhat - y)), "r2": float(skm.r2_score(y, yhat)) if len(y) > 1 else np.nan}


def calibration_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10, strategy: str = "quantile") -> pd.DataFrame:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if len(y) == 0:
        return pd.DataFrame(columns=["bin", "mean_pred", "observed", "count"])
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    if len(edges) < 2:
        edges = np.array([0.0, 1.0])
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum():
            rows.append({"bin": b, "mean_pred": float(p[m].mean()), "observed": float(y[m].mean()), "count": int(m.sum())})
    return pd.DataFrame(rows)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    t = calibration_table(y, p, n_bins, strategy="uniform")
    if t.empty:
        return float("nan")
    return float((t["count"] * (t["mean_pred"] - t["observed"]).abs()).sum() / t["count"].sum())


def race_normalise(p: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Normalise probabilities so they sum to 1 within each race (for single-winner events)."""
    s = pd.Series(p).groupby(np.asarray(groups)).transform("sum").to_numpy()
    return np.where(s > 0, p / s, p)


def race_top1_accuracy(y: np.ndarray, p: np.ndarray, groups: np.ndarray) -> float:
    df = pd.DataFrame({"y": y, "p": p, "g": groups})
    hits = df.loc[df.groupby("g")["p"].idxmax(), "y"]
    return float(hits.mean()) if len(hits) else float("nan")


def race_spearman(y: np.ndarray, yhat: np.ndarray, groups: np.ndarray) -> float:
    df = pd.DataFrame({"y": y, "yh": yhat, "g": groups}).dropna()
    vals = [stats.spearmanr(g["y"], g["yh"]).statistic for _, g in df.groupby("g") if len(g) > 2]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.DataFrame):
        return to_jsonable(obj.to_dict(orient="records"))
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    return obj


# ------------------------------------------------------------------ model cards / artifacts
@dataclass
class ModelCard:
    name: str
    group: str
    title: str
    research_question: str
    dataset: str
    target: str
    features: list[str]
    architecture: str
    baseline: str
    training_procedure: str
    validation: str
    metrics: dict[str, Any] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)
    data_summary: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    trained_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(asdict(self))


def model_root(dataset: str) -> Path:
    p = get_paths().model_dir(dataset)
    p.mkdir(parents=True, exist_ok=True)
    return p


def artifact_path(dataset: str, group: str, name: str, suffix: str = ".joblib") -> Path:
    p = model_root(dataset) / group
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{name}{suffix}"


def save_artifact(dataset: str, group: str, name: str, obj: Any) -> Path:
    path = artifact_path(dataset, group, name)
    joblib.dump(obj, path)
    return path


_ARTIFACT_CACHE: dict[str, tuple[float, Any]] = {}


def load_artifact(dataset: str, group: str, name: str) -> Any | None:
    """Load a joblib artifact (cached per file modification time - artifacts are treated as read-only)."""
    path = artifact_path(dataset, group, name)
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    hit = _ARTIFACT_CACHE.get(str(path))
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        obj = joblib.load(path)
    except Exception:
        return None
    _ARTIFACT_CACHE[str(path)] = (mtime, obj)
    return obj


def save_card(card: ModelCard) -> Path:
    path = artifact_path(card.dataset, card.group, card.name, ".card.json")
    path.write_text(json.dumps(card.to_dict(), indent=2, default=str), encoding="utf-8")
    return path


def load_cards(dataset: str) -> list[dict[str, Any]]:
    root = model_root(dataset)
    cards = []
    for p in sorted(root.glob("*/*.card.json")):
        try:
            cards.append(json.loads(p.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return cards


def load_card(dataset: str, group: str, name: str) -> dict[str, Any] | None:
    p = artifact_path(dataset, group, name, ".card.json")
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def save_frame(dataset: str, group: str, name: str, df: pd.DataFrame) -> Path:
    path = artifact_path(dataset, group, name, ".parquet")
    df.to_parquet(path, index=False)
    return path


_FRAME_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}


def load_frame(dataset: str, group: str, name: str) -> pd.DataFrame | None:
    path = artifact_path(dataset, group, name, ".parquet")
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    hit = _FRAME_CACHE.get(str(path))
    if not hit or hit[0] != mtime:
        hit = (mtime, pd.read_parquet(path))
        _FRAME_CACHE[str(path)] = hit
    return hit[1].copy()


class RunTracker:
    """Minimal experiment tracker writing to the SQLite metadata store."""

    def __init__(self, model_name: str, dataset: str, params: dict[str, Any]) -> None:
        self.meta = MetadataStore(get_paths().metadata_db)
        self.run_id = self.meta.start_run(model_name, dataset, to_jsonable(params))

    def finish(self, metrics: dict[str, Any], artifact_dir: str = "", notes: str = "") -> None:
        self.meta.finish_run(self.run_id, to_jsonable(metrics), artifact_dir, notes)
