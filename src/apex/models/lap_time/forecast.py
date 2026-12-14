"""Inference: 1-5 lap forecasts for a driver's stint from a chosen origin lap."""

from __future__ import annotations

import numpy as np
import pandas as pd

from apex.data.catalog import DataCatalog
from apex.features.lap_features import build_forecast_pairs, prepare_laps
from apex.models.common import load_artifact
from apex.models.lap_time.trainer import GROUP, _design, _fill


def forecast_stint(cat: DataCatalog, race_id: str, driver: str, origin_lap: int) -> pd.DataFrame:
    """Columns: horizon, lap, predicted_s, naive_s, trend_s, actual_s. Empty if the origin lap is not usable
    (needs >= 3 clean laps in the current stint up to the origin)."""
    art = load_artifact(cat.dataset, GROUP, "multi_horizon")
    if art is None:
        return pd.DataFrame()
    df = prepare_laps(cat.laps(race_id), cat.weather(race_id), cat.races())
    df = df[df["driver_code"] == driver]
    pairs = build_forecast_pairs(df, require_target=False)
    rows = pairs[pairs["origin_lap"] == origin_lap]
    if rows.empty:
        return pd.DataFrame()
    X = _fill(_design(rows, art["features"], art["cats"]), art["medians"])
    pred = rows["ref_s"].to_numpy() + art["model"].predict(X)
    return pd.DataFrame({"horizon": rows["horizon"].to_numpy(), "lap": rows["origin_lap"].to_numpy() + rows["horizon"].to_numpy(),
                         "predicted_s": pred, "naive_s": rows["last_lap_s"].to_numpy(),
                         "trend_s": (rows["ref_s"] + rows["stint_slope"] * (rows["horizon"] + 1)).to_numpy(),
                         "actual_s": rows["target_s"].to_numpy(), "compound": rows["compound"].to_numpy(),
                         "tyre_age": rows["tyre_life_target"].to_numpy()})


def usable_origins(cat: DataCatalog, race_id: str, driver: str) -> list[int]:
    df = prepare_laps(cat.laps(race_id), cat.weather(race_id), cat.races())
    df = df[df["driver_code"] == driver]
    pairs = build_forecast_pairs(df, horizons=(1,), require_target=False)
    return sorted(int(x) for x in pairs["origin_lap"].unique()) if not pairs.empty else []


_ = np
