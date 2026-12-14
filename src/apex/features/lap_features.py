"""Lap-level features for lap-time forecasting and tyre-degradation modelling.

Forecast setting: standing at the end of lap ``t`` of a stint, predict the lap time of lap ``t+h``
(h = 1..5) of the *same stint* (no pit stop in between), on green-flag laps.

Target is expressed relative to a reference known at time t (mean of the driver's last 3 clean laps in the
stint), so the models learn degradation / fuel / traffic effects rather than absolute circuit pace.
Every feature is available at the end of lap t:
* last lap time, rolling stats of the stint so far, laps since stint start
* tyre compound, tyre age at t+h (deterministic if the car does not pit), lap number at t+h
* fuel proxy: laps remaining at t+h (fuel load decreases linearly through the race)
* track/air temperature and rainfall at lap t (from the weather feed, as-of join)
* running position and gap to the car ahead at the end of lap t (traffic proxy)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from apex.analytics.historical import representative_laps

DRY = ("SOFT", "MEDIUM", "HARD")
NUM_FEATURES = ["last_lap_s", "ref_s", "stint_lap_idx", "tyre_life_target", "lap_target", "race_frac_target",
                "laps_remaining_target", "last_minus_ref", "stint_slope", "track_temp", "air_temp", "rainfall",
                "position", "gap_ahead_s", "horizon", "field_median_s"]
CAT_FEATURES = ["compound", "circuit_id", "driver_code"]
SEQ_FEATURES = ["delta_ref", "tyre_life_norm", "race_frac", "is_soft", "is_medium", "is_hard", "track_temp_norm",
                "gap_ahead_norm"]


def _weather_asof(laps: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    if weather.empty or "lap_end_time_s" not in laps:
        laps = laps.copy()
        for c in ("track_temp", "air_temp", "rainfall"):
            laps[c] = np.nan
        return laps
    out = []
    w = weather.sort_values("time_s")
    for rid, g in laps.groupby("race_id"):
        wr = w[w["race_id"] == rid][["time_s", "track_temp", "air_temp", "rainfall"]]
        g = g.sort_values("lap_end_time_s")
        if wr.empty or g["lap_end_time_s"].isna().all():
            g = g.assign(track_temp=np.nan, air_temp=np.nan, rainfall=np.nan)
        else:
            g = pd.merge_asof(g, wr.rename(columns={"time_s": "lap_end_time_s"}).astype({"lap_end_time_s": float}),
                              on="lap_end_time_s", direction="backward")
        out.append(g)
    res = pd.concat(out, ignore_index=True)
    res["rainfall"] = res["rainfall"].astype(float)
    return res


def prepare_laps(laps: pd.DataFrame, weather: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    """Race laps with weather, traffic and race-progress columns (all laps, flagged ``clean``)."""
    df = laps[laps["session_type"] == "R"].copy()
    if df.empty:
        return df
    df = df.dropna(subset=["lap_end_time_s"]) if df["lap_end_time_s"].notna().any() else df
    df = _weather_asof(df, weather)
    total = df.groupby("race_id")["lap_number"].transform("max")
    df["race_laps"] = total
    df["race_frac"] = df["lap_number"] / total
    df = df.merge(races[["race_id", "circuit_id", "date"]], on="race_id", how="left")
    # gap to car ahead at the end of the lap
    df = df.sort_values(["race_id", "lap_number", "lap_end_time_s"])
    df["gap_ahead_s"] = df.groupby(["race_id", "lap_number"])["lap_end_time_s"].diff()
    clean = representative_laps(df)
    df["clean"] = df.index.isin(clean.index) & df["compound"].isin(DRY)
    return df.sort_values(["race_id", "driver_code", "lap_number"]).reset_index(drop=True)


def build_forecast_pairs(df: pd.DataFrame, horizons: tuple[int, ...] = (1, 2, 3, 4, 5),
                         require_target: bool = True) -> pd.DataFrame:
    """Rows (origin lap t, horizon h) with features at t and target lap t+h in the same stint.
    With ``require_target=False`` rows are produced for every horizon (target NaN when unobserved) -
    used for live forecasting from a given origin lap."""
    rows = []
    field_med = df[df["clean"]].groupby(["race_id", "lap_number"])["lap_time_s"].median()
    for (rid, drv, stint), g in df.groupby(["race_id", "driver_code", "stint"], sort=False):
        g = g.sort_values("lap_number")
        if g["clean"].sum() < 4:
            continue
        lt = g["lap_time_s"].to_numpy()
        clean = g["clean"].to_numpy()
        laps_n = g["lap_number"].to_numpy()
        tl = g["tyre_life"].to_numpy()
        stint_start = laps_n.min()
        idx_of = {ln: i for i, ln in enumerate(laps_n)}
        recs = g.to_dict("records")
        clean_hist: list[float] = []
        clean_laps_hist: list[int] = []
        for i in range(len(g)):
            if clean[i]:
                clean_hist.append(lt[i])
                clean_laps_hist.append(laps_n[i])
            if not clean[i] or len(clean_hist) < 3:
                continue
            ref = float(np.mean(clean_hist[-3:]))
            slope = float(np.polyfit(clean_laps_hist[-6:], clean_hist[-6:], 1)[0]) if len(clean_hist) >= 4 else 0.0
            row_t = recs[i]
            fm = field_med.get((rid, laps_n[i]), np.nan)
            for h in horizons:
                j = idx_of.get(laps_n[i] + h)
                observed = j is not None and clean[j]
                if require_target and not observed:
                    continue
                rows.append({
                    "race_id": rid, "driver_code": drv, "stint": stint, "origin_lap": int(laps_n[i]), "horizon": h,
                    "date": row_t["date"], "circuit_id": row_t["circuit_id"], "compound": row_t["compound"],
                    "team": row_t.get("team"),
                    "last_lap_s": lt[i], "ref_s": ref, "stint_lap_idx": int(laps_n[i] - stint_start + 1),
                    "tyre_life_target": float(tl[i] + h) if not np.isnan(tl[i]) else np.nan,
                    "lap_target": int(laps_n[i] + h), "race_frac_target": (laps_n[i] + h) / row_t["race_laps"],
                    "laps_remaining_target": float(row_t["race_laps"] - laps_n[i] - h),
                    "last_minus_ref": lt[i] - ref, "stint_slope": slope,
                    "track_temp": row_t.get("track_temp"), "air_temp": row_t.get("air_temp"),
                    "rainfall": row_t.get("rainfall"), "position": row_t.get("position"),
                    "gap_ahead_s": min(float(row_t["gap_ahead_s"]), 10.0) if not pd.isna(row_t.get("gap_ahead_s")) else 10.0,
                    "field_median_s": fm,
                    "target_s": float(lt[j]) if observed else np.nan,
                    "target_delta": float(lt[j] - ref) if observed else np.nan,
                })
    return pd.DataFrame(rows)


def chronological_split(df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15) -> dict[str, list[str]]:
    """Split race ids by race date (no lap from a race appears in two splits)."""
    races = df.drop_duplicates("race_id")[["race_id", "date"]].sort_values("date")["race_id"].tolist()
    n = len(races)
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    return {"train": races[: n - n_test - n_val], "val": races[n - n_test - n_val: n - n_test],
            "test": races[n - n_test:]}


def sequence_windows(df: pd.DataFrame, window: int = 5) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Windows of the last ``window`` clean laps in a stint -> next clean lap delta (h=1)."""
    X, y, meta = [], [], []
    for (rid, drv, stint), g in df[df["clean"]].groupby(["race_id", "driver_code", "stint"], sort=False):
        g = g.sort_values("lap_number")
        if len(g) < window + 1:
            continue
        lt = g["lap_time_s"].to_numpy()
        ln = g["lap_number"].to_numpy()
        comp = g["compound"].to_numpy()
        tl = g["tyre_life"].fillna(0).to_numpy()
        frac = g["race_frac"].to_numpy()
        tt = g["track_temp"].fillna(35).to_numpy() if "track_temp" in g else np.full(len(g), 35.0)
        gap = np.minimum(g["gap_ahead_s"].fillna(10).to_numpy(), 10.0)
        for i in range(window, len(g)):
            if ln[i] != ln[i - 1] + 1:  # require consecutive laps (no neutralised lap in between)
                continue
            ref = lt[i - 3:i].mean()
            feats = np.column_stack([
                lt[i - window:i] - ref, tl[i - window:i] / 40.0, frac[i - window:i],
                comp[i - window:i] == "SOFT", comp[i - window:i] == "MEDIUM", comp[i - window:i] == "HARD",
                (tt[i - window:i] - 35) / 10, gap[i - window:i] / 10,
            ]).astype(np.float32)
            X.append(feats)
            y.append(lt[i] - ref)
            meta.append({"race_id": rid, "driver_code": drv, "stint": stint, "lap": int(ln[i]), "ref_s": ref,
                         "last_lap_s": lt[i - 1], "target_s": lt[i], "date": g["date"].iloc[i]})
    if not X:
        return np.zeros((0, window, len(SEQ_FEATURES)), np.float32), np.zeros(0, np.float32), pd.DataFrame()
    return np.stack(X), np.asarray(y, np.float32), pd.DataFrame(meta)
