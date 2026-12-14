"""Tyre-degradation estimation.

Two complementary estimators on representative (green, non-pit, accurate, dry) race laps:

1. **Per-stint OLS** ``lap_time = a + b * tyre_life``. The raw slope ``b`` mixes tyre degradation with the
   fuel-burn effect (cars get ~0.03 s/kg lighter-faster every lap) and track evolution. A fuel-corrected
   slope adds the configured ASSUMPTION ``strategy.fuel_effect_s_per_lap``.

2. **Pooled race model** (identification through pit stops resetting tyre age while race lap keeps counting)::

       lap_time = alpha_driver + gamma_compound + beta_compound * tyre_life + phi * lap_number + e

   ``phi`` estimates the combined fuel + track-evolution trend (expected negative), ``beta_compound`` the
   degradation per lap of tyre age. HC3 robust standard errors.

Confounders that remain: traffic / dirty air, driver management (lift-and-coast), changing wind and
temperature, and tyre warm-up. Estimates are associations under this model, not causal tyre physics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from apex.config import get_settings

DRY = ("SOFT", "MEDIUM", "HARD")


def stint_fits(clean: pd.DataFrame, min_laps: int = 6) -> pd.DataFrame:
    fuel = float(get_settings().get("strategy.fuel_effect_s_per_lap", 0.055))
    rows = []
    for (rid, drv, stint), g in clean.groupby(["race_id", "driver_code", "stint"]):
        g = g.dropna(subset=["tyre_life", "lap_time_s"])
        if len(g) < min_laps or g["compound"].iloc[0] not in DRY:
            continue
        x, y = g["tyre_life"].to_numpy(dtype=float), g["lap_time_s"].to_numpy(dtype=float)
        if np.ptp(x) < 3:
            continue
        b, a = np.polyfit(x, y, 1)
        resid = y - (a + b * x)
        se = np.sqrt(np.sum(resid**2) / max(len(x) - 2, 1) / np.sum((x - x.mean()) ** 2))
        rows.append({"race_id": rid, "driver_code": drv, "stint": stint, "compound": g["compound"].iloc[0],
                     "team": g["team"].iloc[0] if "team" in g else None, "laps": len(g),
                     "start_age": float(x.min()), "end_age": float(x.max()), "first_lap": int(g["lap_number"].min()),
                     "intercept_s": float(a), "raw_slope_s_per_lap": float(b), "slope_se": float(se),
                     "fuel_corrected_slope_s_per_lap": float(b + fuel), "residual_std_s": float(resid.std())})
    return pd.DataFrame(rows)


def pooled_race_model(clean: pd.DataFrame, race_id: str) -> dict[str, Any] | None:
    d = clean[(clean["race_id"] == race_id) & clean["compound"].isin(DRY)].dropna(subset=["tyre_life", "lap_time_s"])
    if len(d) < 60 or d["compound"].nunique() < 1 or d["driver_code"].nunique() < 3:
        return None
    compounds = sorted(d["compound"].unique())
    formula = "lap_time_s ~ C(driver_code) + lap_number"
    if len(compounds) > 1:
        formula += " + C(compound) + C(compound):tyre_life"
    else:
        formula += " + tyre_life"
    try:
        fit = smf.ols(formula, data=d).fit(cov_type="HC3")
    except Exception:
        return None
    params, ci = fit.params, fit.conf_int()
    deg = {}
    for c in compounds:
        key = f"C(compound)[{c}]:tyre_life" if len(compounds) > 1 else "tyre_life"
        if key in params:
            deg[c] = {"slope_s_per_lap": float(params[key]), "ci_low": float(ci.loc[key, 0]),
                      "ci_high": float(ci.loc[key, 1]), "laps": int((d["compound"] == c).sum())}
    offsets = {compounds[0]: 0.0}
    for c in compounds[1:]:
        key = f"C(compound)[T.{c}]"
        if key in params:
            offsets[c] = float(params[key])
    return {
        "race_id": race_id, "n_laps": int(len(d)), "r2": float(fit.rsquared),
        "lap_trend_s_per_lap": float(params["lap_number"]),
        "lap_trend_ci": [float(ci.loc["lap_number", 0]), float(ci.loc["lap_number", 1])],
        "degradation": deg, "reference_compound": compounds[0],
        "compound_offsets": offsets, "residual_std_s": float(np.sqrt(fit.scale)),
        "intercept_median_s": float(d["lap_time_s"].median()),
    }


def degradation_curve(model: dict[str, Any], max_age: int = 40) -> pd.DataFrame:
    """Expected lap-time change vs tyre age per compound (relative to a new reference-compound tyre)."""
    rows = []
    for c, v in model["degradation"].items():
        off = model["compound_offsets"].get(c, 0.0)
        for age in range(1, max_age + 1):
            rows.append({"compound": c, "tyre_age": age, "delta_s": off + v["slope_s_per_lap"] * age,
                         "low": off + v["ci_low"] * age, "high": off + v["ci_high"] * age})
    return pd.DataFrame(rows)


def driver_degradation(fits: pd.DataFrame, race_id: str | None = None) -> pd.DataFrame:
    f = fits if race_id is None else fits[fits["race_id"] == race_id]
    if f.empty:
        return f
    return (f.groupby(["driver_code", "compound"])
            .agg(stints=("stint", "count"), laps=("laps", "sum"),
                 median_raw_slope=("raw_slope_s_per_lap", "median"),
                 median_fuel_corrected_slope=("fuel_corrected_slope_s_per_lap", "median"))
            .reset_index())


def expected_stint_length(slope_s_per_lap: float, pit_loss_s: float, quadratic: float = 0.0) -> float:
    """Tyre age at which the per-lap loss vs a fresh tyre repays a pit stop over the remaining stint
    (simple 'pit when cumulative excess loss > pit loss' heuristic under linear degradation)."""
    if slope_s_per_lap <= 0:
        return float("inf")
    # cumulative loss sum_{k=1..n} b*k = b n(n+1)/2 = pit_loss  -> n
    b = slope_s_per_lap
    return float((-1 + np.sqrt(1 + 8 * pit_loss_s / b)) / 2)


def pit_loss_estimate(laps: pd.DataFrame, race_id: str) -> dict[str, Any]:
    """Green-flag pit loss: (in-lap + out-lap) - 2 x driver's median clean lap of the race."""
    d = laps[(laps["race_id"] == race_id) & (laps["session_type"] == "R")]
    if d.empty:
        return {"pit_loss_s": np.nan, "n": 0}
    est = []
    for _drv, g in d.groupby("driver_code"):
        g = g.set_index("lap_number").sort_index()
        clean = g[(g["track_status"].astype(str) == "1") & ~g["is_pit_in_lap"].astype(bool)
                  & ~g["is_pit_out_lap"].astype(bool) & g["lap_time_s"].notna()]
        if len(clean) < 5:
            continue
        ref = clean["lap_time_s"].median()
        for ln in g.index[g["is_pit_in_lap"].astype(bool)]:
            if ln + 1 not in g.index:
                continue
            a, b = g.loc[ln], g.loc[ln + 1]
            if str(a["track_status"]) != "1" or str(b["track_status"]) != "1":
                continue
            if pd.isna(a["lap_time_s"]) or pd.isna(b["lap_time_s"]):
                continue
            loss = a["lap_time_s"] + b["lap_time_s"] - 2 * ref
            if 8 < loss < 60:
                est.append(loss)
    if not est:
        return {"pit_loss_s": np.nan, "n": 0}
    return {"pit_loss_s": float(np.median(est)), "n": len(est), "iqr": [float(np.percentile(est, 25)),
                                                                          float(np.percentile(est, 75))]}
