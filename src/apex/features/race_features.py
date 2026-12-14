"""Driver-race feature table for qualifying / race outcome models.

Leakage policy
--------------
* Every rolling/expanding statistic is computed on the driver's (or constructor's) *previous* races only
  (``shift(1)`` before rolling). Rows are ordered by race date.
* Championship points "before the race" exclude the same weekend's sprint.
* PRE-QUALIFYING features use only information available before qualifying of the target race.
* POST-QUALIFYING features add grid & qualifying results of the target race (known before the race start).
* Target columns (finish position, win, podium, DNF, ...) are never used as inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from apex.data.processing.status import dnf_cause

PRE_FEATURES = [
    "drv_starts", "drv_avg_finish_l5", "drv_avg_finish_l10", "drv_points_l5", "drv_win_rate_l10",
    "drv_podium_rate_l10", "drv_dnf_rate_l10", "drv_avg_grid_l5", "drv_avg_gain_l10", "drv_quali_pos_l5",
    "drv_quali_gap_l5", "drv_season_points_before", "drv_season_rank_before", "drv_prev_season_rank",
    "drv_circuit_avg_finish", "drv_circuit_starts", "drv_vs_teammate_l10",
    "con_avg_finish_l5", "con_points_l5", "con_dnf_rate_l20", "con_avg_grid_l5", "con_quali_gap_l5",
    "con_season_points_before", "con_season_rank_before", "round_frac",
]
POST_FEATURES = PRE_FEATURES + ["grid", "quali_position", "quali_gap_to_pole_pct", "quali_gap_to_teammate_pct",
                                "front_row"]
FEATURE_DESCRIPTIONS = {
    "drv_starts": "Number of previous race starts (experience)",
    "drv_avg_finish_l5": "Mean classified order over the previous 5 races",
    "drv_avg_finish_l10": "Mean classified order over the previous 10 races",
    "drv_points_l5": "Mean points over the previous 5 races",
    "drv_win_rate_l10": "Win rate over the previous 10 races",
    "drv_podium_rate_l10": "Podium rate over the previous 10 races",
    "drv_dnf_rate_l10": "DNF rate over the previous 10 races",
    "drv_avg_grid_l5": "Mean grid position over the previous 5 races",
    "drv_avg_gain_l10": "Mean places gained (grid - finish) over the previous 10 races",
    "drv_quali_pos_l5": "Mean qualifying position over the previous 5 races",
    "drv_quali_gap_l5": "Mean qualifying gap to pole (%) over the previous 5 races",
    "drv_season_points_before": "Championship points before this race (excl. same-weekend sprint)",
    "drv_season_rank_before": "Championship rank before this race",
    "drv_prev_season_rank": "Final championship rank in the previous season",
    "drv_circuit_avg_finish": "Mean finish at this circuit in previous visits",
    "drv_circuit_starts": "Previous starts at this circuit",
    "drv_vs_teammate_l10": "Mean finish difference vs teammate over previous 10 races (negative = ahead)",
    "con_avg_finish_l5": "Constructor mean finish over its previous 5 races",
    "con_points_l5": "Constructor mean points per race over its previous 5 races",
    "con_dnf_rate_l20": "Constructor DNF rate over its previous 20 car-races",
    "con_avg_grid_l5": "Constructor mean grid over its previous 5 races",
    "con_quali_gap_l5": "Constructor mean qualifying gap to pole (%) over previous 5 races",
    "con_season_points_before": "Constructor points before this race",
    "con_season_rank_before": "Constructor championship rank before this race",
    "round_frac": "Season progress (round / rounds in season)",
    "grid": "Starting grid position (pit-lane start = last)",
    "quali_position": "Qualifying position",
    "quali_gap_to_pole_pct": "Best qualifying time gap to pole (%)",
    "quali_gap_to_teammate_pct": "Best qualifying time gap to teammate (%)",
    "front_row": "Starts from the front row",
}
TARGETS = ["win", "podium", "points_finish", "position_order", "is_dnf", "dnf_mechanical", "dnf_incident",
           "pole", "quali_gap_target"]


def feature_min_season() -> int:
    """First season used by the race-outcome / DNF models (``models.race_prediction.first_feature_season``)."""
    from apex.config import get_settings

    return int(get_settings().get("models.race_prediction.first_feature_season", 2014))


def _roll(g: pd.core.groupby.SeriesGroupBy, n: int | None, how: str = "mean", min_periods: int = 1) -> pd.Series:
    if n is None:
        return g.transform(lambda s: getattr(s.shift(1).expanding(min_periods=min_periods), how)())
    return g.transform(lambda s: getattr(s.shift(1).rolling(n, min_periods=min_periods), how)())


def build_race_features(results: pd.DataFrame, qualifying: pd.DataFrame, races: pd.DataFrame,
                        sprint: pd.DataFrame | None = None, include_pending: pd.DataFrame | None = None,
                        min_season: int | None = None) -> pd.DataFrame:
    """Build the driver-race feature table.

    ``include_pending``: optional rows (race_id, driver_id, constructor_id) for an upcoming race without
    results; they receive features computed from all previous races and NaN targets.
    ``min_season``: ignore earlier seasons entirely (keeps feature semantics - e.g. career starts - identical
    between training and inference when the warehouse holds a longer history than the models use).
    """
    if min_season is not None:
        results = results[results["season"] >= min_season]
        qualifying = qualifying[qualifying["season"] >= min_season] if not qualifying.empty else qualifying
        if sprint is not None and not sprint.empty:
            sprint = sprint[sprint["season"] >= min_season]
    r = results.copy()
    r = r[~r["status_category"].isin(["did_not_start", "withdrawn"])]
    cols = ["race_id", "season", "round", "driver_id", "constructor_id", "grid", "position_order", "points",
            "is_dnf", "status_category"]
    r = r[cols].copy()
    if include_pending is not None and not include_pending.empty:
        pend = include_pending.copy()
        rinfo = races.set_index("race_id")
        pend["season"] = pend["race_id"].map(rinfo["season"])
        pend["round"] = pend["race_id"].map(rinfo["round"])
        for c in ("grid", "position_order", "points", "is_dnf", "status_category"):
            pend[c] = np.nan
        pend["is_pending"] = True
        r["is_pending"] = False
        r = pd.concat([r, pend[r.columns]], ignore_index=True)
    else:
        r["is_pending"] = False
    meta = races[["race_id", "date", "circuit_id"]]
    r = r.merge(meta, on="race_id", how="left")
    n_rounds = races.groupby("season")["round"].max()
    r["round_frac"] = r["round"] / r["season"].map(n_rounds)
    r = r.sort_values(["date", "race_id", "driver_id"]).reset_index(drop=True)

    # qualifying of the target race
    q = qualifying[["race_id", "driver_id", "position", "best_s"]].rename(columns={"position": "quali_position"})
    pole = q.groupby("race_id")["best_s"].transform("min")
    q["quali_gap_to_pole_pct"] = (q["best_s"] / pole - 1) * 100
    r = r.merge(q[["race_id", "driver_id", "quali_position", "quali_gap_to_pole_pct", "best_s"]],
                on=["race_id", "driver_id"], how="left")
    grp = r.groupby(["race_id", "constructor_id"])["best_s"]
    t_sum, t_cnt = grp.transform("sum"), grp.transform("count")
    mate_best = ((t_sum - r["best_s"]) / (t_cnt - 1)).where(t_cnt == 2)
    r["quali_gap_to_teammate_pct"] = (r["best_s"] / mate_best - 1) * 100

    # targets
    r["win"] = (r["position_order"] == 1).astype(float).where(~r["is_pending"])
    r["podium"] = (r["position_order"] <= 3).astype(float).where(~r["is_pending"])
    r["points_finish"] = (r["position_order"] <= 10).astype(float).where(~r["is_pending"])
    cause = r["status_category"].map(lambda c: dnf_cause(c) if isinstance(c, str) else "none")
    r["dnf_mechanical"] = (cause == "mechanical").astype(float).where(~r["is_pending"])
    r["dnf_incident"] = (cause == "incident").astype(float).where(~r["is_pending"])
    r["dnf_cause"] = cause.where(~r["is_pending"])
    r["is_dnf"] = r["is_dnf"].astype(float)
    r["pole"] = (r["quali_position"] == 1).astype(float).where(r["quali_position"].notna())
    r["quali_gap_target"] = r["quali_gap_to_pole_pct"]

    # grid: 0 = pit lane start -> back of the grid
    n_cars = r.groupby("race_id")["driver_id"].transform("count")
    r["grid"] = np.where(r["grid"] == 0, n_cars, r["grid"])
    r["front_row"] = (r["grid"] <= 2).astype(float).where(r["grid"].notna())
    r["gain"] = r["grid"] - r["position_order"]

    # ---------------- driver rolling form (previous races only)
    g = r.groupby("driver_id")
    r["drv_starts"] = g.cumcount()
    r["drv_avg_finish_l5"] = _roll(g["position_order"], 5)
    r["drv_avg_finish_l10"] = _roll(g["position_order"], 10)
    r["drv_points_l5"] = _roll(g["points"], 5)
    r["drv_win_rate_l10"] = _roll(g["win"], 10)
    r["drv_podium_rate_l10"] = _roll(g["podium"], 10)
    r["drv_dnf_rate_l10"] = _roll(g["is_dnf"], 10)
    r["drv_avg_grid_l5"] = _roll(g["grid"], 5)
    r["drv_avg_gain_l10"] = _roll(g["gain"], 10)
    r["drv_quali_pos_l5"] = _roll(g["quali_position"], 5)
    r["drv_quali_gap_l5"] = _roll(g["quali_gap_to_pole_pct"], 5)

    # championship standing before the race (race + sprint points of previous rounds)
    pts = r[["race_id", "driver_id", "constructor_id", "points"]].copy()
    if sprint is not None and not sprint.empty:
        sp = sprint.groupby(["race_id", "driver_id"])["points"].sum().rename("sprint_points").reset_index()
        pts = pts.merge(sp, on=["race_id", "driver_id"], how="left")
        pts["points"] = pts["points"].fillna(0) + pts["sprint_points"].fillna(0)
    r["_wk_points"] = pts["points"].fillna(0).to_numpy()
    gs = r.groupby(["season", "driver_id"])["_wk_points"]
    r["drv_season_points_before"] = gs.transform(lambda s: s.shift(1).cumsum()).fillna(0)
    r["drv_season_rank_before"] = r.groupby("race_id")["drv_season_points_before"].rank(ascending=False, method="min")
    r.loc[r["round"] == 1, "drv_season_rank_before"] = np.nan
    final = r[~r["is_pending"]].groupby(["season", "driver_id"])["_wk_points"].sum().reset_index()
    final["rank"] = final.groupby("season")["_wk_points"].rank(ascending=False, method="min")
    final["season"] = final["season"] + 1
    r = r.merge(final[["season", "driver_id", "rank"]].rename(columns={"rank": "drv_prev_season_rank"}),
                on=["season", "driver_id"], how="left")

    # circuit history
    gc = r.groupby(["driver_id", "circuit_id"])
    r["drv_circuit_avg_finish"] = gc["position_order"].transform(lambda s: s.shift(1).expanding().mean())
    r["drv_circuit_starts"] = gc.cumcount()

    # teammate delta
    team_mean = r.groupby(["race_id", "constructor_id"])["position_order"].transform("sum")
    team_n = r.groupby(["race_id", "constructor_id"])["position_order"].transform("count")
    mate = (team_mean - r["position_order"]) / (team_n - 1).replace(0, np.nan)
    r["_vs_mate"] = r["position_order"] - mate
    r["drv_vs_teammate_l10"] = _roll(r.groupby("driver_id")["_vs_mate"], 10)

    # ---------------- constructor form (aggregate per constructor-race, then roll)
    cr = r.groupby(["race_id", "constructor_id"], as_index=False).agg(
        date=("date", "first"), season=("season", "first"), c_finish=("position_order", "mean"),
        c_points=("points", "sum"), c_dnf=("is_dnf", "mean"), c_grid=("grid", "mean"),
        c_qgap=("quali_gap_to_pole_pct", "min"), c_wk_points=("_wk_points", "sum"),
        pending=("is_pending", "max"),
    ).sort_values(["date", "race_id"])
    gcn = cr.groupby("constructor_id")
    cr["con_avg_finish_l5"] = _roll(gcn["c_finish"], 5)
    cr["con_points_l5"] = _roll(gcn["c_points"], 5)
    cr["con_dnf_rate_l20"] = _roll(gcn["c_dnf"], 10)  # 10 races x 2 cars ~ 20 car-races
    cr["con_avg_grid_l5"] = _roll(gcn["c_grid"], 5)
    cr["con_quali_gap_l5"] = _roll(gcn["c_qgap"], 5)
    cr["con_season_points_before"] = cr.groupby(["season", "constructor_id"])["c_wk_points"].transform(
        lambda s: s.shift(1).cumsum()).fillna(0)
    cr["con_season_rank_before"] = cr.groupby("race_id")["con_season_points_before"].rank(ascending=False, method="min")
    first_round = r.groupby("race_id")["round"].first()
    cr.loc[cr["race_id"].map(first_round) == 1, "con_season_rank_before"] = np.nan
    con_cols = ["con_avg_finish_l5", "con_points_l5", "con_dnf_rate_l20", "con_avg_grid_l5", "con_quali_gap_l5",
                "con_season_points_before", "con_season_rank_before"]
    r = r.merge(cr[["race_id", "constructor_id", *con_cols]], on=["race_id", "constructor_id"], how="left")
    r = r.drop(columns=["_wk_points", "_vs_mate", "gain", "best_s"])
    return r.sort_values(["date", "race_id", "position_order"]).reset_index(drop=True)


def feature_columns(mode: str) -> list[str]:
    if mode not in ("pre", "post"):
        raise ValueError("mode must be 'pre' or 'post'")
    return list(PRE_FEATURES if mode == "pre" else POST_FEATURES)
