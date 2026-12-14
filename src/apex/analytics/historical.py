"""Historical analytics on race results, qualifying and pit stops.

All functions are pure: they take catalog DataFrames and return DataFrames/dicts ready for charts.
Statistical methods: bootstrap confidence intervals, exact binomial sign tests for teammate battles,
OLS trend slopes with p-values.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


# ------------------------------------------------------------------ standings
def season_points(results: pd.DataFrame, sprint: pd.DataFrame | None, season: int) -> pd.DataFrame:
    """Per-driver per-round points including sprint points (long format)."""
    r = results[results["season"] == season][["race_id", "round", "driver_id", "constructor_id", "points"]].copy()
    if sprint is not None and not sprint.empty:
        s = sprint[sprint["season"] == season][["race_id", "round", "driver_id", "constructor_id", "points"]]
        r = pd.concat([r, s], ignore_index=True)
    return r.groupby(["race_id", "round", "driver_id", "constructor_id"], as_index=False)["points"].sum()


def driver_standings(results: pd.DataFrame, sprint: pd.DataFrame | None, season: int,
                     up_to_round: int | None = None) -> pd.DataFrame:
    pts = season_points(results, sprint, season)
    res = results[results["season"] == season]
    if up_to_round is not None:
        pts = pts[pts["round"] <= up_to_round]
        res = res[res["round"] <= up_to_round]
    if pts.empty:
        return pd.DataFrame()
    agg = pts.groupby("driver_id", as_index=False)["points"].sum()
    wins = res[res["position_order"] == 1].groupby("driver_id").size().rename("wins")
    podiums = res[res["position_order"] <= 3].groupby("driver_id").size().rename("podiums")
    last_team = res.sort_values("round").groupby("driver_id")["constructor_id"].last()
    out = agg.merge(wins, on="driver_id", how="left").merge(podiums, on="driver_id", how="left")
    out["constructor_id"] = out["driver_id"].map(last_team)
    out[["wins", "podiums"]] = out[["wins", "podiums"]].fillna(0).astype(int)
    # Tie-break: points, then wins, then best positions (approximation of the FIA countback)
    out = out.sort_values(["points", "wins", "podiums"], ascending=False).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return _attach_names(out, results)


def constructor_standings(results: pd.DataFrame, sprint: pd.DataFrame | None, season: int,
                          up_to_round: int | None = None) -> pd.DataFrame:
    pts = season_points(results, sprint, season)
    res = results[results["season"] == season]
    if up_to_round is not None:
        pts = pts[pts["round"] <= up_to_round]
        res = res[res["round"] <= up_to_round]
    if pts.empty:
        return pd.DataFrame()
    agg = pts.groupby("constructor_id", as_index=False)["points"].sum()
    wins = res[res["position_order"] == 1].groupby("constructor_id").size().rename("wins")
    out = agg.merge(wins, on="constructor_id", how="left").fillna({"wins": 0})
    out["wins"] = out["wins"].astype(int)
    out = out.sort_values(["points", "wins"], ascending=False).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    names = results.drop_duplicates("constructor_id").set_index("constructor_id").get("constructor_name")
    if names is not None:
        out["constructor_name"] = out["constructor_id"].map(names)
    return out


def points_progression(results: pd.DataFrame, sprint: pd.DataFrame | None, season: int,
                       by: str = "driver_id") -> pd.DataFrame:
    pts = season_points(results, sprint, season)
    if pts.empty:
        return pts
    g = pts.groupby([by, "round"], as_index=False)["points"].sum().sort_values("round")
    full = g.pivot(index="round", columns=by, values="points").fillna(0).cumsum()
    long = full.reset_index().melt(id_vars="round", var_name=by, value_name="cumulative_points")
    races = results[results["season"] == season].drop_duplicates("round").set_index("round")["race_name"]
    long["race_name"] = long["round"].map(races)
    return _attach_names(long, results) if by == "driver_id" else long


def _attach_names(df: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    if "driver_id" in df.columns and "full_name" in results.columns:
        names = results.drop_duplicates("driver_id").set_index("driver_id")
        df["driver_name"] = df["driver_id"].map(names["full_name"])
        df["driver_code"] = df["driver_id"].map(names["driver_code"])
    if "constructor_id" in df.columns and "constructor_name" in results.columns:
        cn = results.drop_duplicates("constructor_id").set_index("constructor_id")["constructor_name"]
        df["constructor_name"] = df["constructor_id"].map(cn)
    return df


# ------------------------------------------------------------------ summaries
def driver_season_summary(results: pd.DataFrame, qualifying: pd.DataFrame | None = None) -> pd.DataFrame:
    r = results.copy()
    r["finished"] = r["status_category"].isin(["finished", "lapped"])
    r["gain"] = np.where(r["grid"] > 0, r["grid"] - r["position_order"], np.nan)
    g = r.groupby(["season", "driver_id"])
    out = pd.DataFrame({
        "races": g.size(),
        "points": g["points"].sum(),
        "wins": g.apply(lambda x: int((x["position_order"] == 1).sum()), include_groups=False),
        "podiums": g.apply(lambda x: int((x["position_order"] <= 3).sum()), include_groups=False),
        "avg_finish": g["position"].mean(),
        "median_finish": g["position"].median(),
        "avg_grid": g["grid"].apply(lambda s: s[s > 0].mean()),
        "avg_positions_gained": g["gain"].mean(),
        "dnfs": g["is_dnf"].sum(),
        "finish_std": g["position"].std(),
        "constructor_id": g["constructor_id"].last(),
    }).reset_index()
    out["dnf_rate"] = out["dnfs"] / out["races"]
    if qualifying is not None and not qualifying.empty:
        poles = qualifying[qualifying["position"] == 1].groupby(["season", "driver_id"]).size().rename("poles")
        out = out.merge(poles, on=["season", "driver_id"], how="left")
        out["poles"] = out["poles"].fillna(0).astype(int)
    return _attach_names(out, results)


def constructor_season_summary(results: pd.DataFrame) -> pd.DataFrame:
    g = results.groupby(["season", "constructor_id"])
    out = pd.DataFrame({
        "entries": g.size(),
        "points": g["points"].sum(),
        "wins": g.apply(lambda x: int((x["position_order"] == 1).sum()), include_groups=False),
        "podiums": g.apply(lambda x: int((x["position_order"] <= 3).sum()), include_groups=False),
        "avg_finish": g["position"].mean(),
        "dnf_rate": g["is_dnf"].mean(),
        "mechanical_dnf_rate": g["status_category"].apply(lambda s: (s == "mechanical").mean()),
    }).reset_index()
    return _attach_names(out, results)


# ------------------------------------------------------------------ teammates
def teammate_head_to_head(results: pd.DataFrame, qualifying: pd.DataFrame, driver_id: str,
                          season: int | None = None) -> pd.DataFrame:
    """Race and qualifying head-to-head versus each teammate with an exact binomial sign test."""
    r = results if season is None else results[results["season"] == season]
    q = qualifying if season is None else qualifying[qualifying["season"] == season]
    mine = r[r["driver_id"] == driver_id][["race_id", "season", "constructor_id", "position_order", "is_dnf"]]
    mates = r.merge(mine[["race_id", "constructor_id"]], on=["race_id", "constructor_id"])
    mates = mates[mates["driver_id"] != driver_id]
    rows = []
    for mate_id, grp in mates.groupby("driver_id"):
        pair = mine.merge(grp[["race_id", "position_order", "is_dnf"]], on="race_id", suffixes=("", "_mate"))
        both_fin = pair[~pair["is_dnf"] & ~pair["is_dnf_mate"]]
        race_w = int((both_fin["position_order"] < both_fin["position_order_mate"]).sum())
        race_n = len(both_fin)
        qm = q[q["driver_id"] == driver_id][["race_id", "position"]].merge(
            q[q["driver_id"] == mate_id][["race_id", "position"]], on="race_id", suffixes=("", "_mate"))
        qm = qm[qm["race_id"].isin(pair["race_id"])]
        quali_w = int((qm["position"] < qm["position_mate"]).sum())
        quali_n = len(qm)
        rows.append({
            "teammate_id": mate_id, "races_together": len(pair),
            "race_wins": race_w, "race_comparisons": race_n,
            "race_p_value": stats.binomtest(race_w, race_n).pvalue if race_n else np.nan,
            "quali_wins": quali_w, "quali_comparisons": quali_n,
            "quali_p_value": stats.binomtest(quali_w, quali_n).pvalue if quali_n else np.nan,
            "seasons": ", ".join(str(s) for s in sorted(pair["season"].unique())) if "season" in pair else "",
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        names = results.drop_duplicates("driver_id").set_index("driver_id")["full_name"]
        out["teammate_name"] = out["teammate_id"].map(names)
    return out


# ------------------------------------------------------------------ qualifying
def qualifying_gaps(qualifying: pd.DataFrame, season: int) -> pd.DataFrame:
    """Gap of each driver's best qualifying time to pole, in percent, per race."""
    q = qualifying[(qualifying["season"] == season) & qualifying["best_s"].notna()].copy()
    if q.empty:
        return q
    pole = q.groupby("race_id")["best_s"].transform("min")
    q["gap_to_pole_pct"] = (q["best_s"] / pole - 1) * 100
    return q


def qualifying_summary(qualifying: pd.DataFrame, season: int) -> pd.DataFrame:
    q = qualifying_gaps(qualifying, season)
    if q.empty:
        return q
    g = q.groupby("driver_id")
    out = pd.DataFrame({
        "sessions": g.size(), "avg_position": g["position"].mean(), "poles": g["position"].apply(lambda s: (s == 1).sum()),
        "q3_appearances": g["q3_s"].apply(lambda s: s.notna().sum()),
        "median_gap_to_pole_pct": g["gap_to_pole_pct"].median(),
    }).reset_index()
    names = qualifying.drop_duplicates("driver_id").set_index("driver_id")
    out["driver_name"] = out["driver_id"].map(names["full_name"]) if "full_name" in names else out["driver_id"]
    out["driver_code"] = out["driver_id"].map(names["code"]) if "code" in names else None
    return out.sort_values("avg_position").reset_index(drop=True)


# ------------------------------------------------------------------ circuits
def circuit_performance(results: pd.DataFrame, circuit_id: str, min_starts: int = 2) -> pd.DataFrame:
    r = results[results["circuit_id"] == circuit_id]
    if r.empty:
        return r
    g = r.groupby("driver_id")
    out = pd.DataFrame({
        "starts": g.size(), "wins": g["position_order"].apply(lambda s: (s == 1).sum()),
        "podiums": g["position_order"].apply(lambda s: (s <= 3).sum()), "avg_finish": g["position"].mean(),
        "best_finish": g["position"].min(), "dnfs": g["is_dnf"].sum(),
    }).reset_index()
    out = out[out["starts"] >= min_starts]
    return _attach_names(out, results).sort_values(["wins", "podiums", "avg_finish"],
                                                    ascending=[False, False, True]).reset_index(drop=True)


def circuit_winners(results: pd.DataFrame, circuit_id: str) -> pd.DataFrame:
    r = results[(results["circuit_id"] == circuit_id) & (results["position_order"] == 1)]
    return r[["season", "race_name", "full_name", "constructor_name", "grid"]].sort_values("season", ascending=False)


# ------------------------------------------------------------------ pit stops
def pitstop_summary(pit_stops: pd.DataFrame, results: pd.DataFrame, season: int | None = None,
                    max_duration_s: float = 60.0) -> dict[str, pd.DataFrame]:
    """Pit-lane duration statistics. Durations > ``max_duration_s`` (red-flag / repairs) are excluded."""
    if pit_stops.empty:
        return {"by_team": pd.DataFrame(), "per_race": pd.DataFrame(), "stops": pd.DataFrame()}
    ps = pit_stops[["race_id", "driver_id", "stop", "lap", "duration_s"]].merge(results[["race_id", "driver_id", "constructor_id", "constructor_name", "season", "round",
                                  "race_name", "full_name"]], on=["race_id", "driver_id"], how="left")
    if season is not None:
        ps = ps[ps["season"] == season]
    clean = ps[ps["duration_s"].between(5, max_duration_s)]
    by_team = clean.groupby("constructor_name")["duration_s"].agg(["count", "median", "mean", "std", "min"]).reset_index()
    by_team = by_team.sort_values("median")
    per_race = ps.groupby(["race_id", "race_name", "round"]).agg(
        stops=("stop", "size"), drivers=("driver_id", "nunique"), median_duration_s=("duration_s", "median")
    ).reset_index()
    per_race["stops_per_driver"] = per_race["stops"] / per_race["drivers"]
    return {"by_team": by_team, "per_race": per_race.sort_values("round"), "stops": clean}


# ------------------------------------------------------------------ DNFs
def dnf_breakdown(results: pd.DataFrame, by: str = "season") -> pd.DataFrame:
    r = results[results["status_category"] != "did_not_start"]
    tab = (r.assign(dnf=r["is_dnf"]).groupby([by, "status_category"]).size().unstack(fill_value=0))
    tab["starts"] = tab.sum(axis=1)
    tab["dnf_rate"] = r.groupby(by)["is_dnf"].mean()
    return tab.reset_index()


# ------------------------------------------------------------------ consistency & trends
def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) < 3:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def driver_consistency(results: pd.DataFrame, season: int) -> pd.DataFrame:
    r = results[(results["season"] == season) & results["position"].notna()]
    rows = []
    for drv, grp in r.groupby("driver_id"):
        pos = grp["position"].to_numpy(dtype=float)
        lo, hi = bootstrap_ci(pos)
        rows.append({"driver_id": drv, "finishes": len(pos), "mean_finish": pos.mean(), "ci_low": lo, "ci_high": hi,
                     "std_finish": pos.std(ddof=1) if len(pos) > 1 else np.nan,
                     "iqr_finish": float(np.subtract(*np.percentile(pos, [75, 25]))) if len(pos) else np.nan})
    out = pd.DataFrame(rows)
    return _attach_names(out, results).sort_values("mean_finish") if not out.empty else out


def lap_time_consistency(laps: pd.DataFrame) -> pd.DataFrame:
    """Coefficient of variation of representative race laps (green flag, no pit in/out, accurate)."""
    if laps.empty:
        return laps
    clean = representative_laps(laps)
    g = clean.groupby(["race_id", "driver_code"])["lap_time_s"]
    out = pd.DataFrame({"laps": g.size(), "median_s": g.median(), "std_s": g.std()}).reset_index()
    out["cv_pct"] = out["std_s"] / out["median_s"] * 100
    return out


def representative_laps(laps: pd.DataFrame, max_rel: float = 1.07) -> pd.DataFrame:
    """Green-flag, non-pit, accurate laps excluding lap 1 and outliers (> max_rel x driver median)."""
    m = (laps["lap_time_s"].notna() & ~laps["is_pit_in_lap"].fillna(False).astype(bool)
         & ~laps["is_pit_out_lap"].fillna(False).astype(bool) & (laps["lap_number"] > 1)
         & laps["track_status"].astype(str).isin(["1", "nan", "None"]))
    if "is_accurate" in laps:
        m &= laps["is_accurate"].fillna(False).astype(bool)
    clean = laps[m].copy()
    if clean.empty:
        return clean
    med = clean.groupby(["race_id", "driver_code"])["lap_time_s"].transform("median")
    return clean[clean["lap_time_s"] <= med * max_rel]


def performance_trend(results: pd.DataFrame, driver_id: str, window: int = 5) -> dict[str, Any]:
    r = results[(results["driver_id"] == driver_id)].sort_values(["season", "round"]).copy()
    if r.empty:
        return {"data": r, "slope_per_race": np.nan, "p_value": np.nan}
    r["race_index"] = np.arange(len(r))
    r["rolling_finish"] = r["position_order"].rolling(window, min_periods=1).mean()
    r["rolling_points"] = r["points"].rolling(window, min_periods=1).mean()
    recent = r.tail(20)
    if len(recent) >= 5:
        lr = stats.linregress(recent["race_index"], recent["position_order"])
        slope, p = float(lr.slope), float(lr.pvalue)
    else:
        slope, p = np.nan, np.nan
    return {"data": r, "slope_per_race": slope, "p_value": p, "window": window}


# ------------------------------------------------------------------ race summary
def race_summary(results: pd.DataFrame, qualifying: pd.DataFrame, pit_stops: pd.DataFrame,
                 race_events: pd.DataFrame, race_id: str, events_known: bool = False) -> dict[str, Any]:
    """Key facts for a race. ``events_known``: lap timing exists for the race, so 0 SC is a real zero."""
    r = results[results["race_id"] == race_id].sort_values("position_order")
    if r.empty:
        return {}
    q = qualifying[qualifying["race_id"] == race_id] if not qualifying.empty else qualifying
    winner = r.iloc[0]
    pole = q[q["position"] == 1].iloc[0] if not q.empty and (q["position"] == 1).any() else None
    fl = r[r["fastest_lap_rank"] == 1]
    ps = pit_stops[pit_stops["race_id"] == race_id] if not pit_stops.empty else pit_stops
    ev = race_events[race_events["race_id"] == race_id] if not race_events.empty else race_events
    return {
        "race_id": race_id, "race_name": winner.get("race_name"), "season": int(winner["season"]),
        "round": int(winner["round"]), "date": winner.get("date"),
        "winner": winner.get("full_name"), "winner_team": winner.get("constructor_name"),
        "winner_grid": int(winner["grid"]),
        "pole": pole.get("full_name") if pole is not None else None,
        "pole_time_s": float(pole["best_s"]) if pole is not None else None,
        "fastest_lap_driver": fl.iloc[0]["full_name"] if not fl.empty else None,
        "fastest_lap_s": float(fl.iloc[0]["fastest_lap_time_s"]) if not fl.empty else None,
        "fastest_lap_number": float(fl.iloc[0]["fastest_lap_number"]) if not fl.empty else None,
        "starters": int((r["status_category"] != "did_not_start").sum()),
        "dnfs": int(r["is_dnf"].sum()),
        "pit_stops": int(len(ps)) if ps is not None else 0,
        "safety_cars": int((ev["event_type"] == "SC").sum()) if events_known else None,
        "vscs": int((ev["event_type"] == "VSC").sum()) if events_known else None,
        "red_flags": int((ev["event_type"] == "RED").sum()) if events_known else None,
        "events_available": events_known,
    }
