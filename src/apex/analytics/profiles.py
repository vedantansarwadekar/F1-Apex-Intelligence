"""Driver, constructor and circuit profile analytics (real data only; every figure is computed from the warehouse).

Definitions (shown in the UI where used):
* Championship position/titles: official final standings from Jolpica (``driver_standings`` /
  ``constructor_standings``); if a season is missing there, it is computed from awarded points (pre-1991 seasons
  with dropped scores can differ - flagged ``computed``).
* Pole position: qualifying P1 where qualifying data exists (Jolpica: 1994+), otherwise grid P1.
* Fastest laps: ``fastest_lap_rank == 1`` (published from 2004).
* Race unpredictability: 1 - Spearman correlation between grid and classified order, averaged over races.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from apex.analytics.historical import constructor_standings, driver_standings


# ------------------------------------------------------------------ standings
def official_standings(cat: Any, kind: str = "driver") -> pd.DataFrame:
    table = "driver_standings" if kind == "driver" else "constructor_standings"
    if cat.wh.has(table):
        df = cat.table(table)
        df["source"] = "official"
        return df
    return pd.DataFrame()


def season_final_standings(cat: Any, season: int, kind: str = "driver") -> pd.DataFrame:
    off = official_standings(cat, kind)
    if not off.empty and (off["season"] == season).any():
        s = off[off["season"] == season].copy()
        return s.rename(columns={"position": "rank"}).sort_values("rank")
    res = cat.results()
    s = driver_standings(res, cat.sprint_results(), season) if kind == "driver" else \
        constructor_standings(res, cat.sprint_results(), season)
    if not s.empty:
        s["season"], s["source"] = season, "computed"
    return s


# ------------------------------------------------------------------ helpers
def season_progress(cat: Any) -> pd.DataFrame:
    """season, scheduled, completed, complete (bool). A title exists only for a complete season: Jolpica's standings
    for a season in progress are the *current* standings, not final ones."""
    r = cat.races()
    if r.empty:
        return pd.DataFrame(columns=["season", "scheduled", "completed", "complete"])
    g = r.groupby("season").agg(scheduled=("race_id", "count"), completed=("has_results", lambda s: int(s.fillna(False).astype(bool).sum())))
    g["complete"] = g["completed"] == g["scheduled"]
    return g.reset_index()


def _mark_titles(seasons: pd.DataFrame, cat: Any, standings_round: dict[int, int] | None = None) -> pd.DataFrame:
    """Titles only for complete seasons whose stored standings are from the final round (else 'provisional')."""
    prog = season_progress(cat).set_index("season")
    sched = seasons["season"].map(prog["scheduled"])
    complete = seasons["season"].map(prog["complete"]).fillna(False).astype(bool)
    rnd = seasons["season"].map(standings_round or {})
    final = complete & (rnd.isna() | (rnd >= sched))
    seasons["season_complete"] = final
    seasons["champion"] = (seasons["champ_pos"] == 1) & final
    after = rnd.fillna(seasons["season"].map(prog["completed"])).fillna(0).astype(int).astype(str)
    seasons["champ_source"] = np.where(seasons["champ_pos"].isna(), "n/a",
                                       np.where(final, "official final standings", "provisional: standings after round " + after))
    return seasons


def main_team_by_season(res: pd.DataFrame) -> pd.DataFrame:
    """driver_id, season, constructor_id: the team a driver raced most often for in each season (vectorised)."""
    if res.empty:
        return pd.DataFrame(columns=["driver_id", "season", "constructor_id"])
    n = res.groupby(["driver_id", "season", "constructor_id"]).size().rename("n").reset_index()
    return (n.sort_values(["driver_id", "season", "n"], ascending=[True, True, False])
            .drop_duplicates(["driver_id", "season"])[["driver_id", "season", "constructor_id"]].reset_index(drop=True))


def _poles(res: pd.DataFrame, quali: pd.DataFrame) -> pd.Series:
    """Boolean per result row: pole position (qualifying P1 if qualifying exists for the race, else grid P1)."""
    q1 = set(zip(quali.loc[quali["position"] == 1, "race_id"], quali.loc[quali["position"] == 1, "driver_id"], strict=False)) \
        if not quali.empty else set()
    races_with_q = set(quali["race_id"]) if not quali.empty else set()
    return pd.Series([((r, d) in q1) if r in races_with_q else (g == 1) for r, d, g in
                      zip(res["race_id"], res["driver_id"], res["grid"], strict=False)], index=res.index)


# ------------------------------------------------------------------ drivers
def driver_career(cat: Any, driver_id: str) -> dict[str, Any]:
    res = cat.results()
    r = res[res["driver_id"] == driver_id].sort_values(["season", "round"]).copy()
    if r.empty:
        return {}
    q = cat.qualifying()
    r["pole"] = _poles(r, q[q["driver_id"] == driver_id] if not q.empty else q)
    r["win"] = r["position_order"] == 1
    r["podium"] = r["position_order"] <= 3
    r["fastest"] = r["fastest_lap_rank"] == 1
    r["started"] = r["status_category"] != "did_not_start"
    by = r.groupby("season")
    seasons = pd.DataFrame({
        "races": by["started"].sum(), "points": by["points"].sum(), "wins": by["win"].sum(), "podiums": by["podium"].sum(),
        "poles": by["pole"].sum(), "fastest_laps": by["fastest"].sum(), "dnfs": by["is_dnf"].sum(),
        "avg_finish": by["position"].mean(), "best_finish": by["position"].min(),
        "constructors": by["constructor_name"].apply(lambda s: " / ".join(dict.fromkeys(s.dropna()))),
    }).reset_index()
    seasons["constructor_id"] = seasons["season"].map(main_team_by_season(r).set_index("season")["constructor_id"])
    sprint = cat.sprint_results()
    if not sprint.empty:
        sp = sprint[sprint["driver_id"] == driver_id].groupby("season")["points"].sum()
        seasons["points"] = seasons["points"] + seasons["season"].map(sp).fillna(0)
    off = official_standings(cat, "driver")
    pos: dict[Any, Any] = {}
    rounds: dict[int, int] = {}
    if not off.empty:
        o = off[off["driver_id"] == driver_id]
        pos = dict(zip(o["season"], o["position"], strict=False))
        pts = dict(zip(o["season"], o["points"], strict=False))
        seasons["points"] = [pts.get(s, p) for s, p in zip(seasons["season"], seasons["points"], strict=False)]
        if "round" in off:
            rounds = off.groupby("season")["round"].max().astype(int).to_dict()
    seasons["champ_pos"] = seasons["season"].map(pos)
    seasons = _mark_titles(seasons, cat, rounds)
    d = cat.drivers()
    info = d[d["driver_id"] == driver_id].iloc[0].to_dict() if not d.empty and (d["driver_id"] == driver_id).any() else {}
    totals = {"starts": int(r["started"].sum()), "wins": int(r["win"].sum()), "podiums": int(r["podium"].sum()),
              "poles": int(r["pole"].sum()), "fastest_laps": int(r["fastest"].sum()), "titles": int(seasons["champion"].sum()),
              "points": float(seasons["points"].sum()), "dnfs": int(r["is_dnf"].sum()),
              "first_season": int(r["season"].min()), "last_season": int(r["season"].max()),
              "seasons": int(r["season"].nunique()), "best_champ": seasons["champ_pos"].min()}
    return {"info": info, "seasons": seasons, "races": r, "totals": totals}


def driver_circuit_matrix(career_races: pd.DataFrame, value: str = "position") -> pd.DataFrame:
    """Circuit x season matrix of classified position (NaN = DNF/not raced) for a driver."""
    r = career_races.copy()
    r["label"] = r["circuit_id"]
    m = r.pivot_table(index="label", columns="season", values=value, aggfunc="min")
    order = r.groupby("label").size().sort_values(ascending=False).index
    return m.reindex(order)


def rivalry(cat: Any, a: str, b: str) -> dict[str, Any]:
    res = cat.results()
    ra, rb = res[res["driver_id"] == a], res[res["driver_id"] == b]
    common = ra.merge(rb, on="race_id", suffixes=("_a", "_b"))
    both = common[~common["is_dnf_a"].astype(bool) & ~common["is_dnf_b"].astype(bool)]
    per_season = ra.groupby("season")["points"].sum().rename("a").to_frame().join(
        rb.groupby("season")["points"].sum().rename("b"), how="outer").fillna(0).reset_index()
    return {"common_races": int(len(common)), "both_finished": int(len(both)),
            "a_ahead": int((both["position_order_a"] < both["position_order_b"]).sum()),
            "b_ahead": int((both["position_order_a"] > both["position_order_b"]).sum()),
            "teammate_races": int((common["constructor_id_a"] == common["constructor_id_b"]).sum()),
            "per_season": per_season}


# ------------------------------------------------------------------ constructors
def constructor_history(cat: Any, constructor_id: str) -> dict[str, Any]:
    res = cat.results()
    r = res[res["constructor_id"] == constructor_id].sort_values(["season", "round"]).copy()
    if r.empty:
        return {}
    q = cat.qualifying()
    r["pole"] = _poles(r, q[q["constructor_id"] == constructor_id] if not q.empty else q)
    r["win"], r["podium"] = r["position_order"] == 1, r["position_order"] <= 3
    by = r.groupby("season")
    seasons = pd.DataFrame({
        "entries": by.size(), "races": by["race_id"].nunique(), "points": by["points"].sum(), "wins": by["win"].sum(),
        "podiums": by["podium"].sum(), "poles": by["pole"].sum(), "dnf_rate": by["is_dnf"].mean(),
        "drivers": by["full_name"].apply(lambda s: ", ".join(dict.fromkeys(s.dropna()))),
    }).reset_index()
    sprint = cat.sprint_results()
    if not sprint.empty:
        sp = sprint[sprint["constructor_id"] == constructor_id].groupby("season")["points"].sum()
        seasons["points"] = seasons["points"] + seasons["season"].map(sp).fillna(0)
    off = official_standings(cat, "constructor")
    rounds: dict[int, int] = {}
    if not off.empty:
        o = off[off["constructor_id"] == constructor_id]
        seasons["champ_pos"] = seasons["season"].map(dict(zip(o["season"], o["position"], strict=False)))
        pts = dict(zip(o["season"], o["points"], strict=False))
        seasons["points"] = [pts.get(s, p) for s, p in zip(seasons["season"], seasons["points"], strict=False)]
        if "round" in off:
            rounds = off.groupby("season")["round"].max().astype(int).to_dict()
    else:
        seasons["champ_pos"] = np.nan
    seasons = _mark_titles(seasons, cat, rounds)
    drivers = (r.groupby(["driver_id", "full_name", "driver_code"], dropna=False)
               .agg(seasons=("season", lambda s: f"{s.min()}-{s.max()}" if s.min() != s.max() else str(s.min())),
                    first=("season", "min"), last=("season", "max"), starts=("race_id", "nunique"),
                    points=("points", "sum"), wins=("win", "sum"), podiums=("podium", "sum"))
               .reset_index().sort_values(["last", "points"], ascending=[False, False]))
    c = cat.constructors()
    info = c[c["constructor_id"] == constructor_id].iloc[0].to_dict() if (c["constructor_id"] == constructor_id).any() else {}
    totals = {"seasons": int(r["season"].nunique()), "starts": int(r["race_id"].nunique()), "wins": int(r["win"].sum()),
              "podiums": int(r["podium"].sum()), "poles": int(r["pole"].sum()), "titles": int(seasons["champion"].sum()),
              "points": float(seasons["points"].sum()), "first_season": int(r["season"].min()),
              "last_season": int(r["season"].max())}
    return {"info": info, "seasons": seasons, "races": r, "drivers": drivers, "totals": totals}


def driver_movement(cat: Any, constructor_id: str) -> pd.DataFrame:
    """Previous team -> this team -> next team for every driver of the constructor (for a Sankey)."""
    res = cat.results()
    mine = set(res.loc[res["constructor_id"] == constructor_id, "driver_id"])
    seq = main_team_by_season(res[res["driver_id"].isin(mine)])
    rows = []
    for drv, g in seq.groupby("driver_id"):
        teams = g.sort_values("season")["constructor_id"].tolist()
        dedup = [t for i, t in enumerate(teams) if i == 0 or t != teams[i - 1]]
        for i, t in enumerate(dedup):
            if t == constructor_id:
                rows.append({"driver_id": drv, "prev": dedup[i - 1] if i > 0 else "(debut)",
                             "next": dedup[i + 1] if i + 1 < len(dedup) else "(current / retired)"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ circuits
def circuit_profile(cat: Any, circuit_id: str) -> dict[str, Any]:
    res = cat.results()
    r = res[res["circuit_id"] == circuit_id].copy()
    races = cat.races()
    rc = races[races["circuit_id"] == circuit_id]
    if r.empty:
        return {}
    q = cat.qualifying()
    q = q[q["circuit_id"] == circuit_id] if not q.empty else q
    winners = r[r["position_order"] == 1]
    pole_rows = q[q["position"] == 1] if not q.empty else q
    pole_win = winners.merge(pole_rows[["race_id", "driver_id"]], on=["race_id", "driver_id"], how="inner") if not pole_rows.empty else pd.DataFrame()
    races_with_q = winners["race_id"].isin(set(pole_rows["race_id"])) if not pole_rows.empty else pd.Series(dtype=bool)
    grid_win = winners[winners["grid"] == 1]
    spearman = []
    for _, g in r[(r["grid"] > 0)].groupby("race_id"):
        if len(g) > 5:
            rho = stats.spearmanr(g["grid"], g["position_order"]).statistic
            if not np.isnan(rho):
                spearman.append(rho)
    fl = r[r["fastest_lap_time_s"].notna()].sort_values("fastest_lap_time_s").head(1)
    hist = cat.table("circuit_history") if cat.wh.has("circuit_history") else pd.DataFrame()
    h = hist[hist["circuit_id"] == circuit_id].iloc[0].to_dict() if not hist.empty and (hist["circuit_id"] == circuit_id).any() else {}
    c = cat.circuits()
    info = c[c["circuit_id"] == circuit_id].iloc[0].to_dict() if (c["circuit_id"] == circuit_id).any() else {}
    return {
        "info": info, "history": h, "races": rc.sort_values("date"),
        "race_count_dataset": int(r["race_id"].nunique()),
        "seasons": sorted(int(s) for s in r["season"].unique()),
        "pole_to_win_rate": float(len(pole_win) / races_with_q.sum()) if len(pole_win) and races_with_q.sum() else
        (0.0 if not pole_rows.empty else np.nan),
        "pole_to_win_races": int(races_with_q.sum()) if not pole_rows.empty else 0,
        "grid1_win_rate": float(len(grid_win) / len(winners)) if len(winners) else np.nan,
        "unpredictability": float(1 - np.mean(spearman)) if spearman else np.nan,
        "fastest_lap": fl.iloc[0].to_dict() if not fl.empty else None,
        "winners": winners.sort_values("date", ascending=False),
    }


def circuit_winners_table(winners: pd.DataFrame) -> pd.DataFrame:
    w = winners.groupby(["driver_id", "full_name"]).agg(wins=("race_id", "count"), last=("season", "max")).reset_index()
    return w.sort_values(["wins", "last"], ascending=False)
