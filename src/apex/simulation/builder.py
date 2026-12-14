"""Build simulator inputs (entrants, pace, DNF risk, strategies) for a race from the data catalog."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from apex.analytics.historical import representative_laps
from apex.data.catalog import DataCatalog
from apex.simulation.race_sim import Entrant, Scenario, simulate_race
from apex.strategy.calibration import get_params
from apex.strategy.dp import solve
from apex.strategy.model import StrategyParams, default_params

PACE_SOURCES = {
    "recent_form": "Median representative race pace in the driver's previous 5 races with lap data (pre-race info)",
    "race_actual": "Pace observed in this race (what-if replay of a past race; uses post-race information)",
}


def _pace_from_laps(laps: pd.DataFrame) -> pd.Series:
    """Per-driver pace offset (fraction of field median) for one race."""
    clean = representative_laps(laps)
    if clean.empty:
        return pd.Series(dtype=float)
    med = clean.groupby("driver_code")["lap_time_s"].median()
    return med / med.median() - 1


def pace_offsets(cat: DataCatalog, race_id: str, source: str, base_lap: float, n_prev: int = 5) -> pd.Series:
    if source == "race_actual":
        return _pace_from_laps(cat.laps(race_id)) * base_lap
    races = cat.races()
    date = races.loc[races["race_id"] == race_id, "date"]
    lap_races = races[races["race_id"].isin(cat.lap_race_ids())]
    if not date.empty:
        lap_races = lap_races[lap_races["date"] < date.iloc[0]]
    prev = lap_races.sort_values("date")["race_id"].tolist()[-n_prev:]
    frames = [_pace_from_laps(cat.laps(r)).rename(r) for r in prev]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.Series(dtype=float)
    return pd.concat(frames, axis=1).median(axis=1) * base_lap


def entry_list(cat: DataCatalog, race_id: str) -> pd.DataFrame:
    """Drivers with grid positions: actual grid for past races, qualifying if available, else last race order."""
    res = cat.results()
    r = res[res["race_id"] == race_id]
    if not r.empty:
        r = r[r["status_category"] != "did_not_start"]
        grid = r["grid"].replace(0, len(r))
        return pd.DataFrame({"driver_id": r["driver_id"], "code": r["driver_code"], "team": r["constructor_name"],
                             "grid": grid.astype(int), "grid_source": "actual grid"}).sort_values("grid")
    q = cat.qualifying()
    q = q[q["race_id"] == race_id]
    if not q.empty:
        return pd.DataFrame({"driver_id": q["driver_id"], "code": q["code"], "team": q["constructor_name"],
                             "grid": q["position"].astype(int), "grid_source": "qualifying (pre-penalty)"})
    last_id = res.sort_values("date")["race_id"].iloc[-1]
    last = res[(res["race_id"] == last_id) & (res["status_category"] != "did_not_start")].sort_values("position_order")
    return pd.DataFrame({"driver_id": last["driver_id"], "code": last["driver_code"], "team": last["constructor_name"],
                         "grid": np.arange(1, len(last) + 1), "grid_source": f"ASSUMED: finishing order of {last_id}"})


def dnf_probabilities(cat: DataCatalog, race_id: str, drivers: list[str]) -> tuple[dict[str, float], str]:
    try:
        from apex.models.race_prediction.predict import race_predictions

        pred = race_predictions(cat, race_id, "post")
        t = pred.get("table")
        if t is not None and not t.empty and "p_dnf" in t:
            m = dict(zip(t["driver_id"], t["p_dnf"], strict=False))
            if all(d in m for d in drivers):
                return {d: float(m[d]) for d in drivers}, f"race-prediction DNF model ({pred['source']})"
    except Exception:
        pass
    res = cat.results()
    races = cat.races()
    date = races.loc[races["race_id"] == race_id, "date"]
    hist = res[res["date"] < date.iloc[0]] if not date.empty else res
    team_of = hist.sort_values("date").groupby("driver_id")["constructor_id"].last()
    rate = hist.sort_values("date").groupby("constructor_id").tail(40).groupby("constructor_id")["is_dnf"].mean()
    glob = float(hist["is_dnf"].mean()) if not hist.empty else 0.1
    return {d: float(rate.get(team_of.get(d), glob)) for d in drivers}, "constructor DNF rate (last 40 car-races)"


def clean_position_change_rate(laps: pd.DataFrame) -> float:
    """Mean |position change| per car per green lap, excluding pit in/out laps and the lap after a stop."""
    L = laps.sort_values(["driver_code", "lap_number"]).copy()
    pit_in = L["is_pit_in_lap"].astype("boolean").fillna(False).astype(bool)
    L["prev_pos"] = L.groupby("driver_code")["position"].shift(1)
    L["prev_pit"] = pit_in.groupby(L["driver_code"]).shift(1).astype("boolean").fillna(False).astype(bool)
    m = ((L["track_status"].astype(str) == "1") & ~pit_in & ~L["is_pit_out_lap"].astype("boolean").fillna(False).astype(bool)
         & ~L["prev_pit"] & (L["lap_number"] > 2))
    return float((L.loc[m, "position"] - L.loc[m, "prev_pos"]).abs().mean())


def overtake_ease(cat: DataCatalog, circuit_id: str) -> tuple[float, str]:
    """Heuristic overtaking ease in [0.1, 1]: clean green-flag position-change rate scaled between the empirical
    extremes observed in 2023-2026 OpenF1 data (~0.04 Monaco-like -> 0.1, ~0.30 Bahrain-like -> 1)."""
    races = cat.races()
    ids = races.loc[(races["circuit_id"] == circuit_id) & races["race_id"].isin(cat.lap_race_ids()), "race_id"]
    rates = [r for r in (clean_position_change_rate(cat.laps(rid)) for rid in ids) if not np.isnan(r)]
    if not rates:
        return 0.5, "ASSUMPTION (no lap data at this circuit)"
    return float(np.clip((np.mean(rates) - 0.04) / 0.26, 0.1, 1.0)), f"estimated from {len(rates)} race(s)"


def build_simulation(cat: DataCatalog, race_id: str, pace_source: str = "recent_form", n_sims: int = 2000,
                     seed: int = 42, **scenario_kw: Any) -> dict[str, Any]:
    params: StrategyParams
    if race_id in cat.lap_race_ids():
        params = get_params(cat, race_id)
    else:
        races = cat.races()
        cid = races.loc[races["race_id"] == race_id, "circuit_id"]
        prev = races[(races["circuit_id"] == (cid.iloc[0] if not cid.empty else None)) & races["race_id"].isin(cat.lap_race_ids())]
        params = get_params(cat, prev.sort_values("date")["race_id"].iloc[-1]) if not prev.empty else default_params(race_id)
        params.race_id = race_id
    entries = entry_list(cat, race_id)
    offsets = pace_offsets(cat, race_id, pace_source, params.base_lap_s)
    fallback_note = []
    if offsets.empty:
        offsets = pd.Series(dtype=float)
        fallback_note.append("No lap data for pace: offsets derived from grid order (0.08 s per grid slot).")
    p_dnf, dnf_src = dnf_probabilities(cat, race_id, entries["driver_id"].tolist())
    ease, ease_src = overtake_ease(cat, params.circuit_id)
    sol = solve(params)
    plan = sol.nominal_plan()
    med_grid = entries["grid"].median()
    ents = []
    for r in entries.itertuples():
        off = offsets.get(r.code, np.nan)
        if np.isnan(off):
            off = 0.08 * (r.grid - med_grid)
        ents.append(Entrant(r.driver_id, str(r.code), str(r.team), int(r.grid), float(off), p_dnf.get(r.driver_id, 0.1)))
    scenario = Scenario(n_sims=n_sims, seed=seed, default_plan=plan, overtake_ease=ease, **scenario_kw)
    res = simulate_race(params, ents, scenario)
    res.update({"params": params, "entrants": ents, "scenario": scenario, "default_plan": plan,
                "sources": {"pace": PACE_SOURCES.get(pace_source, pace_source), "dnf": dnf_src,
                            "overtake_ease": f"{ease:.2f} ({ease_src})", "grid": entries["grid_source"].iloc[0],
                            "strategy": "DP nominal plan with +-3 lap jitter per car",
                            "notes": fallback_note + params.notes}})
    return res
