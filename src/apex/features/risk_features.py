"""Lap-level race-state features for Safety Car / VSC prediction.

Row = end of race lap t (t = 0 is the grid before the start). Target = a NEW deployment (SC, VSC or either)
starting on laps t+1 .. t+H. Rows where lap t itself is neutralised are excluded (the question is whether a
new disruption begins). All features use information available at the end of lap t:

* race progress, laps since the last neutralisation, number of neutralisations so far
* circuit prior: SC / VSC deployments per race at this circuit in EARLIER races (shrunk to the global rate)
* retirements so far / in the last 3 laps (cars that stopped completing laps)
* weather at lap t (rainfall, track temperature, rain onset in the last 3 laps)
* pack density (cars within 1 s of the car ahead) and position changes on lap t
* field slowdown: median lap time on lap t vs the race's median green lap
* (feature set "full" only) race-control yellow flags / incident notes in laps t-2..t
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BASE_FEATURES = ["lap_frac", "laps_remaining", "is_start", "neutral_so_far", "laps_since_neutral",
                 "circuit_sc_prior", "circuit_vsc_prior", "retired_so_far", "retired_last3", "rainfall",
                 "rain_onset_last3", "track_temp", "pack_density", "pos_changes", "field_slowdown"]
RC_FEATURES = ["yellow_last3", "incidents_last3"]


def build_sc_dataset(laps: pd.DataFrame, events: pd.DataFrame, race_control: pd.DataFrame, weather: pd.DataFrame,
                     races: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    laps = laps[laps["session_type"] == "R"]
    rc = race_control[race_control["session_type"] == "R"] if not race_control.empty else race_control
    races = races.sort_values("date")
    lap_races = [r for r in races["race_id"] if r in set(laps["race_id"])]
    circuit_of = races.set_index("race_id")["circuit_id"].to_dict()
    date_of = races.set_index("race_id")["date"].to_dict()
    ev_by_race = {r: g for r, g in events.groupby("race_id")} if not events.empty else {}
    rows = []
    history: list[tuple[pd.Timestamp, str, int, int]] = []  # (date, circuit, n_sc, n_vsc) of processed races
    for rid in lap_races:
        L = laps[laps["race_id"] == rid]
        T = int(L["lap_number"].max())
        if T < 10:
            continue
        ev = ev_by_race.get(rid, pd.DataFrame(columns=["event_type", "start_lap", "end_lap"]))
        neutral_laps: set[int] = set()
        for e in ev.itertuples():
            if e.event_type in ("SC", "VSC"):
                neutral_laps.update(range(int(e.start_lap), int(e.end_lap) + 1))
        sc_starts = sorted(int(e.start_lap) for e in ev.itertuples() if e.event_type == "SC")
        vsc_starts = sorted(int(e.start_lap) for e in ev.itertuples() if e.event_type == "VSC")
        # circuit priors from earlier races only
        cid = circuit_of.get(rid)
        prev = [h for h in history if h[0] < date_of[rid]]
        g_sc = np.mean([h[2] for h in prev]) if prev else 0.6
        g_vsc = np.mean([h[3] for h in prev]) if prev else 0.4
        at = [h for h in prev if h[1] == cid]
        k = 3.0
        prior_sc = (sum(h[2] for h in at) + k * g_sc) / (len(at) + k)
        prior_vsc = (sum(h[3] for h in at) + k * g_vsc) / (len(at) + k)
        history.append((date_of[rid], cid, len(sc_starts), len(vsc_starts)))

        last_lap = L.groupby("driver_code")["lap_number"].max()
        green_med = L.loc[L["track_status"].astype(str) == "1", "lap_time_s"].median()
        lap_med = L.groupby("lap_number")["lap_time_s"].median()
        pos = L.pivot_table(index="lap_number", columns="driver_code", values="position")
        pos_chg = pos.diff().abs().sum(axis=1)
        gaps = L.sort_values(["lap_number", "lap_end_time_s"]).groupby("lap_number")["lap_end_time_s"].diff()
        dens = (gaps < 1.0).groupby(L.loc[gaps.index, "lap_number"]).sum()
        lap_end = L.groupby("lap_number")["lap_end_time_s"].min()
        w = weather[weather["race_id"] == rid].sort_values("time_s") if not weather.empty else weather
        rcr = rc[rc["race_id"] == rid] if not rc.empty else rc
        yellow = rcr[rcr["flag"].astype(str).str.upper().str.contains("YELLOW")].groupby("lap").size() if not rcr.empty else pd.Series(dtype=float)
        incid = rcr[rcr["message"].astype(str).str.upper().str.contains("INCIDENT")].groupby("lap").size() if not rcr.empty else pd.Series(dtype=float)

        def wx(t: int, col: str, w: pd.DataFrame = w, lap_end: pd.Series = lap_end) -> float:
            if w.empty or t not in lap_end.index or pd.isna(lap_end.get(t)):
                return np.nan
            sub = w[w["time_s"] <= lap_end[t]]
            return float(sub[col].iloc[-1]) if not sub.empty else np.nan

        n_neutral, last_neutral_end = 0, None
        for t in range(0, T):
            if t in neutral_laps:
                continue
            n_neutral = sum(1 for s in sc_starts + vsc_starts if s <= t)
            ends = [int(e.end_lap) for e in ev.itertuples() if e.event_type in ("SC", "VSC") and e.end_lap < t]
            last_neutral_end = max(ends) if ends else None
            window = range(t + 1, t + horizon + 1)
            rain_now = wx(t, "rainfall") if t > 0 else np.nan
            rain_3 = [wx(x, "rainfall") for x in range(max(1, t - 3), t)] if t > 1 else []
            rows.append({
                "race_id": rid, "lap": t, "date": date_of[rid], "season": int(str(rid)[:4]),
                "lap_frac": t / T, "laps_remaining": T - t, "is_start": float(t == 0),
                "neutral_so_far": n_neutral,
                "laps_since_neutral": (t - last_neutral_end) if last_neutral_end is not None else t,
                "circuit_sc_prior": prior_sc, "circuit_vsc_prior": prior_vsc,
                "retired_so_far": int((last_lap < t).sum()) if t > 0 else 0,
                "retired_last3": int(((last_lap < t) & (last_lap >= t - 3)).sum()) if t > 0 else 0,
                "rainfall": rain_now,
                "rain_onset_last3": float(bool(rain_now) and any(r == 0 for r in rain_3 if not np.isnan(r))) if t > 1 and not np.isnan(rain_now) else 0.0,
                "track_temp": wx(t, "track_temp") if t > 0 else np.nan,
                "pack_density": float(dens.get(t, np.nan)) if t > 0 else np.nan,
                "pos_changes": float(pos_chg.get(t, np.nan)) if t > 1 else np.nan,
                "field_slowdown": float(lap_med.get(t, np.nan) / green_med - 1) if t > 1 and green_med else np.nan,
                "yellow_last3": float(sum(yellow.get(x, 0) for x in range(max(0, t - 2), t + 1))),
                "incidents_last3": float(sum(incid.get(x, 0) for x in range(max(0, t - 2), t + 1))),
                "y_sc": float(any(s in window for s in sc_starts)),
                "y_vsc": float(any(s in window for s in vsc_starts)),
                "y_any": float(any(s in window for s in sc_starts + vsc_starts)),
            })
    return pd.DataFrame(rows)
