"""Synthetic demo dataset generator.

Produces every table of the unified data model for FICTIONAL drivers, constructors and circuits in seasons
2091-2094, plus telemetry for two sessions. The generating process (team/driver pace, tyre degradation, fuel
effect, Safety Cars, retirements, pit strategy, radio chatter) is a deliberately simple simulation so that
every module of the platform can be demonstrated and tested offline. Its outputs are NOT real statistics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from apex.data.storage import MetadataStore, Warehouse
from apex.data.synthetic.track import Track, detect_corners, lap_channels, make_track
from apex.utils.logging import get_logger
from apex.utils.paths import get_paths

log = get_logger(__name__)

SEASONS = [2091, 2092, 2093, 2094]
ROUNDS_PER_SEASON = 14
POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]

TEAMS = [
    ("vector", "Team Vector"), ("halcyon", "Halcyon Racing"), ("meridian", "Meridian GP"),
    ("corvid", "Corvid Motorsport"), ("solstice", "Solstice F1"), ("tidewater", "Tidewater Racing"),
    ("aurelia", "Aurelia Works"), ("nimbus", "Nimbus Engineering"), ("kestrel", "Kestrel Autosport"),
    ("obsidian", "Obsidian Racing"),
]
DRIVER_NAMES = [
    ("Arlo", "Venn", "ARV"), ("Bea", "Calloway", "CAL"), ("Cyrus", "Ondine", "OND"), ("Dara", "Whitlock", "WHI"),
    ("Elio", "Marchetti", "MAR"), ("Freya", "Lindqvist", "LIN"), ("Gideon", "Asante", "ASA"),
    ("Hana", "Kurosawa", "KUR"), ("Ivo", "Petrakis", "PET"), ("Juno", "Delacroix", "DEL"),
    ("Kai", "Oyelaran", "OYE"), ("Lena", "Brandt", "BRA"), ("Milo", "Santoro", "SAN"), ("Nadia", "Farouk", "FAR"),
    ("Oscar", "Thorne", "THO"), ("Priya", "Raman", "RAM"), ("Quentin", "Hale", "HAL"), ("Rosa", "Ibarra", "IBA"),
    ("Soren", "Eklund", "EKL"), ("Tess", "Moreau", "MOR"), ("Uri", "Zalewski", "ZAL"), ("Vera", "Novak", "NOV"),
]
CIRCUITS = [
    ("aurora_park", "Aurora Park Circuit", "Aurora", "Fictionland North"),
    ("kestrel_ring", "Kestrel Ring", "Kestrel Bay", "Fictionland West"),
    ("marisol", "Autodromo Marisol", "Marisol", "Costa Imaginaria"),
    ("highmoor", "Highmoor Raceway", "Highmoor", "Fictionland North"),
    ("sable_street", "Sable Street Circuit", "Sable City", "Republic of Sable"),
    ("tamberlane", "Tamberlane International", "Tamberlane", "Tamberlane"),
    ("vantor", "Vantor Motor Speedway", "Vantor", "Vantor Federation"),
    ("isola_verde", "Circuito Isola Verde", "Isola Verde", "Costa Imaginaria"),
    ("north_cape", "North Cape Circuit", "North Cape", "Fictionland North"),
    ("dunmore", "Dunmore Park", "Dunmore", "Fictionland West"),
    ("zephyr", "Zephyr Bay Street Circuit", "Zephyr Bay", "Republic of Sable"),
    ("caldera", "Caldera Raceway", "Caldera", "Vantor Federation"),
    ("lumen", "Lumen Desert Circuit", "Lumen", "Tamberlane"),
    ("westgate", "Westgate Grand Prix Circuit", "Westgate", "Fictionland West"),
]
COMPOUND = {  # offset (s, vs MEDIUM), linear deg (s/lap), cliff age (laps)
    "SOFT": (-0.65, 0.085, 18), "MEDIUM": (0.0, 0.052, 30), "HARD": (0.45, 0.032, 44),
    "INTERMEDIATE": (0.0, 0.07, 30),
}
FUEL_EFFECT = 0.055  # s per lap of fuel remaining (generator parameter)

RADIO_TEMPLATES = {
    "tyre_degradation": ["My rear tyres are gone", "The fronts are graining badly", "Tyres are dropping off a cliff",
                         "I have no grip on the rears", "These tyres are finished mate"],
    "pit_instruction": ["Box box, box box", "Box this lap, box this lap", "Stay out, stay out",
                        "Box for hards, confirm", "Pit confirm, box now"],
    "strategy": ["We are switching to plan B", "Plan A, we stay on plan A", "Target lap {lap} for the stop",
                 "We are looking at a one stop", "Undercut is live, push now"],
    "mechanical": ["I'm losing power", "Something is wrong with the gearbox", "Brakes feel strange, the pedal is long",
                   "Engine is cutting out", "I have a vibration from the rear"],
    "traffic": ["Blue flags please, he's holding me up", "Traffic ahead in sector two", "I'm stuck behind him",
                "Can't get close in the dirty air"],
    "performance": ["Good job, purple sector", "Pace is good, keep pushing", "Gap to car ahead is one point two",
                    "Great lap, that's the fastest lap"],
    "safety": ["There's debris at turn {turn}", "Car stopped on track, careful", "Yellow flag, yellow flag",
               "Safety car, safety car, stay above the delta"],
    "driver_concern": ["I can't see anything in the spray", "My drink is not working", "My seat belt feels loose"],
    "other": ["Copy", "Understood", "Radio check", "Okay thanks"],
}


@dataclass
class World:
    rng: np.random.Generator
    tracks: dict[str, Track] = field(default_factory=dict)
    circuit_params: dict[str, dict[str, float]] = field(default_factory=dict)
    team_pace: dict[tuple[int, str], float] = field(default_factory=dict)
    team_reliability: dict[tuple[int, str], float] = field(default_factory=dict)
    driver_skill: dict[str, float] = field(default_factory=dict)
    lineups: dict[int, list[tuple[str, str]]] = field(default_factory=dict)  # season -> [(driver_id, team_id)]


def _driver_id(given: str, family: str) -> str:
    return f"{given}_{family}".lower()


def _build_world(seed: int) -> World:
    rng = np.random.default_rng(seed)
    w = World(rng)
    for cid, *_ in CIRCUITS:
        w.tracks[cid] = make_track(rng, length_m=float(rng.uniform(4300, 5900)))
        w.circuit_params[cid] = {
            "deg_mult": float(rng.uniform(0.7, 1.45)),
            "sc_rate": float(rng.uniform(0.25, 0.95)),  # expected SC deployments per race (generator)
            "overtake": float(rng.uniform(0.25, 0.9)),  # 1 = easy
            "pit_lane_s": float(rng.uniform(18.5, 25.0)),
            "rain_prob": float(rng.uniform(0.0, 0.18)),
            "base_air": float(rng.uniform(16, 32)),
        }
    for d in DRIVER_NAMES:
        w.driver_skill[_driver_id(d[0], d[1])] = float(rng.normal(0, 0.18))
    ids = [_driver_id(d[0], d[1]) for d in DRIVER_NAMES]
    pace = {t[0]: float(rng.normal(0, 0.55)) for t in TEAMS}
    rel = {t[0]: float(rng.uniform(0.01, 0.05)) for t in TEAMS}
    active = ids[:20]
    for si, season in enumerate(SEASONS):
        for t in TEAMS:
            pace[t[0]] = 0.6 * pace[t[0]] + float(rng.normal(0, 0.35))  # regression to the mean + development
            rel[t[0]] = float(np.clip(rel[t[0]] + rng.normal(0, 0.008), 0.005, 0.07))
            w.team_pace[(season, t[0])] = pace[t[0]]
            w.team_reliability[(season, t[0])] = rel[t[0]]
        if si > 0:  # one rookie swap per season
            out_idx = int(rng.integers(0, 20))
            bench = [d for d in ids if d not in active]
            active[out_idx] = bench[si % len(bench)]
            perm = rng.permutation(20)[:4]  # a couple of team moves
            for a, b in zip(perm[::2], perm[1::2], strict=False):
                active[a], active[b] = active[b], active[a]
        w.lineups[season] = [(active[i], TEAMS[i // 2][0]) for i in range(20)]
    return w


def _pace(w: World, season: int, driver: str, team: str) -> float:
    return w.team_pace[(season, team)] + w.driver_skill[driver]


def _choose_strategy(rng: np.random.Generator, n_laps: int, deg_mult: float) -> list[tuple[str, int]]:
    """Return list of (compound, stint_length)."""
    if deg_mult < 1.05 and rng.random() < 0.75:
        first = "MEDIUM" if rng.random() < 0.7 else "SOFT"
        split = int(np.clip(rng.normal(0.42 if first == "SOFT" else 0.5, 0.06) * n_laps, 10, n_laps - 10))
        return [(first, split), ("HARD", n_laps - split)]
    first = "SOFT" if rng.random() < 0.5 else "MEDIUM"
    a = int(np.clip(rng.normal(0.3, 0.05) * n_laps, 8, n_laps - 20))
    b = int(np.clip(rng.normal(0.36, 0.05) * n_laps, 8, n_laps - a - 8))
    return [(first, a), ("HARD", b), ("MEDIUM", n_laps - a - b)]


def _tyre_time(compound: str, age: int, deg_mult: float) -> float:
    off, deg, cliff = COMPOUND[compound]
    t = off + deg * deg_mult * age
    cliff_age = cliff / deg_mult
    if age > cliff_age:
        t += 0.12 * (age - cliff_age) ** 1.35
    return t


def _simulate_race(w: World, season: int, rnd: int, cid: str, race_start: pd.Timestamp,
                   grid: list[str], team_of: dict[str, str]) -> dict[str, Any]:
    rng, track, cp = w.rng, w.tracks[cid], w.circuit_params[cid]
    rid = f"{season}_{rnd:02d}"
    n_laps = int(round(305_000 / track.length))
    base = track.lap_time + 4.0  # race-trim lap time
    sector_frac = track.sector_fractions()
    n = len(grid)
    pace = np.array([_pace(w, season, d, team_of[d]) + rng.normal(0, 0.12) for d in grid])
    strategies = {d: _choose_strategy(rng, n_laps, cp["deg_mult"]) for d in grid}

    # neutralisation events
    events: list[dict[str, Any]] = []
    n_sc = rng.poisson(cp["sc_rate"])
    for _ in range(n_sc):
        start = int(rng.integers(1, n_laps - 4))
        kind = "SC" if rng.random() < 0.7 else "VSC"
        dur = int(rng.integers(3, 6)) if kind == "SC" else int(rng.integers(1, 3))
        if all(abs(start - e["start_lap"]) > 6 for e in events):
            events.append({"race_id": rid, "event_type": kind, "start_lap": start,
                           "end_lap": min(n_laps, start + dur - 1)})
    neutral = np.array([""] * (n_laps + 2), dtype=object)
    for e in events:
        neutral[e["start_lap"]:e["end_lap"] + 1] = e["event_type"]

    # retirements: mechanical hazard by team; incidents more likely on lap 1 / near SC starts
    retire_lap = np.full(n, n_laps + 1)
    retire_cause = [""] * n
    for i, d in enumerate(grid):
        p_mech = w.team_reliability[(season, team_of[d])]
        if rng.random() < p_mech * 2.2:
            retire_lap[i] = int(rng.integers(3, n_laps))
            retire_cause[i] = str(rng.choice(["Engine", "Gearbox", "Hydraulics", "Power Unit", "Brakes"]))
        elif rng.random() < 0.035 + (0.02 if i > 10 else 0):
            sc_starts = [e["start_lap"] for e in events if e["event_type"] == "SC"]
            lap = int(rng.choice(sc_starts)) if sc_starts and rng.random() < 0.6 else int(rng.integers(1, n_laps))
            retire_lap[i] = lap
            retire_cause[i] = str(rng.choice(["Accident", "Collision", "Collision damage"]))

    rain = rng.random() < cp["rain_prob"]
    rain_from, rain_to = (int(rng.integers(10, n_laps - 15)), 0) if rain else (0, 0)
    if rain:
        rain_to = min(n_laps, rain_from + int(rng.integers(6, 15)))

    cum = np.array([i * 0.22 for i in range(n)])  # standing start offsets
    alive = np.ones(n, dtype=bool)
    stint_idx = np.zeros(n, dtype=int)
    stint_age = np.zeros(n, dtype=int)
    stint_lap_in = np.zeros(n, dtype=int)
    compound = np.array([strategies[d][0][0] for d in grid], dtype=object)
    on_inters = np.zeros(n, dtype=bool)
    lap_rows, pit_rows, rc_rows, radio_rows, ts_rows = [], [], [], [], []
    order = list(range(n))
    total_pit_stops = np.zeros(n, dtype=int)
    t_lap_start = np.zeros(n)

    for lap in range(1, n_laps + 1):
        state = neutral[lap]
        wet = rain and rain_from <= lap <= rain_to
        lap_times = np.zeros(n)
        pit_in = np.zeros(n, dtype=bool)
        for i, d in enumerate(grid):
            if not alive[i]:
                continue
            fuel = FUEL_EFFECT * (n_laps - lap)
            if on_inters[i]:
                ty = _tyre_time("INTERMEDIATE", stint_age[i], 1.0) + (4.5 if not wet else 0)
            else:
                ty = _tyre_time(str(compound[i]), stint_age[i], cp["deg_mult"]) + (11.0 if wet else 0)
            lt = base + pace[i] + fuel + ty + rng.normal(0, 0.33) + (3.5 if wet else 0)
            if lap == 1:
                lt += 5.0 + 0.15 * i
            if state == "SC":
                lt = base * 1.38 + rng.normal(0, 0.5)
            elif state == "VSC":
                lt = base * 1.30 + rng.normal(0, 0.3)
            # pit decision
            plan = strategies[d]
            planned_end = sum(s[1] for s in plan[: stint_idx[i] + 1])
            want_pit = stint_idx[i] < len(plan) - 1 and lap >= planned_end
            if state in ("SC", "VSC") and stint_idx[i] < len(plan) - 1 and planned_end - lap <= 8:
                want_pit = True  # opportunistic stop under neutralisation
            if rain and lap in (rain_from + 1, rain_from + 2) and not on_inters[i] and rng.random() < 0.7:
                want_pit = True
            if rain and on_inters[i] and lap >= rain_to + 1:
                want_pit = True
            if want_pit and lap < n_laps and lap > 1:
                pit_in[i] = True
                factor = 0.55 if state in ("SC", "VSC") else 1.0
                lane = cp["pit_lane_s"] + rng.normal(2.4, 0.4)
                lt += lane * factor
                pit_rows.append({"race_id": rid, "driver_id": d, "stop": int(total_pit_stops[i] + 1), "lap": lap,
                                 "duration_s": round(float(lane), 3)})
                total_pit_stops[i] += 1
            lap_times[i] = lt

        # positions with hold-ups (sequential in running order)
        prev_order = [i for i in order if alive[i]]
        proposed = cum + lap_times
        for k in range(1, len(prev_order)):
            ahead, me = prev_order[k - 1], prev_order[k]
            if proposed[me] < proposed[ahead] + 0.3 and state == "":
                delta = (proposed[ahead] - proposed[me])
                p_pass = cp["overtake"] * (1 / (1 + math.exp(-(delta - 0.3) * 3)))
                if rng.random() > p_pass:
                    proposed[me] = proposed[ahead] + 0.3 + abs(rng.normal(0, 0.1))
            if state == "" and 0 < proposed[me] - proposed[ahead] < 1.0:
                proposed[me] += 0.2 * (1 - cp["overtake"])
        if state == "SC":  # bunch the field behind the safety car
            alive_sorted = sorted(prev_order, key=lambda j: proposed[j])
            leader_t = proposed[alive_sorted[0]]
            for k, j in enumerate(alive_sorted):
                proposed[j] = max(cum[j] + base * 1.02, min(proposed[j], leader_t + 0.8 * k + 0.1))
        lap_times = np.where(alive, proposed - cum, 0)
        cum = proposed
        order = sorted(range(n), key=lambda j: (not alive[j], cum[j]))
        positions = {j: p + 1 for p, j in enumerate([j for j in order if alive[j]])}

        for i, d in enumerate(grid):
            if not alive[i]:
                continue
            lt = float(lap_times[i])
            cpd = "INTERMEDIATE" if on_inters[i] else str(compound[i])
            s = lt * sector_frac * (1 + rng.normal(0, 0.004, 3))
            s = s / s.sum() * lt
            ts = "1"
            if state == "SC":
                ts = "4"
            elif state == "VSC":
                ts = "6"
            lap_rows.append({
                "race_id": rid, "session_type": "R", "driver_code": d.split("_")[1][:3].upper(),
                "driver_id": d, "driver_number": "", "team": team_of[d], "lap_number": lap, "lap_time_s": lt,
                "sector1_s": s[0], "sector2_s": s[1], "sector3_s": s[2], "compound": cpd,
                "tyre_life": float(stint_age[i] + 1 + (0 if stint_idx[i] or on_inters[i] else 2)),
                "fresh_tyre": stint_idx[i] > 0, "stint": float(stint_idx[i] + 1), "is_pit_in_lap": bool(pit_in[i]),
                "is_pit_out_lap": bool(stint_lap_in[i] == lap - 1 and lap > 1 and stint_age[i] == 0),
                "track_status": ts, "is_accurate": bool(lap > 1 and not pit_in[i] and state == ""),
                "position": float(positions[i]), "lap_end_time_s": 3600 + float(cum[i]),
                "lap_start_time_s": 3600 + float(t_lap_start[i]),
                "lap_start_utc": race_start + pd.Timedelta(seconds=float(t_lap_start[i])),
                "speed_trap": float(318 + rng.normal(0, 4) - pace[i] * 3), "deleted": False,
                "is_personal_best": False,
            })
            t_lap_start[i] = cum[i]
            # radio chatter tied to the generating process (labels are ground truth by construction)
            msg_cat = None
            age = stint_age[i]
            if pit_in[i] and rng.random() < 0.55:
                msg_cat = "pit_instruction"
            elif age > COMPOUND[cpd][2] / cp["deg_mult"] * 0.8 and rng.random() < 0.08:
                msg_cat = "tyre_degradation"
            elif state == "SC" and rng.random() < 0.06:
                msg_cat = "safety"
            elif retire_cause[i] in ("Engine", "Gearbox", "Hydraulics", "Power Unit", "Brakes") and \
                    retire_lap[i] - 3 <= lap < retire_lap[i] and rng.random() < 0.5:
                msg_cat = "mechanical"
            elif rng.random() < 0.012:
                msg_cat = str(rng.choice(["strategy", "traffic", "performance", "driver_concern", "other"]))
            if msg_cat:
                text = str(rng.choice(RADIO_TEMPLATES[msg_cat])).format(lap=lap + 5, turn=int(rng.integers(1, 15)))
                if rng.random() < 0.15:
                    text += "!"
                radio_rows.append({"race_id": rid, "session_type": "R", "driver_number": str(i + 1),
                                   "driver_code": d.split("_")[1][:3].upper(),
                                   "date_utc": race_start + pd.Timedelta(seconds=float(cum[i]) - rng.uniform(5, 60)),
                                   "recording_url": None, "transcript": text, "asr_avg_logprob": np.nan,
                                   "asr_no_speech_prob": np.nan, "lap_number": float(lap), "source": "synthetic",
                                   "synthetic_label": msg_cat})
            # tyre / stint bookkeeping
            if pit_in[i]:
                if rain and rain_from < lap <= rain_to and not on_inters[i]:
                    on_inters[i] = True
                elif on_inters[i]:
                    on_inters[i] = False
                    stint_idx[i] = min(stint_idx[i] + 1, len(strategies[d]) - 1)
                    compound[i] = strategies[d][stint_idx[i]][0]
                else:
                    stint_idx[i] += 1
                    compound[i] = strategies[d][stint_idx[i]][0]
                stint_age[i] = 0
                stint_lap_in[i] = lap
            else:
                stint_age[i] += 1
            if lap >= retire_lap[i]:
                alive[i] = False
                if retire_cause[i] in ("Accident", "Collision", "Collision damage"):
                    sector = int(rng.integers(1, 17))
                    rc_rows.append({"race_id": rid, "session_type": "R",
                                    "time_utc": race_start + pd.Timedelta(seconds=float(cum[i])), "lap": float(lap),
                                    "category": "Flag", "message": f"YELLOW IN TRACK SECTOR {sector}",
                                    "flag": "YELLOW", "scope": "Sector", "sector": float(sector),
                                    "racing_number": str(i + 1)})
                    rc_rows.append({"race_id": rid, "session_type": "R",
                                    "time_utc": race_start + pd.Timedelta(seconds=float(cum[i]) + 30),
                                    "lap": float(lap), "category": "Other",
                                    "message": f"CAR {i + 1} ({d.split('_')[1][:3].upper()}) STOPPED ON TRACK",
                                    "flag": "None", "scope": "None", "sector": np.nan, "racing_number": str(i + 1)})

    for e in events:
        leader_t = min(r["lap_start_time_s"] for r in lap_rows if r["lap_number"] == e["start_lap"])
        end_t = max(r["lap_end_time_s"] for r in lap_rows if r["lap_number"] == e["end_lap"])
        msg = "SAFETY CAR DEPLOYED" if e["event_type"] == "SC" else "VIRTUAL SAFETY CAR DEPLOYED"
        rc_rows.append({"race_id": rid, "session_type": "R", "time_utc": race_start + pd.Timedelta(seconds=leader_t - 3600),
                        "lap": float(e["start_lap"]), "category": "SafetyCar", "message": msg, "flag": "None",
                        "scope": "Track", "sector": np.nan, "racing_number": "None"})
        ts_rows.append({"race_id": rid, "session_type": "R", "time_s": leader_t,
                        "status": "4" if e["event_type"] == "SC" else "6", "message": e["event_type"]})
        ts_rows.append({"race_id": rid, "session_type": "R", "time_s": end_t, "status": "1", "message": "AllClear"})
        e["duration_laps"] = float(e["end_lap"] - e["start_lap"] + 1)

    # classification
    laps_done = {i: sum(1 for r in lap_rows if r["driver_id"] == grid[i]) for i in range(n)}
    finishers = [i for i in range(n) if alive[i]]
    finishers.sort(key=lambda i: cum[i])
    leader_time = cum[finishers[0]] if finishers else 0
    retired = [i for i in range(n) if not alive[i]]
    retired.sort(key=lambda i: (-laps_done[i], cum[i]))
    classified = finishers + retired
    fl_times = {i: min((r["lap_time_s"] for r in lap_rows if r["driver_id"] == grid[i] and r["is_accurate"]),
                       default=np.nan) for i in range(n)}
    valid_fl = {i: t for i, t in fl_times.items() if not np.isnan(t)}
    fl_rank = {i: r + 1 for r, (i, _) in enumerate(sorted(valid_fl.items(), key=lambda kv: kv[1]))}
    results = []
    for pos, i in enumerate(classified, start=1):
        d = grid[i]
        if alive[i]:
            gap = cum[i] - leader_time
            lapped = int(gap // (base * 1.0)) if gap > base else 0
            status = "Finished" if lapped == 0 else f"+{lapped} Lap" + ("s" if lapped > 1 else "")
            cat = "finished" if lapped == 0 else "lapped"
            ptext = str(pos)
            laps_c = n_laps - lapped
        else:
            status = retire_cause[i]
            cat = "mechanical" if status in ("Engine", "Gearbox", "Hydraulics", "Power Unit", "Brakes") else (
                "accident" if status == "Accident" else "collision")
            ptext = "R"
            laps_c = laps_done[i]
        results.append({
            "race_id": rid, "season": season, "round": rnd, "driver_id": d,
            "driver_code": d.split("_")[1][:3].upper(), "constructor_id": team_of[d], "number": float(i + 1),
            "grid": grid.index(d) + 1, "position": float(pos) if alive[i] else np.nan, "position_text": ptext,
            "position_order": pos, "points": float(POINTS[pos - 1]) if pos <= 10 and alive[i] else 0.0,
            "laps": laps_c, "status": status, "status_category": cat, "is_dnf": not alive[i],
            "race_time_s": float(cum[i]) if alive[i] and cat == "finished" else np.nan,
            "fastest_lap_rank": float(fl_rank.get(i, np.nan)),
            "fastest_lap_number": float(min((r["lap_number"] for r in lap_rows if r["driver_id"] == d and
                                            r["lap_time_s"] == fl_times[i]), default=np.nan)),
            "fastest_lap_time_s": float(fl_times[i]),
        })
    weather_rows = []
    race_minutes = int(leader_time / 60) + 5
    air0 = cp["base_air"] + rng.normal(0, 2)
    for m in range(race_minutes):
        lap_est = int(m * 60 / base) + 1
        is_wet = rain and rain_from <= lap_est <= rain_to
        air = air0 + 0.02 * m + rng.normal(0, 0.2)
        weather_rows.append({"race_id": rid, "session_type": "R", "time_s": 3600 + m * 60.0, "air_temp": air,
                             "track_temp": air + 12 - (8 if is_wet else 0) + rng.normal(0, 0.5),
                             "humidity": 45 + (40 if is_wet else 0) + rng.normal(0, 3), "pressure": 1012.0,
                             "rainfall": bool(is_wet), "wind_speed": abs(rng.normal(2, 1)),
                             "wind_direction": float(rng.uniform(0, 360))})
    return {"laps": lap_rows, "pit_stops": pit_rows, "race_control": rc_rows, "radio": radio_rows,
            "track_status": ts_rows, "race_events": events, "results": results, "weather": weather_rows,
            "n_laps": n_laps}


def _qualifying(w: World, season: int, rnd: int, cid: str, lineup: list[tuple[str, str]]) -> list[dict[str, Any]]:
    rng, track = w.rng, w.tracks[cid]
    rid = f"{season}_{rnd:02d}"
    base = track.lap_time
    times = {d: base + _pace(w, season, d, t) * 0.9 + rng.normal(0, 0.14) for d, t in lineup}
    team_of = dict(lineup)
    q1 = {d: t + rng.normal(0.35, 0.1) for d, t in times.items()}
    order1 = sorted(q1, key=q1.get)  # type: ignore[arg-type]
    q2 = {d: times[d] + rng.normal(0.15, 0.08) for d in order1[:15]}
    order2 = sorted(q2, key=q2.get)  # type: ignore[arg-type]
    q3 = {d: times[d] + rng.normal(0.0, 0.06) for d in order2[:10]}
    order3 = sorted(q3, key=q3.get)  # type: ignore[arg-type]
    final = order3 + order2[10:] + order1[15:]
    rows = []
    for pos, d in enumerate(final, start=1):
        vals = [q1.get(d, np.nan), q2.get(d, np.nan), q3.get(d, np.nan)]
        rows.append({"race_id": rid, "season": season, "round": rnd, "driver_id": d, "constructor_id": team_of[d],
                     "position": pos, "q1_s": vals[0], "q2_s": vals[1], "q3_s": vals[2],
                     "best_s": float(np.nanmin(vals))})
    return rows


def _telemetry_session(track: Track, drivers: dict[str, list[tuple[int, float]]], samples: int,
                       rng: np.random.Generator, race: bool) -> pd.DataFrame:
    """``drivers`` maps driver code -> [(lap_number, lap_time_s), ...]."""
    frames = []
    for code, laps in drivers.items():
        skill = rng.normal(0, 0.006)
        brake_off = rng.normal(0, 4)
        for lap, lt in laps:
            ch = lap_channels(track, lt, rng, corner_skill=skill, brake_offset_m=brake_off, samples=samples,
                              drs_allowed=not race or rng.random() < 0.3)
            df = pd.DataFrame(ch)
            df.insert(0, "lap_number", lap)
            df.insert(0, "driver_code", code)
            frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    for c in ("time_s", "distance", "speed", "throttle", "rpm", "x", "y"):
        out[c] = out[c].astype("float32")
    out["gear"] = out["gear"].astype("int8")
    out["drs"] = out["drs"].astype("int16")
    return out


def generate_synthetic_dataset(seed: int = 7, n_seasons: int | None = None, rounds: int | None = None) -> dict[str, Any]:
    """Generate and store the synthetic dataset. Returns a summary of row counts.

    ``n_seasons`` / ``rounds`` shrink the dataset (used by the test-suite for speed)."""
    global SEASONS, ROUNDS_PER_SEASON
    saved = (SEASONS, ROUNDS_PER_SEASON)
    if n_seasons:
        SEASONS = saved[0][:n_seasons]
    if rounds:
        ROUNDS_PER_SEASON = rounds
    try:
        return _generate(seed)
    finally:
        SEASONS, ROUNDS_PER_SEASON = saved


def _generate(seed: int) -> dict[str, Any]:
    paths = get_paths()
    wh = Warehouse(paths.dataset_dir("synthetic"), "synthetic")
    for old in list(wh.dir.glob("*.parquet")) + list(wh.telemetry_dir.glob("*.parquet")):
        old.unlink()  # regenerate from scratch (synthetic data only)
    w = _build_world(seed)
    rng = w.rng
    tables: dict[str, list[dict[str, Any]]] = {k: [] for k in (
        "races", "results", "qualifying", "pit_stops", "laps", "weather", "race_control", "track_status",
        "race_events", "radio", "circuit_corners", "circuit_layouts")}
    for cid, _name, _loc, _country in CIRCUITS:
        track = w.tracks[cid]
        step = max(1, len(track.x) // 400)  # outline polyline of the fictional track (no RNG use)
        for i, k in enumerate(range(0, len(track.x), step)):
            tables["circuit_layouts"].append({"circuit_key": cid, "idx": i, "x": float(track.x[k]), "y": float(track.y[k]),
                                              "rotation": 0.0})
        for c in detect_corners(track):
            tables["circuit_corners"].append({"circuit_key": cid, "kind": "corner", "number": c["number"],
                                              "letter": "", "x": c["x"], "y": c["y"], "distance": c["distance"],
                                              "angle": c["angle"], "rotation": 0.0})
        for k in range(16):
            idx = int(k * len(track.x) / 16)
            tables["circuit_corners"].append({"circuit_key": cid, "kind": "marshal_sector", "number": k + 1,
                                              "letter": "", "x": float(track.x[idx]), "y": float(track.y[idx]),
                                              "distance": float(track.distance[idx]), "angle": 0.0, "rotation": 0.0})
    for season in SEASONS:
        order = rng.permutation(len(CIRCUITS))[:ROUNDS_PER_SEASON]
        lineup = w.lineups[season]
        team_of = dict(lineup)
        for rnd, ci in enumerate(order, start=1):
            cid = CIRCUITS[ci][0]
            date = pd.Timestamp(f"{season}-03-01", tz="UTC") + pd.Timedelta(days=14 * (rnd - 1)) + pd.Timedelta(hours=14)
            pending = season == SEASONS[-1] and rnd == ROUNDS_PER_SEASON
            tables["races"].append({"race_id": f"{season}_{rnd:02d}", "season": season, "round": rnd,
                                    "race_name": CIRCUITS[ci][1].replace("Circuit", "").strip() + " Grand Prix",
                                    "circuit_id": cid, "date": date, "has_results": not pending,
                                    "has_sprint": False, "qualifying_date": date - pd.Timedelta(days=1)})
            if pending:
                continue
            q = _qualifying(w, season, rnd, cid, lineup)
            tables["qualifying"].extend(q)
            grid = [r["driver_id"] for r in sorted(q, key=lambda r: r["position"])]
            sim = _simulate_race(w, season, rnd, cid, date, grid, team_of)
            for k in ("laps", "pit_stops", "race_control", "radio", "track_status", "race_events", "results", "weather"):
                tables[k].extend(sim[k])
    drivers = pd.DataFrame([{
        "driver_id": _driver_id(g, f), "code": c, "permanent_number": float(i + 1), "given_name": g,
        "family_name": f, "full_name": f"{g} {f}", "nationality": "Fictional", "dob": pd.Timestamp("2068-01-01", tz="UTC"),
    } for i, (g, f, c) in enumerate(DRIVER_NAMES)])
    code_map = dict(zip(drivers["driver_id"], drivers["code"], strict=False))
    constructors = pd.DataFrame([{"constructor_id": t, "name": n, "nationality": "Fictional"} for t, n in TEAMS])
    circuits = pd.DataFrame([{"circuit_id": c, "circuit_name": n, "locality": loc, "country": co,
                              "lat": float(rng.uniform(-50, 60)), "lon": float(rng.uniform(-120, 140)), "url": None}
                             for c, n, loc, co in CIRCUITS])
    frames = {k: pd.DataFrame(v) for k, v in tables.items()}
    frames["laps"]["driver_code"] = frames["laps"]["driver_id"].map(code_map)
    frames["results"]["driver_code"] = frames["results"]["driver_id"].map(code_map)
    if not frames["radio"].empty:  # radio rows carry a surname prefix -> map to the driver code
        surname_code = {f[:3].upper(): c for _, f, c in DRIVER_NAMES}
        frames["radio"]["driver_code"] = frames["radio"]["driver_code"].map(surname_code)
    frames["laps"] = frames["laps"].drop(columns=["driver_id"])
    wh.write("circuits", circuits)
    wh.write("drivers", drivers)
    wh.write("constructors", constructors)
    for k, df in frames.items():
        wh.write(k, df)
    wh.write("sprint_results", pd.DataFrame(columns=["race_id", "season", "round", "driver_id", "constructor_id",
                                                     "grid", "position_order", "points", "status_category"]),
             validate=False)

    # telemetry: qualifying + race of the final completed round
    last = tables["races"][-2]
    cid = last["circuit_id"]
    track = w.tracks[cid]
    q_last = [r for r in tables["qualifying"] if r["race_id"] == last["race_id"]]
    q_drivers = {code_map[r["driver_id"]]: [(1, r["best_s"] + 0.45), (2, r["best_s"]), (3, r["best_s"] + 0.2)]
                 for r in sorted(q_last, key=lambda r: r["position"])}
    tel_q = _telemetry_session(track, q_drivers, samples=650, rng=rng, race=False)
    wh.write_telemetry(last["race_id"], "Q", tel_q)
    q_laps = []
    for code in q_drivers:
        for lap in range(1, 4):
            sub = tel_q[(tel_q["driver_code"] == code) & (tel_q["lap_number"] == lap)]
            lt = float(sub["time_s"].max() + (sub["time_s"].iloc[1] - sub["time_s"].iloc[0]))
            q_laps.append({"race_id": last["race_id"], "session_type": "Q", "driver_code": code, "driver_number": "",
                           "team": "", "lap_number": lap, "lap_time_s": lt, "compound": "SOFT", "tyre_life": float(lap),
                           "is_accurate": True, "track_status": "1", "is_pit_in_lap": False, "is_pit_out_lap": False})
    wh.upsert("laps", pd.DataFrame(q_laps), ["race_id", "session_type"])
    r_laps = frames["laps"][frames["laps"]["race_id"] == last["race_id"]]
    top10 = r_laps.groupby("driver_code")["lap_time_s"].median().sort_values().head(10).index
    race_drivers = {code: [(int(r.lap_number), float(r.lap_time_s)) for r in
                           r_laps[r_laps["driver_code"] == code].sort_values("lap_number").itertuples()]
                    for code in top10}
    tel_r = _telemetry_session(track, race_drivers, samples=320, rng=rng, race=True)
    wh.write_telemetry(last["race_id"], "R", tel_r)

    meta = MetadataStore(paths.metadata_db)
    summary = {k: len(v) for k, v in frames.items()}
    summary["telemetry_rows"] = len(tel_q) + len(tel_r)
    meta.log_ingestion("synthetic", f"seed:{seed}", "synthetic", "ok", rows=summary["results"])
    log.info("synthetic dataset generated: %s", summary)
    return summary
