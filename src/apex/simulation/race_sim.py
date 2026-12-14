"""Vectorised Monte Carlo race simulator (all cars, lap by lap).

Uncertainty sources and how double counting is avoided
------------------------------------------------------
* Lap-time noise: Gaussian per car per lap (std from the calibrated race model residuals).
* Driver pace: one offset per driver (s/lap vs field) from the chosen pace source, plus a per-simulation
  race-day form draw (std ``form_std_s``). These are the only pace uncertainties.
* Retirements: ONE per-driver race-level DNF probability (race-prediction model if trained, otherwise the
  constructor's historical rate) converted to a constant per-lap hazard h = 1 - (1-p)^(1/T).
  A share ``incident_share`` of retirements are incidents; each incident triggers a Safety Car with
  probability ``p_sc_given_incident``.
* Safety Cars: total deployment rate is calibrated to the circuit's historical rate. The *independent*
  SC hazard is reduced by the expected incident-triggered rate so the total is not counted twice.
* Strategies: each car runs a plan (default: the DP nominal plan with per-car jitter of pit laps);
  cars pit opportunistically under a Safety Car if their next planned stop is within 8 laps.
* Overtaking: a faster car that catches the car ahead passes with probability depending on the pace
  difference and the circuit's overtaking ease; otherwise it is held ``min_follow_gap_s`` behind and loses
  ``dirty_air_penalty_s``.
All draws come from one seeded generator -> reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from apex.config import get_settings
from apex.strategy.engine import Plan
from apex.strategy.model import StrategyParams, WeatherScenario

COMPOUND_IDX = {"SOFT": 0, "MEDIUM": 1, "HARD": 2, "INTERMEDIATE": 3}
IDX_COMPOUND = {v: k for k, v in COMPOUND_IDX.items()}


@dataclass
class Entrant:
    driver_id: str
    code: str
    team: str
    grid: int
    pace_offset_s: float          # s/lap relative to field reference (negative = faster)
    p_dnf: float                  # race-level retirement probability
    plan: Plan | None = None      # optional fixed plan; default from scenario


@dataclass
class Scenario:
    n_sims: int = 2000
    seed: int = 42
    forced_sc_lap: int | None = None
    forced_sc_duration: int = 4
    weather: WeatherScenario | None = None
    disable_sc: bool = False
    form_std_s: float = 0.15
    incident_share: float = 0.45          # ASSUMPTION when causes are not recorded
    p_sc_given_incident: float = 0.6      # ASSUMPTION
    overtake_ease: float = 0.5            # 0 (impossible) .. 1 (easy)
    plan_jitter_laps: int = 3
    default_plan: Plan | None = None
    focus_driver: str | None = None
    focus_plans: dict[str, Plan] = field(default_factory=dict)


def _plan_arrays(plan: Plan, total: int) -> tuple[list[int], list[int]]:
    laps, comps, acc = [], [], 0
    for k, (c, n) in enumerate(plan):
        if k:
            laps.append(acc)
            comps.append(COMPOUND_IDX[c])
        acc += n
    return laps, comps


def simulate_race(p: StrategyParams, entrants: list[Entrant], sc: Scenario) -> dict[str, Any]:
    old_err = np.seterr(invalid="ignore")  # inf - inf for retired cars is expected and masked
    try:
        return _simulate(p, entrants, sc)
    finally:
        np.seterr(**old_err)


def _simulate(p: StrategyParams, entrants: list[Entrant], sc: Scenario) -> dict[str, Any]:
    cfg = get_settings()
    rng = np.random.default_rng(sc.seed)
    N, D, T = sc.n_sims, len(entrants), p.total_laps
    min_gap = float(cfg.get("simulation.min_follow_gap_s", 0.4))
    dirty = float(cfg.get("simulation.dirty_air_penalty_s", 0.25))
    pace = np.array([e.pace_offset_s for e in entrants])[None, :] + rng.normal(0, sc.form_std_s, (N, D))
    p_dnf = np.clip(np.array([e.p_dnf for e in entrants]), 0, 0.95)
    h_dnf = 1 - (1 - p_dnf) ** (1 / T)
    # Coherent SC model: total hazard = calibrated circuit hazard. At most 60 % (ASSUMPTION) of it is explained
    # by incident retirements; P(SC | incident) is scaled down if needed so the total is not exceeded.
    target = 0.0 if sc.disable_sc else p.sc_hazard_per_lap
    raw_incident = float((h_dnf * sc.incident_share).sum())
    p_sc_inc = min(sc.p_sc_given_incident, 0.6 * target / raw_incident) if raw_incident > 0 else 0.0
    exp_incident_per_lap = raw_incident * p_sc_inc
    h_sc = max(0.0, target - exp_incident_per_lap)
    sc_exit = 1 / max(p.sc_mean_duration_laps, 1.0)

    # tyre parameter arrays [compound]
    comps = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE"]
    off = np.array([p.tyres[c].offset_s for c in comps])
    deg = np.array([p.tyres[c].deg_s_per_lap for c in comps])
    deg2 = np.array([p.tyres[c].deg2_s_per_lap2 for c in comps])

    # plans with jitter -> pit laps / compounds per (sim, driver, stop)
    max_stops = 3
    pit_lap = np.full((N, D, max_stops), 10_000)
    pit_comp = np.zeros((N, D, max_stops), dtype=int)
    start_comp = np.zeros((N, D), dtype=int)
    for d, e in enumerate(entrants):
        plan = e.plan or sc.focus_plans.get(e.driver_id) or sc.default_plan or [("MEDIUM", T // 2), ("HARD", T - T // 2)]
        laps, cs = _plan_arrays(plan, T)
        start_comp[:, d] = COMPOUND_IDX[plan[0][0]]
        for k, (lp, cc) in enumerate(zip(laps[:max_stops], cs[:max_stops], strict=False)):
            jitter = rng.integers(-sc.plan_jitter_laps, sc.plan_jitter_laps + 1, N) if e.plan is None and \
                e.driver_id not in sc.focus_plans else 0
            pit_lap[:, d, k] = np.clip(lp + jitter, p.min_stint_laps, T - p.min_stint_laps)
            pit_comp[:, d, k] = cc
    comp = start_comp.copy()
    age = np.zeros((N, D))
    stop_idx = np.zeros((N, D), dtype=int)
    cum = np.tile(np.array([0.25 * (e.grid - 1) for e in entrants], dtype=float), (N, 1))
    alive = np.ones((N, D), dtype=bool)
    laps_done = np.zeros((N, D), dtype=int)
    sc_active = np.zeros(N, dtype=bool)
    sc_laps_count = np.zeros(N, dtype=int)
    sc_any = np.zeros(N, dtype=bool)
    pending_sc = np.zeros(N, dtype=bool)
    n_stops = np.zeros((N, D), dtype=int)
    rows_n = np.arange(N)[:, None]
    wet_flag = np.zeros(T + 2, dtype=bool)
    if sc.weather:
        for L in range(1, T + 1):
            wet_flag[L] = sc.weather.is_wet(L)
    on_inter = np.zeros((N, D), dtype=bool)

    for L in range(1, T + 1):
        # --- neutralisation state for this lap
        start = (~sc_active) & ((rng.random(N) < h_sc) | pending_sc) & (L > 1)
        cont_ = sc_active & (rng.random(N) > sc_exit)
        sc_active = start | cont_
        if sc.forced_sc_lap is not None:  # scenario: SC certainly deployed for a fixed window
            f0, f1 = sc.forced_sc_lap, sc.forced_sc_lap + sc.forced_sc_duration
            if f0 <= L < f1:
                sc_active[:] = True
            elif f1 == L:
                sc_active = start.copy()
        pending_sc[:] = False
        sc_any |= sc_active
        sc_laps_count += sc_active
        # --- lap times
        c_off, c_deg, c_deg2 = off[comp], deg[comp], deg2[comp]
        lt = p.base_lap_s + pace + c_off + c_deg * age + c_deg2 * age**2 - p.fuel_effect_s_per_lap * (L - 1)
        if sc.weather is not None:
            wet = wet_flag[L]
            lt = lt + np.where(on_inter, sc.weather.inter_wet_penalty_s if wet else sc.weather.inter_dry_penalty_s,
                               sc.weather.slick_penalty_s if wet else 0.0)
        lt = lt + rng.normal(0, p.lap_noise_s, (N, D))
        if L == 1:
            lt = lt + 2.0
        lt = np.where(sc_active[:, None], p.base_lap_s * p.sc_lap_factor + rng.normal(0, 0.3, (N, D)), lt)
        # --- pit stops (planned, opportunistic under SC, weather-driven)
        next_lap = np.take_along_axis(pit_lap, np.minimum(stop_idx, max_stops - 1)[..., None], axis=2)[..., 0]
        next_lap = np.where(stop_idx >= max_stops, 10_000, next_lap)
        planned = (next_lap == L)
        opportunistic = sc_active[:, None] & (next_lap - L <= 8) & (next_lap > L) & (age >= p.min_stint_laps)
        weather_pit = np.zeros((N, D), dtype=bool)
        if sc.weather is not None:
            to_inter = wet_flag[L] & ~on_inter & (rng.random((N, D)) < 0.75)
            to_slick = (~wet_flag[L]) & on_inter & (sc.weather.end_lap < L)
            weather_pit = to_inter | to_slick
        pit_now = (planned | opportunistic | weather_pit) & alive & (L < T)
        loss = p.pit_loss_s * np.where(sc_active[:, None], p.sc_pit_loss_factor, 1.0)
        lt = lt + np.where(pit_now, loss, 0.0)
        new_comp = np.take_along_axis(pit_comp, np.minimum(stop_idx, max_stops - 1)[..., None], axis=2)[..., 0]
        if sc.weather is not None:
            new_comp = np.where(weather_pit & wet_flag[L], 3, np.where(weather_pit, 1, new_comp))
            on_inter = np.where(pit_now, new_comp == 3, on_inter)
        comp = np.where(pit_now, new_comp, comp)
        age = np.where(pit_now, 0, age + 1)
        stop_idx = stop_idx + (pit_now & (planned | opportunistic)).astype(int)
        n_stops += pit_now
        # --- retirements
        dnf_now = alive & (rng.random((N, D)) < h_dnf[None, :])
        incident = dnf_now & (rng.random((N, D)) < sc.incident_share)
        pending_sc |= (incident & (rng.random((N, D)) < p_sc_inc)).any(axis=1)
        # --- positions & hold-ups (process in running order)
        proposed = np.where(alive, cum + lt, np.inf)
        order = np.argsort(np.where(alive, cum, np.inf), axis=1)
        green = ~sc_active
        for k in range(1, D):
            me = order[:, k]
            ahead = order[:, k - 1]
            t_me = proposed[rows_n[:, 0], me]
            t_ah = proposed[rows_n[:, 0], ahead]
            valid = np.isfinite(t_me) & np.isfinite(t_ah) & green
            caught = valid & (t_me < t_ah + min_gap)
            pace_adv = (t_ah - t_me)
            p_pass = sc.overtake_ease / (1 + np.exp(-(pace_adv - 0.4) * 3))
            fail = caught & (rng.random(N) > p_pass)
            t_me = np.where(fail, t_ah + min_gap + dirty, t_me)
            close = valid & ~fail & (t_me - t_ah < 1.0) & (t_me > t_ah)
            t_me = np.where(close, t_me + dirty * (1 - sc.overtake_ease), t_me)
            proposed[rows_n[:, 0], me] = t_me
        if sc_active.any():  # bunch the field behind the safety car
            srt = np.sort(np.where(alive, proposed, np.inf), axis=1)
            ranks = np.argsort(np.argsort(np.where(alive, proposed, np.inf), axis=1), axis=1)
            leader = srt[:, :1]
            bunched = leader + 0.8 * ranks
            proposed = np.where(sc_active[:, None] & alive, np.minimum(proposed, np.maximum(bunched, cum + 1.0)), proposed)
        cum = np.where(alive, proposed, cum)
        laps_done = laps_done + alive
        alive = alive & ~dnf_now

    # classification: by laps completed desc, then time
    key = -laps_done * 1e7 + np.where(np.isfinite(cum), cum, 1e7)
    order = np.argsort(key, axis=1)
    finish_pos = np.empty((N, D), dtype=int)
    finish_pos[rows_n, order] = np.arange(1, D + 1)[None, :]
    finished = laps_done == T
    codes = [e.code for e in entrants]
    pos_dist = np.stack([(finish_pos == k).mean(axis=0) for k in range(1, D + 1)], axis=1)
    winner_time = np.where(finished, cum, np.inf).min(axis=1)
    table = pd.DataFrame({
        "driver_id": [e.driver_id for e in entrants], "code": codes, "team": [e.team for e in entrants],
        "grid": [e.grid for e in entrants], "pace_offset_s": [e.pace_offset_s for e in entrants],
        "p_dnf_input": p_dnf,
        "p_win": (finish_pos == 1).mean(axis=0), "p_podium": (finish_pos <= 3).mean(axis=0),
        "p_points": ((finish_pos <= 10) & finished).mean(axis=0), "p_dnf_sim": (~finished).mean(axis=0),
        "exp_position": finish_pos.mean(axis=0), "pos_p10": np.percentile(finish_pos, 10, axis=0),
        "pos_p90": np.percentile(finish_pos, 90, axis=0), "mean_stops": n_stops.mean(axis=0),
        "mean_gap_to_winner_s": np.where(finished, cum - winner_time[:, None], np.nan).mean(axis=0)
        if finished.any() else np.nan,
    }).sort_values("exp_position").reset_index(drop=True)
    return {
        "table": table, "position_distribution": pd.DataFrame(pos_dist, index=codes, columns=range(1, D + 1)),
        "p_safety_car": float(sc_any.mean()), "mean_sc_laps": float(sc_laps_count.mean()),
        "winner_time_mean_s": float(np.mean(winner_time[np.isfinite(winner_time)])) if np.isfinite(winner_time).any() else None,
        "n_sims": N, "seed": sc.seed, "independent_sc_hazard": h_sc, "incident_sc_hazard": exp_incident_per_lap,
        "p_sc_given_incident_effective": p_sc_inc, "target_sc_hazard": target,
        "finish_positions": finish_pos, "codes": codes,
    }


def focus_strategy_comparison(p: StrategyParams, entrants: list[Entrant], sc: Scenario, driver_id: str,
                              plans: dict[str, Plan]) -> pd.DataFrame:
    """Run the simulation once per candidate plan for one driver with the same seed (common random numbers)."""
    rows = []
    for name, plan in plans.items():
        s2 = Scenario(**{**sc.__dict__, "focus_plans": {driver_id: plan}})
        res = simulate_race(p, entrants, s2)
        idx = [e.driver_id for e in entrants].index(driver_id)
        fp = res["finish_positions"][:, idx]
        rows.append({"strategy": name, "exp_position": float(fp.mean()), "p_win": float((fp == 1).mean()),
                     "p_podium": float((fp <= 3).mean()), "p_points": float((fp <= 10).mean()),
                     "pos_p10": float(np.percentile(fp, 10)), "pos_p90": float(np.percentile(fp, 90))})
    return pd.DataFrame(rows).sort_values("exp_position").reset_index(drop=True)
