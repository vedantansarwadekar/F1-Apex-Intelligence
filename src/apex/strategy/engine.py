"""Strategy evaluation: deterministic race time, enumeration, rule-based baseline, Monte Carlo, undercut.

A *plan* is a list of stints ``[(compound, n_laps), ...]`` whose lengths sum to the race distance.
A *policy* is a callable ``(state) -> action`` used in stochastic simulation (reacts to Safety Cars):
``state = {"lap", "compound", "age", "used", "sc", "laps_left"}``, action in {"STAY", "SOFT", "MEDIUM", "HARD", ...}.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from apex.models.tire_degradation.degradation import expected_stint_length
from apex.strategy.model import DRY_COMPOUNDS, StrategyParams, WeatherScenario

Plan = list[tuple[str, int]]
Policy = Callable[[dict[str, Any]], str]


def plan_label(plan: Plan) -> str:
    stops = len(plan) - 1
    return f"{stops}-stop " + " → ".join(f"{c[0]}{n}" for c, n in plan)


def plan_pit_laps(plan: Plan) -> list[int]:
    laps, acc = [], 0
    for _, n in plan[:-1]:
        acc += n
        laps.append(acc)
    return laps


def valid_plan(plan: Plan, total: int, min_stint: int, weather: WeatherScenario | None = None) -> bool:
    if sum(n for _, n in plan) != total or any(n < min_stint for _, n in plan):
        return False
    used = {c for c, _ in plan}
    if "INTERMEDIATE" in used or (weather is not None):
        return True
    return len(used & set(DRY_COMPOUNDS)) >= 2


def plan_race_time(p: StrategyParams, plan: Plan, sc_laps: set[int] | None = None,
                   weather: WeatherScenario | None = None, noise: np.ndarray | None = None) -> float:
    """Total race time of a fixed plan. ``sc_laps`` are neutralised laps; ``noise`` per-lap additive noise."""
    sc_laps = sc_laps or set()
    t, lap = 0.0, 1
    for k, (comp, n) in enumerate(plan):
        for age in range(n):
            if lap in sc_laps:
                t += p.sc_lap_time()
            else:
                t += float(p.lap_time(lap, comp, age, weather))
            if noise is not None:
                t += float(noise[lap - 1])
            lap += 1
        if k < len(plan) - 1:
            in_lap = lap - 1
            t += p.pit_loss_s * (p.sc_pit_loss_factor if in_lap in sc_laps else 1.0)
    return t


def lap_profile(p: StrategyParams, plan: Plan, weather: WeatherScenario | None = None,
                sc_laps: set[int] | None = None) -> pd.DataFrame:
    rows, lap, cum = [], 1, 0.0
    sc_laps = sc_laps or set()
    for k, (comp, n) in enumerate(plan):
        for age in range(n):
            lt = p.sc_lap_time() if lap in sc_laps else float(p.lap_time(lap, comp, age, weather))
            pit = (k < len(plan) - 1 and age == n - 1)
            if pit:
                lt += p.pit_loss_s * (p.sc_pit_loss_factor if lap in sc_laps else 1.0)
            cum += lt
            rows.append({"lap": lap, "compound": comp, "tyre_age": age + 1, "lap_time_s": lt, "cumulative_s": cum,
                         "pit_in": pit, "sc": lap in sc_laps})
            lap += 1
    return pd.DataFrame(rows)


def enumerate_plans(p: StrategyParams, max_stops: int = 2, step: int = 1,
                    compounds: tuple[str, ...] = DRY_COMPOUNDS, weather: WeatherScenario | None = None) -> pd.DataFrame:
    """Exhaustive search over 1- and 2-stop plans (deterministic, no SC). Returns sorted table."""
    total, m = p.total_laps, p.min_stint_laps
    rows = []
    for stops in range(1, max_stops + 1):
        for comps in product(compounds, repeat=stops + 1):
            if stops == 1:
                for a in range(m, total - m + 1, step):
                    plan = [(comps[0], a), (comps[1], total - a)]
                    if valid_plan(plan, total, m, weather):
                        rows.append((plan, plan_race_time(p, plan, weather=weather)))
            else:
                for a in range(m, total - 2 * m + 1, max(step, 2)):
                    for b in range(m, total - a - m + 1, max(step, 2)):
                        plan = [(comps[0], a), (comps[1], b), (comps[2], total - a - b)]
                        if valid_plan(plan, total, m, weather):
                            rows.append((plan, plan_race_time(p, plan, weather=weather)))
    df = pd.DataFrame(rows, columns=["plan", "race_time_s"]).sort_values("race_time_s").reset_index(drop=True)
    df["label"] = df["plan"].map(plan_label)
    df["stops"] = df["plan"].map(lambda x: len(x) - 1)
    df["delta_to_best_s"] = df["race_time_s"] - df["race_time_s"].iloc[0]
    return df


def best_per_family(table: pd.DataFrame) -> pd.DataFrame:
    """Best plan for each (stops, compound sequence) family."""
    fam = table["plan"].map(lambda pl: (len(pl) - 1, tuple(c for c, _ in pl)))
    return table.assign(family=fam).drop_duplicates("family").drop(columns="family").reset_index(drop=True)


def rule_based_plan(p: StrategyParams) -> Plan:
    """Baseline heuristic: one stop MEDIUM -> HARD; pit when the MEDIUM's cumulative degradation equals the
    pit loss (linear-degradation crossover), clipped to [35 %, 65 %] of race distance."""
    deg = max(p.tyres["MEDIUM"].deg_s_per_lap, 1e-3)
    n = expected_stint_length(deg, p.pit_loss_s)
    pit_lap = int(np.clip(round(n), round(0.35 * p.total_laps), round(0.65 * p.total_laps)))
    return [("MEDIUM", pit_lap), ("HARD", p.total_laps - pit_lap)]


# ------------------------------------------------------------------ stochastic simulation
@dataclass
class SCProcess:
    hazard: float
    mean_duration: float

    def sample(self, total: int, rng: np.random.Generator) -> set[int]:
        laps: set[int] = set()
        lap = 2
        while lap <= total:
            if rng.random() < self.hazard:
                dur = max(1, int(rng.geometric(1 / max(self.mean_duration, 1.0))))
                laps.update(range(lap, min(total, lap + dur - 1) + 1))
                lap += dur + 1
            else:
                lap += 1
        return laps


def plan_policy(plan: Plan) -> Policy:
    pits = dict(zip(plan_pit_laps(plan), [c for c, _ in plan[1:]], strict=False))
    return lambda s: pits.get(s["lap"], "STAY")


def simulate_policy(p: StrategyParams, policy: Policy, sc_laps: set[int], noise: np.ndarray,
                    start_compound: str, weather: WeatherScenario | None = None) -> dict[str, Any]:
    comp, age, used, t, stops = start_compound, 0, {start_compound}, 0.0, []
    for lap in range(1, p.total_laps + 1):
        sc = lap in sc_laps
        t += p.sc_lap_time() if sc else float(p.lap_time(lap, comp, age, weather))
        t += float(noise[lap - 1])
        age += 1
        if lap < p.total_laps:
            a = policy({"lap": lap, "compound": comp, "age": age, "used": frozenset(used), "sc": sc,
                        "laps_left": p.total_laps - lap})
            if a != "STAY":
                t += p.pit_loss_s * (p.sc_pit_loss_factor if sc else 1.0)
                comp, age = a, 0
                used.add(a)
                stops.append((lap, a))
    legal = (len(used & set(DRY_COMPOUNDS)) >= 2) or ("INTERMEDIATE" in used) or weather is not None
    return {"race_time_s": t, "stops": stops, "legal": legal}


def monte_carlo(p: StrategyParams, strategies: dict[str, tuple[Policy, str]], n_sims: int = 1000, seed: int = 42,
                weather: WeatherScenario | None = None, forced_sc: set[int] | None = None) -> dict[str, Any]:
    """Evaluate policies with common random numbers (same SC draws & lap noise for every strategy)."""
    rng = np.random.default_rng(seed)
    proc = SCProcess(p.sc_hazard_per_lap, p.sc_mean_duration_laps)
    names = list(strategies)
    times = np.zeros((n_sims, len(names)))
    sc_count = np.zeros(n_sims)
    for i in range(n_sims):
        sc = set(forced_sc) if forced_sc is not None else proc.sample(p.total_laps, rng)
        sc_count[i] = len(sc) > 0
        noise = rng.normal(0, p.lap_noise_s, p.total_laps)
        for j, nm in enumerate(names):
            pol, start = strategies[nm]
            r = simulate_policy(p, pol, sc, noise, start, weather)
            times[i, j] = r["race_time_s"] + (0 if r["legal"] else 1e4)
    summary = []
    best_idx = times.argmin(axis=1)
    for j, nm in enumerate(names):
        col = times[:, j]
        summary.append({"strategy": nm, "mean_s": float(col.mean()), "std_s": float(col.std()),
                        "p05_s": float(np.percentile(col, 5)), "p95_s": float(np.percentile(col, 95)),
                        "prob_best": float(np.mean(best_idx == j))})
    df = pd.DataFrame(summary).sort_values("mean_s").reset_index(drop=True)
    df["delta_mean_s"] = df["mean_s"] - df["mean_s"].iloc[0]
    return {"summary": df, "samples": pd.DataFrame(times, columns=names), "p_any_sc": float(sc_count.mean()),
            "n_sims": n_sims, "seed": seed}


# ------------------------------------------------------------------ undercut / overcut
def undercut_analysis(p: StrategyParams, pit_lap: int, gap_s: float, defender_age: int,
                      compound_old: str = "MEDIUM", compound_new: str = "HARD", max_delay: int = 6) -> pd.DataFrame:
    """Attacker (``gap_s`` behind) pits at the end of ``pit_lap``; defender (tyre age ``defender_age`` on
    ``pit_lap``) pits ``k`` laps later (k = 1..max_delay). Both lose ``pit_loss`` once (warm-up is inside the
    in-lap + out-lap pit-loss estimate). Window: attacker's out-lap .. defender's out-lap.
    ``gap_after_s`` > 0 means the attacker is ahead after both stops (undercut works); for the defender,
    negative values mean staying out (overcut) keeps position."""
    rows = []
    for k in range(1, max_delay + 1):
        if pit_lap + k + 1 > p.total_laps:
            break
        t_att, t_def = p.pit_loss_s, p.pit_loss_s
        for j in range(1, k + 1):
            lap = pit_lap + j
            t_att += float(p.lap_time(lap, compound_new, j - 1))
            t_def += float(p.lap_time(lap, compound_old, defender_age + j))
        lap = pit_lap + k + 1  # defender's out-lap: fresh tyre vs attacker's k-lap-old tyre
        t_att += float(p.lap_time(lap, compound_new, k))
        t_def += float(p.lap_time(lap, compound_new, 0))
        gain = t_def - t_att
        rows.append({"defender_delay_laps": k, "attacker_gain_s": gain, "gap_after_s": gain - gap_s,
                     "undercut_successful": gain - gap_s > 0})
    return pd.DataFrame(rows)


def sc_pit_decision(p: StrategyParams, plan: Plan, sc_lap: int, sc_duration: int = 4) -> dict[str, Any]:
    """Compare the planned strategy with an opportunistic stop under a Safety Car starting on ``sc_lap``."""
    sc_laps = set(range(sc_lap, min(p.total_laps, sc_lap + sc_duration - 1) + 1))
    base = plan_race_time(p, plan, sc_laps)
    best_alt, best_t = None, base
    pits = plan_pit_laps(plan)
    for k in range(len(plan) - 1):
        alt = [list(s) for s in plan]
        shift = sc_lap - pits[k]
        if abs(shift) > 15:
            continue
        alt[k][1] += shift
        alt[k + 1][1] -= shift
        alt_plan = [(c, n) for c, n in alt]
        if valid_plan(alt_plan, p.total_laps, p.min_stint_laps):
            t = plan_race_time(p, alt_plan, sc_laps)
            if t < best_t:
                best_alt, best_t = alt_plan, t
    return {"sc_laps": sorted(sc_laps), "planned_time_s": base, "best_alternative": best_alt,
            "alternative_time_s": best_t, "gain_s": base - best_t,
            "recommendation": (f"Pit under the Safety Car on lap {sc_lap} ({plan_label(best_alt)})"
                               if best_alt else "Stay on the planned strategy")}
