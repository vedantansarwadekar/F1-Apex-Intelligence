"""Stochastic dynamic programming (finite-horizon MDP) pit-strategy optimiser.

State at the end of lap L: (compound c, tyre age a, set of compounds used u, whether lap L was under SC s).
Actions: STAY or pit for compound c'. Pit cost = pit_loss (x sc factor if lap L was neutralised).
Lap L+1 neutralisation follows a two-state Markov chain (deploy hazard h, mean duration D).
Terminal cost: +PENALTY if fewer than two dry compounds were used (dry race rule).

Solved exactly by backward induction (vectorised over tyre age). The resulting policy is *optimal for this
simulator and these parameters* - not a claim about real-world optimality.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from apex.strategy.engine import Plan, Policy
from apex.strategy.model import DRY_COMPOUNDS, StrategyParams, WeatherScenario

PENALTY = 1e4


@dataclass
class DPSolution:
    params: StrategyParams
    compounds: tuple[str, ...]
    value: np.ndarray        # [L, c, u, s, a] expected remaining time after deciding at end of lap L
    policy: np.ndarray       # same shape, action index (0 = stay, k+1 = pit to compound k)
    start_values: dict[str, float]
    weather: WeatherScenario | None

    @property
    def best_start(self) -> str:
        return min(self.start_values, key=self.start_values.get)  # type: ignore[arg-type]

    @property
    def expected_time_s(self) -> float:
        return self.start_values[self.best_start]

    def action(self, lap: int, compound: str, age: int, used: frozenset[str], sc: bool) -> str:
        c = self.compounds.index(compound)
        u = sum(1 << self.compounds.index(x) for x in used if x in self.compounds)
        a = min(age, self.value.shape[-1] - 1)
        k = int(self.policy[lap, c, u, int(sc), a])
        return "STAY" if k == 0 else self.compounds[k - 1]

    def as_policy(self) -> Policy:
        return lambda s: self.action(s["lap"], s["compound"], s["age"], s["used"], s["sc"])

    def nominal_plan(self) -> Plan:
        """Roll the policy forward with no Safety Car (the green-flag recommendation)."""
        comp, age, used = self.best_start, 0, {self.best_start}
        stints: list[list[Any]] = [[comp, 0]]
        for lap in range(1, self.params.total_laps + 1):
            age += 1
            stints[-1][1] += 1
            if lap < self.params.total_laps:
                act = self.action(lap, comp, age, frozenset(used), False)
                if act != "STAY":
                    comp, age = act, 0
                    used.add(act)
                    stints.append([comp, 0])
        return [(c, int(n)) for c, n in stints]

    def sc_response(self) -> list[dict[str, Any]]:
        """Along the nominal path: what the policy does if lap L turns out to be neutralised."""
        comp, age, used = self.best_start, 0, {self.best_start}
        rows = []
        for lap in range(1, self.params.total_laps):
            age += 1
            act_sc = self.action(lap, comp, age, frozenset(used), True)
            act_green = self.action(lap, comp, age, frozenset(used), False)
            rows.append({"lap": lap, "compound": comp, "tyre_age": age, "if_green": act_green, "if_sc": act_sc})
            if act_green != "STAY":
                comp, age = act_green, 0
                used.add(comp)
        return rows


def solve(p: StrategyParams, weather: WeatherScenario | None = None,
          compounds: tuple[str, ...] | None = None) -> DPSolution:
    if compounds is None:
        compounds = DRY_COMPOUNDS + (("INTERMEDIATE",) if weather is not None else ())
    T, nc = p.total_laps, len(compounds)
    nu = 1 << nc
    A = T + 1
    ages = np.arange(A)
    h = float(np.clip(p.sc_hazard_per_lap, 0, 1))
    stay_sc = 1 - 1 / max(p.sc_mean_duration_laps, 1.0)
    trans = np.array([[1 - h, h], [1 - stay_sc, stay_sc]])  # P(s' | s)
    dry_mask = sum(1 << compounds.index(c) for c in DRY_COMPOUNDS if c in compounds)
    inter_mask = (1 << compounds.index("INTERMEDIATE")) if "INTERMEDIATE" in compounds else 0

    def legal(u: int) -> bool:
        if weather is not None or (u & inter_mask):
            return True
        return bin(u & dry_mask).count("1") >= 2

    # lap time tables: green[L, c, a] for lap L run on compound c at age a (age before the lap)
    green = np.zeros((T + 2, nc, A))
    for L in range(1, T + 1):
        for ci, c in enumerate(compounds):
            green[L, ci] = p.lap_time(L, c, ages, weather)
    sc_time = p.sc_lap_time()

    V = np.full((T + 1, nc, nu, 2, A), np.inf)
    pol = np.zeros((T + 1, nc, nu, 2, A), dtype=np.int8)
    for ci in range(nc):
        for u in range(nu):
            if not (u >> ci) & 1:
                continue
            V[T, ci, u, :, :] = 0.0 if legal(u) else PENALTY

    def cont(L: int, ci: int, u: int, s: int, a: np.ndarray) -> np.ndarray:
        """Expected cost of running lap L+1 on (ci, age a) then continuing from end of lap L+1."""
        nxt = np.minimum(a + 1, A - 1)
        tot = np.zeros_like(a, dtype=float)
        for s2 in (0, 1):
            lap_t = sc_time if s2 else green[L + 1, ci, a]
            tot += trans[s, s2] * (lap_t + V[L + 1, ci, u, s2, nxt])
        return tot

    for L in range(T - 1, -1, -1):
        for ci in range(nc):
            for u in range(nu):
                if not (u >> ci) & 1:
                    continue
                for s in (0, 1):
                    best = cont(L, ci, u, s, ages)
                    act = np.zeros(A, dtype=np.int8)
                    if 1 <= L <= T - p.min_stint_laps:
                        pit_cost = p.pit_loss_s * (p.sc_pit_loss_factor if s else 1.0)
                        can = ages >= p.min_stint_laps
                        for cj in range(nc):
                            u2 = u | (1 << cj)
                            alt = pit_cost + cont(L, cj, u2, s, np.zeros(A, dtype=int))
                            better = can & (alt < best)
                            best = np.where(better, alt, best)
                            act = np.where(better, cj + 1, act)
                    V[L, ci, u, s] = best
                    pol[L, ci, u, s] = act
    start = {c: float(V[0, ci, 1 << ci, 0, 0]) for ci, c in enumerate(compounds) if c in DRY_COMPOUNDS
             or weather is not None}
    return DPSolution(p, compounds, V, pol, start, weather)
