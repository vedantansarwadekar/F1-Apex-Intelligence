"""Strategy engine, DP optimality, Monte Carlo reproducibility, race simulator calibration, RL environment."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from apex.simulation.race_sim import Entrant, Scenario, simulate_race
from apex.strategy import engine as E
from apex.strategy.dp import solve
from apex.strategy.model import StrategyParams, default_params


@pytest.fixture()
def params() -> StrategyParams:
    p = default_params("t", total_laps=40, base_lap_s=90.0)
    p.sc_hazard_per_lap = 0.0
    return p


def test_plan_validity(params: StrategyParams) -> None:
    assert not E.valid_plan([("MEDIUM", 40)], 40, 5)  # no stop: illegal in the dry
    assert not E.valid_plan([("MEDIUM", 20), ("MEDIUM", 20)], 40, 5)  # same compound twice
    assert E.valid_plan([("MEDIUM", 20), ("HARD", 20)], 40, 5)
    assert not E.valid_plan([("MEDIUM", 3), ("HARD", 37)], 40, 5)  # stint too short


def test_dp_matches_exhaustive_search_without_sc(params: StrategyParams) -> None:
    """With no Safety Car risk the stochastic DP is deterministic -> its value equals the exhaustive optimum."""
    params.lap_noise_s = 0.0
    sol = solve(params)
    best = E.enumerate_plans(params, max_stops=2, step=1)
    plan = sol.nominal_plan()
    assert E.valid_plan(plan, params.total_laps, params.min_stint_laps)
    assert sol.expected_time_s <= best["race_time_s"].iloc[0] + 1e-6
    assert E.plan_race_time(params, plan) == pytest.approx(sol.expected_time_s, abs=1e-6)


def test_dp_pits_under_sc_when_close_to_window() -> None:
    p = default_params("t", total_laps=50)
    p.sc_hazard_per_lap = 0.03
    sol = solve(p)
    resp = sol.sc_response()
    assert any(r["if_sc"] != "STAY" and r["if_green"] == "STAY" for r in resp)  # opportunistic SC stops exist


def test_monte_carlo_reproducible_and_dp_not_worse() -> None:
    p = default_params("t", total_laps=45)
    p.sc_hazard_per_lap = 0.02
    sol = solve(p)
    rule = E.rule_based_plan(p)
    strategies = {"dp": (sol.as_policy(), sol.best_start), "rule": (E.plan_policy(rule), rule[0][0])}
    a = E.monte_carlo(p, strategies, n_sims=150, seed=5)
    b = E.monte_carlo(p, strategies, n_sims=150, seed=5)
    assert a["summary"].equals(b["summary"])
    s = a["summary"].set_index("strategy")["mean_s"]
    assert s["dp"] <= s["rule"] + 1e-6  # DP is optimal in expectation within the simulator


def test_undercut_gain_increases_with_delay() -> None:
    p = default_params("t", total_laps=50)
    t = E.undercut_analysis(p, 20, 1.0, defender_age=20)
    assert t["attacker_gain_s"].is_monotonic_increasing


def _entrants(n: int = 10) -> list[Entrant]:
    return [Entrant(f"d{i}", f"D{i:02d}", "T", i + 1, 0.15 * i, 0.08) for i in range(n)]


def test_race_simulator_properties() -> None:
    p = default_params("t", total_laps=40)
    p.sc_hazard_per_lap = 0.015
    sc = Scenario(n_sims=600, seed=3, default_plan=[("MEDIUM", 20), ("HARD", 20)])
    r1, r2 = simulate_race(p, _entrants(), sc), simulate_race(p, _entrants(), sc)
    assert r1["table"].equals(r2["table"])  # reproducible
    t = r1["table"]
    assert t["p_win"].sum() == pytest.approx(1.0, abs=1e-9)
    assert t.sort_values("pace_offset_s").iloc[0]["p_win"] == t["p_win"].max()  # fastest car most likely to win
    # retirement calibration: simulated DNF rate matches the single input probability (no double counting)
    assert t["p_dnf_sim"].mean() == pytest.approx(0.08, abs=0.03)
    # total SC frequency stays near the calibrated hazard although incidents can trigger SCs
    expected = 1 - (1 - p.sc_hazard_per_lap) ** (p.total_laps - 1)
    assert r1["p_safety_car"] == pytest.approx(expected, abs=0.08)
    forced = simulate_race(p, _entrants(), Scenario(n_sims=200, seed=3, forced_sc_lap=15,
                                                    default_plan=[("MEDIUM", 20), ("HARD", 20)]))
    assert forced["p_safety_car"] == 1.0


def test_rl_environment_contract() -> None:
    from apex.strategy.rl import make_env_class

    Env = make_env_class()
    p = default_params("t", total_laps=30)
    for safety, legal, forced in ((False, False, 0), (True, True, 1)):
        env = Env([p], seed=0, safety_layer=safety)
        obs, _ = env.reset(seed=1)
        assert obs.shape == (12,) and env.observation_space.contains(obs)
        done, steps, info = False, 0, {}
        while not done:
            obs, r, done, _, info = env.step(0)  # never pit voluntarily
            steps += 1
        assert steps == p.total_laps - 1
        # without the safety layer never stopping breaks the two-compound rule; with it a stop is forced
        assert info["legal"] is legal and info["forced_stops"] == forced
    _ = np


@pytest.mark.slow
def test_strategy_calibration_from_data(trained_lap_models: Any, synthetic: dict[str, Any]) -> None:
    from apex.strategy.calibration import calibrate_race

    cat = synthetic["catalog"]
    p = calibrate_race(cat, cat.lap_race_ids()[-1])
    assert 50 < p.base_lap_s < 150 and 10 < p.pit_loss_s < 40
    assert p.provenance["pit_loss"].startswith("estimated") or p.provenance["pit_loss"] == "assumption"
