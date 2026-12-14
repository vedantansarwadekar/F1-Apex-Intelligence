"""Reinforcement-learning pit-strategy agent (Gymnasium environment + Stable-Baselines3 PPO).

Environment = the same single-car simulator used by the DP optimiser, so RL can be compared against the
exact DP optimum (an upper bound on performance *within this simulator*) and the rule-based baseline.

* State (12-dim, normalised): lap / T, laps remaining / T, tyre age / 40, compound one-hot (3),
  compounds-used one-hot (3), current lap neutralised (SC/VSC), degradation rate of current compound,
  pit loss / 30.  (Gap-to-competitor terms are not included: the environment is single-car.)
* Actions: 0 stay, 1 pit SOFT, 2 pit MEDIUM, 3 pit HARD (illegal pits - stint < min length - act as stay).
* Reward: -(lap time + pit cost - base lap) / 10 per lap; terminal -50 if the two-compound rule is broken.
* Transitions: SC Markov chain, Gaussian lap noise; reproducible with a seed.
* Domain randomisation over calibrated races; evaluation on chronologically later held-out races.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from apex.config import get_settings
from apex.data.catalog import DataCatalog
from apex.models.common import ModelCard, RunTracker, artifact_path, save_card, save_frame
from apex.strategy import dp as dp_mod
from apex.strategy.engine import SCProcess, plan_policy, rule_based_plan, simulate_policy
from apex.strategy.model import DRY_COMPOUNDS, StrategyParams
from apex.utils.logging import get_logger

log = get_logger(__name__)
GROUP = "strategy"
ACTIONS = ("STAY",) + DRY_COMPOUNDS


def _gym() -> Any:
    import gymnasium as gym

    return gym


def make_env_class() -> Any:
    gym = _gym()
    spaces = gym.spaces

    class PitStrategyEnv(gym.Env):
        metadata = {"render_modes": []}

        def __init__(self, params: list[StrategyParams], seed: int = 0, safety_layer: bool = True) -> None:
            super().__init__()
            self.params_list = params
            self.safety_layer = safety_layer
            self.forced_stops = 0
            self.observation_space = spaces.Box(low=-1.0, high=5.0, shape=(12,), dtype=np.float32)
            self.action_space = spaces.Discrete(len(ACTIONS))
            self._rng = np.random.default_rng(seed)
            self.p: StrategyParams = params[0]

        def _obs(self) -> np.ndarray:
            p = self.p
            comp = [float(self.comp == c) for c in DRY_COMPOUNDS]
            used = [float(c in self.used) for c in DRY_COMPOUNDS]
            deg = p.tyres[self.comp].deg_s_per_lap
            return np.array([self.lap / p.total_laps, (p.total_laps - self.lap) / p.total_laps, self.age / 40.0,
                             *comp, *used, float(self.sc), deg / 0.1, p.pit_loss_s / 30.0], dtype=np.float32)

        def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict]:
            if seed is not None:
                self._rng = np.random.default_rng(seed)
            opts = options or {}
            self.p = opts.get("params") or self.params_list[int(self._rng.integers(len(self.params_list)))]
            self.comp = opts.get("start_compound") or str(self._rng.choice(["SOFT", "MEDIUM"]))
            self.sc_laps = opts.get("sc_laps")
            if self.sc_laps is None:
                self.sc_laps = SCProcess(self.p.sc_hazard_per_lap, self.p.sc_mean_duration_laps).sample(
                    self.p.total_laps, self._rng)
            self.noise = opts.get("noise")
            if self.noise is None:
                self.noise = self._rng.normal(0, self.p.lap_noise_s, self.p.total_laps)
            self.lap, self.age, self.used, self.total = 0, 0, {self.comp}, 0.0
            self.sc = False
            self.forced_stops = 0
            # run lap 1 (no decision before the start)
            self._run_lap()
            return self._obs(), {}

        def _run_lap(self) -> float:
            self.lap += 1
            self.sc = self.lap in self.sc_laps
            t = self.p.sc_lap_time() if self.sc else float(self.p.lap_time(self.lap, self.comp, self.age))
            t += float(self.noise[self.lap - 1])
            self.age += 1
            self.total += t
            return t

        def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
            p = self.p
            pit_cost = 0.0
            target = ACTIONS[int(action)]
            allowed = (target != "STAY" and self.age >= p.min_stint_laps
                       and p.total_laps - self.lap >= p.min_stint_laps)
            if self.safety_layer and not allowed and p.total_laps - self.lap == p.min_stint_laps \
                    and len(self.used & set(DRY_COMPOUNDS)) < 2:
                # Safety layer: last legal stop without a second dry compound -> forced stop (counted)
                target = next(c for c in ("HARD", "MEDIUM", "SOFT") if c not in self.used)
                allowed = True
                self.forced_stops += 1
            if allowed:
                pit_cost = p.pit_loss_s * (p.sc_pit_loss_factor if self.sc else 1.0)
                self.comp, self.age = target, 0
                self.used.add(target)
                self.total += pit_cost
            lap_t = self._run_lap()
            reward = -(lap_t + pit_cost - p.base_lap_s) / 10.0
            done = self.lap >= p.total_laps
            info: dict[str, Any] = {}
            if done:
                legal = len(self.used & set(DRY_COMPOUNDS)) >= 2
                if not legal:
                    reward -= 50.0
                info = {"race_time_s": self.total, "legal": legal, "forced_stops": self.forced_stops}
            return self._obs(), float(reward), done, False, info

    return PitStrategyEnv


def evaluate(params: list[StrategyParams], model: Any | None, n_episodes: int, seed: int) -> pd.DataFrame:
    """Common-random-number comparison of RL vs DP (optimal in-simulator) vs rule-based."""
    Env = make_env_class()
    rng = np.random.default_rng(seed)
    rows = []
    for p in params:
        sol = dp_mod.solve(p)
        env = Env([p], seed=seed)
        rule = rule_based_plan(p)
        for ep in range(n_episodes):
            start = str(rng.choice(["SOFT", "MEDIUM"]))
            sc = SCProcess(p.sc_hazard_per_lap, p.sc_mean_duration_laps).sample(p.total_laps, rng)
            noise = rng.normal(0, p.lap_noise_s, p.total_laps)
            res = {"race_id": p.race_id, "episode": ep, "start": start, "sc_laps": len(sc)}
            r_dp = simulate_policy(p, sol.as_policy(), sc, noise, start)
            res["dp"] = r_dp["race_time_s"] + (0 if r_dp["legal"] else 1e4)
            r_rule = simulate_policy(p, plan_policy(rule), sc, noise, rule[0][0])
            res["rule_based"] = r_rule["race_time_s"]
            if model is not None:
                obs, _ = env.reset(options={"params": p, "start_compound": start, "sc_laps": sc, "noise": noise})
                done, info = False, {}
                while not done:
                    act, _ = model.predict(obs, deterministic=True)
                    obs, _, done, _, info = env.step(int(act))
                res["rl_ppo"] = info["race_time_s"] + (0 if info["legal"] else 1e4)
                res["rl_legal"] = info["legal"]
                res["rl_forced_stops"] = info.get("forced_stops", 0)
            rows.append(res)
    return pd.DataFrame(rows)


def train_rl_agent(cat: DataCatalog, timesteps: int | None = None) -> dict[str, Any]:
    from stable_baselines3 import PPO

    from apex.strategy.calibration import get_params

    seed = get_settings().seed
    races = cat.races()
    lap_races = [r for r in races.sort_values("date")["race_id"] if r in set(cat.lap_race_ids())]
    if len(lap_races) < 4:
        raise RuntimeError("need lap data for at least 4 races to train/evaluate the RL agent")
    params = [get_params(cat, r) for r in lap_races]
    n_test = max(2, len(params) // 5)
    train_p, test_p = params[:-n_test], params[-n_test:]
    timesteps = timesteps or int(get_settings().get("models.rl.timesteps", 200_000))
    Env = make_env_class()
    env = Env(train_p, seed=seed)
    tracker = RunTracker(f"{GROUP}.rl_ppo", cat.dataset, {"timesteps": timesteps, "train_races": len(train_p)})
    model = PPO("MlpPolicy", env, seed=seed, verbose=0, n_steps=2048, batch_size=256, gamma=0.999,
                learning_rate=3e-4, ent_coef=0.01, policy_kwargs={"net_arch": [64, 64]}, device="cpu")
    model.learn(total_timesteps=timesteps)
    path = artifact_path(cat.dataset, GROUP, "rl_ppo", "")
    model.save(str(path))
    ev = evaluate(test_p, model, n_episodes=40, seed=seed + 1)
    save_frame(cat.dataset, GROUP, "rl_evaluation", ev)
    summary = {
        "test_races": [p.race_id for p in test_p], "episodes": int(len(ev)),
        "mean_time_s": {k: float(ev[k].mean()) for k in ("dp", "rule_based", "rl_ppo")},
        "mean_regret_vs_dp_s": {k: float((ev[k] - ev["dp"]).mean()) for k in ("rule_based", "rl_ppo")},
        "rl_beats_rule_based_rate": float((ev["rl_ppo"] < ev["rule_based"]).mean()),
        "rl_illegal_rate": float(1 - ev["rl_legal"].mean()),
        "rl_forced_stop_rate": float((ev["rl_forced_stops"] > 0).mean()),
    }
    card = ModelCard(
        name="rl_ppo", group=GROUP, title="RL pit-strategy agent (PPO)",
        research_question="Can a reinforcement-learning agent learn pit-stop decisions that approach the optimal "
                          "policy of the calibrated race simulator and beat a rule-based strategy?",
        dataset=cat.dataset, target="Minimise expected race time (single car, no traffic)",
        features=["lap/T", "laps remaining/T", "tyre age", "compound one-hot", "compounds used", "SC flag",
                  "current compound degradation", "pit loss"],
        architecture="PPO (Stable-Baselines3), MLP 64x64, gamma 0.999",
        baseline="Rule-based 1-stop MEDIUM->HARD at linear-degradation crossover; DP optimum as reference",
        training_procedure=f"{timesteps} timesteps, domain randomisation over {len(train_p)} calibrated races "
                           "(start compound SOFT/MEDIUM random). Safety layer: if the last legal stop is reached "
                           "without a second dry compound, a stop is forced (its cost is paid; rate reported).",
        validation=f"{len(test_p)} chronologically later held-out races x 40 episodes with common random numbers.",
        metrics=summary,
        limitations=["The environment is a simplified single-car simulator (no traffic, no competitor reaction).",
                     "DP is optimal *for this simulator*; RL regret vs DP measures learning quality, not real-world "
                     "strategy quality.", "Parameters are calibrated estimates with uncertainty (see Strategy page)."]
        + (["Trained on SYNTHETIC demo data."] if cat.is_synthetic else []),
        data_summary={"train_races": [p.race_id for p in train_p][:50]},
    )
    save_card(card)
    tracker.finish(summary)
    log.info("RL: %s", summary)
    return summary
