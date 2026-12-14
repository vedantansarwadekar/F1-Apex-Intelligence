"""Single-car race-time model shared by the rule-based, Monte Carlo, DP and RL strategy engines.

Lap time of race lap L on compound c with tyre age a (laps already completed on the set):

    t(L, c, a) = base + offset_c + deg_c * a + deg2_c * a^2 - fuel_effect * (L - 1) + weather(L, c) + noise

Pit stop: ``pit_loss`` added to the in-lap (x ``sc_pit_loss_factor`` under SC/VSC).
Safety Car: two-state Markov chain (green / SC) with per-lap deployment hazard and mean duration;
SC laps take ``base * sc_lap_factor`` regardless of tyre state.
Dry-race rule: at least two different dry compounds must be used unless wet tyres were used.

Every parameter carries its provenance ('estimated' from data or 'assumption' from config).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
ALL_COMPOUNDS = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE")
DEFAULT_TYRES = {  # ASSUMPTION fallbacks (relative to MEDIUM) when a compound is not observed
    "SOFT": (-0.60, 0.080, 0.0010), "MEDIUM": (0.0, 0.050, 0.0006), "HARD": (0.40, 0.030, 0.0003),
    "INTERMEDIATE": (0.0, 0.060, 0.0010),
}


@dataclass
class TyreParams:
    offset_s: float
    deg_s_per_lap: float
    deg2_s_per_lap2: float = 0.0
    source: str = "assumption"


@dataclass
class WeatherScenario:
    """Rain between ``start_lap`` and ``end_lap`` (inclusive). Penalties are ASSUMPTIONS."""
    start_lap: int
    end_lap: int
    slick_penalty_s: float = 9.0
    inter_wet_penalty_s: float = 3.0
    inter_dry_penalty_s: float = 4.0

    def is_wet(self, lap: int) -> bool:
        return self.start_lap <= lap <= self.end_lap


@dataclass
class StrategyParams:
    race_id: str
    circuit_id: str
    total_laps: int
    base_lap_s: float
    fuel_effect_s_per_lap: float
    pit_loss_s: float
    tyres: dict[str, TyreParams]
    sc_hazard_per_lap: float = 0.012
    sc_mean_duration_laps: float = 4.0
    sc_pit_loss_factor: float = 0.55
    sc_lap_factor: float = 1.35
    lap_noise_s: float = 0.35
    outlap_penalty_s: float = 0.0  # warm-up handled inside pit_loss estimate (in-lap + out-lap)
    min_stint_laps: int = 5
    provenance: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StrategyParams:
        d = dict(d)
        d["tyres"] = {k: TyreParams(**v) for k, v in d["tyres"].items()}
        return cls(**d)

    # ------------------------------------------------------------------ lap time
    def tyre_delta(self, compound: str, age: np.ndarray | float) -> np.ndarray | float:
        tp = self.tyres[compound]
        return tp.offset_s + tp.deg_s_per_lap * age + tp.deg2_s_per_lap2 * np.square(age)

    def lap_time(self, lap: int, compound: str, age: np.ndarray | float,
                 weather: WeatherScenario | None = None) -> np.ndarray | float:
        t = self.base_lap_s + self.tyre_delta(compound, age) - self.fuel_effect_s_per_lap * (lap - 1)
        if weather is not None:
            wet = weather.is_wet(lap)
            if compound == "INTERMEDIATE":
                t = t + (weather.inter_wet_penalty_s if wet else weather.inter_dry_penalty_s)
            elif wet:
                t = t + weather.slick_penalty_s
        elif compound == "INTERMEDIATE":
            t = t + 4.0
        return t

    def sc_lap_time(self) -> float:
        return self.base_lap_s * self.sc_lap_factor


def default_params(race_id: str = "generic", total_laps: int = 57, base_lap_s: float = 92.0) -> StrategyParams:
    from apex.config import get_settings

    s = get_settings()
    return StrategyParams(
        race_id=race_id, circuit_id="generic", total_laps=total_laps, base_lap_s=base_lap_s,
        fuel_effect_s_per_lap=float(s.get("strategy.fuel_effect_s_per_lap", 0.055)),
        pit_loss_s=float(s.get("strategy.default_pit_loss_s", 22.0)),
        tyres={c: TyreParams(*v) for c, v in DEFAULT_TYRES.items()},
        sc_pit_loss_factor=float(s.get("strategy.sc_pit_loss_factor", 0.55)),
        sc_lap_factor=float(s.get("strategy.sc_lap_time_factor", 1.35)),
        min_stint_laps=int(s.get("strategy.min_stint_laps", 5)),
        provenance={k: "assumption" for k in ("base_lap_s", "fuel_effect", "pit_loss", "tyres", "sc_hazard")},
        notes=["Generic parameters (no race calibration)."],
    )
