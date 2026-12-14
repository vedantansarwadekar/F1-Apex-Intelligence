"""Training dispatcher used by the CLI and the Settings page."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from apex.data.catalog import get_catalog
from apex.utils.logging import get_logger

log = get_logger(__name__)


def _race(cat: Any, tune: bool) -> Any:
    from apex.models.race_prediction.trainer import train_race_models

    return train_race_models(cat, tune=tune)


def _laptime(cat: Any, tune: bool) -> Any:
    from apex.models.lap_time.trainer import train_lap_models

    return train_lap_models(cat)


def _risk(cat: Any, tune: bool) -> Any:
    from apex.models.dnf.survival import train_dnf_survival
    from apex.models.safety_car.trainer import train_safety_car_models

    return {"safety_car": train_safety_car_models(cat), "dnf_survival": train_dnf_survival(cat)}


def _radio(cat: Any, tune: bool) -> Any:
    from apex.models.radio_nlp.trainer import train_radio_models

    return train_radio_models(cat)


def _strategy(cat: Any, tune: bool) -> Any:
    from apex.strategy.calibration import calibrate_all

    return calibrate_all(cat)


def _rl(cat: Any, tune: bool) -> Any:
    from apex.strategy.rl import train_rl_agent

    return train_rl_agent(cat)


TARGETS: dict[str, Callable[[Any, bool], Any]] = {
    "race": _race, "laptime": _laptime, "risk": _risk, "radio": _radio, "strategy": _strategy, "rl": _rl,
}
ORDER = ["race", "laptime", "strategy", "risk", "radio", "rl"]


def train(target: str = "all", dataset: str = "auto", tune: bool = False) -> dict[str, Any]:
    cat = get_catalog(None if dataset == "auto" else dataset)
    if not cat.available():
        raise RuntimeError(f"dataset '{cat.dataset}' is not available - run `python -m apex demo` or "
                           "`python -m apex ingest jolpica` first")
    targets = ORDER if target == "all" else [target]
    out: dict[str, Any] = {"dataset": cat.dataset}
    for t in targets:
        t0 = time.time()
        try:
            out[t] = TARGETS[t](cat, tune)
            out[t] = {"status": "ok", "seconds": round(time.time() - t0, 1), "result": out[t]}
        except Exception as exc:  # keep training other targets
            log.exception("training %s failed", t)
            out[t] = {"status": "failed", "error": repr(exc)}
    return out
