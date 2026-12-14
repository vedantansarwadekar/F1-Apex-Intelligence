"""Calibrate :class:`StrategyParams` for a race from the tyre-degradation outputs and lap data."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from apex.analytics.historical import representative_laps
from apex.config import get_settings
from apex.data.catalog import DataCatalog
from apex.models.common import artifact_path, load_frame
from apex.strategy.model import DEFAULT_TYRES, StrategyParams, TyreParams

GROUP = "strategy"


def circuit_sc_rates(cat: DataCatalog, before_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Per-circuit SC / VSC deployments per race from races with lap data (optionally only before a date),
    shrunk towards the global rate with a Beta-style pseudo-count of 3 races."""
    ev = cat.race_events()
    lap_races = cat.lap_race_ids()
    races = cat.races()
    races = races[races["race_id"].isin(lap_races)]
    if before_date is not None:
        races = races[races["date"] < before_date]
    if races.empty:
        return pd.DataFrame(columns=["circuit_id", "races", "sc_per_race", "vsc_per_race"])
    ev = ev[ev["race_id"].isin(races["race_id"])] if not ev.empty else ev
    counts = races[["race_id", "circuit_id"]].copy()
    for kind in ("SC", "VSC", "RED"):
        n = ev[ev["event_type"] == kind].groupby("race_id").size() if not ev.empty else pd.Series(dtype=float)
        counts[kind] = counts["race_id"].map(n).fillna(0)
    glob = counts[["SC", "VSC", "RED"]].mean()
    g = counts.groupby("circuit_id").agg(races=("race_id", "count"), SC=("SC", "sum"), VSC=("VSC", "sum"),
                                          RED=("RED", "sum"))
    k = 3.0
    out = pd.DataFrame({
        "races": g["races"],
        "sc_per_race": (g["SC"] + k * glob["SC"]) / (g["races"] + k),
        "vsc_per_race": (g["VSC"] + k * glob["VSC"]) / (g["races"] + k),
        "red_per_race": (g["RED"] + k * glob["RED"]) / (g["races"] + k),
        "raw_sc_per_race": g["SC"] / g["races"],
    }).reset_index()
    out.attrs["global"] = glob.to_dict()
    return out


def calibrate_race(cat: DataCatalog, race_id: str) -> StrategyParams:
    s = get_settings()
    races = cat.races()
    row = races[races["race_id"] == race_id]
    circuit = str(row["circuit_id"].iloc[0]) if not row.empty else "unknown"
    laps = cat.laps(race_id)
    prov: dict[str, str] = {}
    notes: list[str] = []
    total = int(laps["lap_number"].max()) if not laps.empty else 57
    pooled = load_frame(cat.dataset, "tire_degradation", "pooled_race_models")
    pit = load_frame(cat.dataset, "tire_degradation", "pit_loss")
    pr = pooled[pooled["race_id"] == race_id] if pooled is not None else pd.DataFrame()

    fuel_assumed = float(s.get("strategy.fuel_effect_s_per_lap", 0.055))
    fuel, prov["fuel_effect"] = fuel_assumed, "assumption"
    if not pr.empty:
        trend = -float(pr["lap_trend_s_per_lap"].iloc[0])
        lo = -float(pr["lap_trend_ci_high"].iloc[0])  # lower CI bound of the (positive) fuel+track effect
        if 0.0 < trend < 0.2 and lo > 0:
            fuel, prov["fuel_effect"] = trend, "estimated (fuel + track evolution, pooled model)"
        else:
            notes.append(f"Estimated lap trend {trend:.3f} s/lap implausible or not significant; using assumption.")

    tyres: dict[str, TyreParams] = {}
    ref = str(pr["reference_compound"].iloc[0]) if not pr.empty else "MEDIUM"
    for c, (off, deg, deg2) in DEFAULT_TYRES.items():
        hit = pr[pr["compound"] == c] if not pr.empty else pd.DataFrame()
        if not hit.empty and hit["laps"].iloc[0] >= 40:
            slope = float(hit["slope_s_per_lap"].iloc[0])
            if slope <= 0.005:
                notes.append(f"{c}: estimated degradation {slope:.3f} s/lap <= 0 (confounded); floored at 0.005.")
                slope = 0.005
            tyres[c] = TyreParams(float(hit["offset_s"].iloc[0]), slope, 0.0, "estimated")
        else:
            tyres[c] = TyreParams(off, deg, deg2, "assumption")
    # re-reference assumed offsets to the estimated reference compound
    if ref != "MEDIUM" and tyres.get(ref) and tyres[ref].source == "estimated":
        shift = DEFAULT_TYRES[ref][0]
        for tp in tyres.values():
            if tp.source == "assumption":
                tp.offset_s = tp.offset_s - shift
    prov["tyres"] = ", ".join(f"{c}:{tp.source}" for c, tp in tyres.items())

    # base lap time from representative laps
    base, prov["base_lap_s"] = 92.0, "assumption"
    clean = representative_laps(laps) if not laps.empty else laps
    clean = clean[clean["compound"].isin(list(tyres))] if not clean.empty else clean
    if not clean.empty:
        adj = clean["lap_time_s"] + fuel * (clean["lap_number"] - 1) - np.array([
            tyres[c].offset_s + tyres[c].deg_s_per_lap * a for c, a in zip(clean["compound"],
                                                                         clean["tyre_life"].fillna(1), strict=False)])
        base, prov["base_lap_s"] = float(np.median(adj)), "estimated"
    noise = float(pr["residual_std_s"].iloc[0]) if not pr.empty else 0.35

    pit_loss, prov["pit_loss"] = float(s.get("strategy.default_pit_loss_s", 22.0)), "assumption"
    if pit is not None:
        hit = pit[(pit["race_id"] == race_id) & (pit["n"] >= 3)]
        if not hit.empty and not pd.isna(hit["pit_loss_s"].iloc[0]):
            pit_loss, prov["pit_loss"] = float(hit["pit_loss_s"].iloc[0]), f"estimated ({int(hit['n'].iloc[0])} stops)"

    date = row["date"].iloc[0] if not row.empty else None
    rates = circuit_sc_rates(cat, before_date=date)
    sc_per_race = rates.attrs.get("global", {}).get("SC", 0.6) if not rates.empty else 0.6
    hit = rates[rates["circuit_id"] == circuit] if not rates.empty else rates
    if not hit.empty:
        sc_per_race = float(hit["sc_per_race"].iloc[0])
        prov["sc_hazard"] = f"estimated from {int(hit['races'].iloc[0])} earlier race(s) at circuit (shrunk to global)"
    elif not rates.empty:
        prov["sc_hazard"] = "global rate from earlier races"
    else:
        prov["sc_hazard"] = "assumption"
    hazard = float(min(0.2, max(1e-4, sc_per_race / max(total, 1))))
    ev = cat.race_events()
    dur = float(ev.loc[ev["event_type"] == "SC", "duration_laps"].mean()) if not ev.empty and (ev["event_type"] == "SC").any() else 4.0

    return StrategyParams(
        race_id=race_id, circuit_id=circuit, total_laps=total, base_lap_s=base, fuel_effect_s_per_lap=fuel,
        pit_loss_s=pit_loss, tyres=tyres, sc_hazard_per_lap=hazard, sc_mean_duration_laps=dur if dur > 0 else 4.0,
        sc_pit_loss_factor=float(s.get("strategy.sc_pit_loss_factor", 0.55)),
        sc_lap_factor=float(s.get("strategy.sc_lap_time_factor", 1.35)), lap_noise_s=float(np.clip(noise, 0.15, 1.5)),
        min_stint_laps=int(s.get("strategy.min_stint_laps", 5)), provenance=prov, notes=notes,
    )


def save_params(cat: DataCatalog, p: StrategyParams) -> None:
    path = artifact_path(cat.dataset, GROUP, f"params_{p.race_id}", ".json")
    path.write_text(json.dumps(p.to_dict(), indent=2, default=float), encoding="utf-8")


def load_params(cat: DataCatalog, race_id: str) -> StrategyParams | None:
    path = artifact_path(cat.dataset, GROUP, f"params_{race_id}", ".json")
    if not path.exists():
        return None
    return StrategyParams.from_dict(json.loads(path.read_text(encoding="utf-8")))


def get_params(cat: DataCatalog, race_id: str) -> StrategyParams:
    return load_params(cat, race_id) or calibrate_race(cat, race_id)


def calibrate_all(cat: DataCatalog) -> dict[str, Any]:
    out = {}
    for rid in cat.lap_race_ids():
        p = calibrate_race(cat, rid)
        save_params(cat, p)
        out[rid] = {"base": round(p.base_lap_s, 3), "pit_loss": round(p.pit_loss_s, 2),
                    "fuel": round(p.fuel_effect_s_per_lap, 4), "sc_hazard": round(p.sc_hazard_per_lap, 4)}
    return {"calibrated_races": len(out), "sample": dict(list(out.items())[:5])}
