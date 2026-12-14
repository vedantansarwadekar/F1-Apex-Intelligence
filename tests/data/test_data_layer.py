"""Data layer: validation, synthetic dataset consistency, catalog, OpenF1 / Jolpica transforms."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from apex.data.ingestion.jolpica import JolpicaClient
from apex.data.ingestion.openf1_loader import lap_track_status, neutral_periods, transform_laps
from apex.data.validation import SCHEMAS, validate_table
from apex.data.validation.validators import coerce_to_schema


def test_validation_catches_problems() -> None:
    # results PK is (race_id, driver_id, position_order): 1950s shared drives give one driver two classified rows,
    # but the same driver twice at the same classified position is a genuine duplicate.
    df = pd.DataFrame({"race_id": ["2024_01", "2024_01"], "season": [2024, 2024], "round": [1, 1],
                       "driver_id": ["a", "a"], "constructor_id": ["x", "x"], "position_order": [1, 1],
                       "is_dnf": [False, False], "status_category": ["finished", "weird"]})
    rep = validate_table(coerce_to_schema(df, SCHEMAS["results"]), "results")
    assert not rep.ok
    assert any("duplicates" in e for e in rep.errors)
    assert any("unexpected values" in e for e in rep.errors)


def test_synthetic_tables_valid(synthetic: dict[str, Any]) -> None:
    cat = synthetic["catalog"]
    for t in ("races", "results", "qualifying", "laps", "pit_stops", "race_events", "radio", "weather"):
        rep = validate_table(cat.table(t), t)
        assert rep.ok, (t, rep.errors)


def test_synthetic_consistency(synthetic: dict[str, Any]) -> None:
    cat = synthetic["catalog"]
    res = cat.results()
    for _rid, g in res.groupby("race_id"):
        assert sorted(g["position_order"]) == list(range(1, len(g) + 1))
        win = g[g["position_order"] == 1].iloc[0]
        assert not win["is_dnf"] and win["points"] == 25
    laps = cat.laps()
    # lap counts in results match lap table for classified finishers on the lead lap
    first = res[(res["status_category"] == "finished")].iloc[0]
    n = laps[(laps["race_id"] == first["race_id"]) & (laps["driver_code"] == first["driver_code"])]["lap_number"].max()
    assert n == first["laps"]
    # one pending race exists (for upcoming-race prediction)
    assert cat.next_race() is not None
    assert cat.is_synthetic and "SYNTHETIC" in cat.label
    assert all(d >= 2091 for d in cat.seasons())  # fictional seasons - never confusable with real data


def test_catalog_helpers(synthetic: dict[str, Any]) -> None:
    cat = synthetic["catalog"]
    opts = cat.race_options(with_laps_only=True)
    assert opts and all("value" in o for o in opts)
    assert cat.telemetry_sessions()
    rid, s = cat.telemetry_sessions()[0]
    tel = cat.telemetry(rid, s)
    assert {"speed", "throttle", "brake", "x", "y", "distance"} <= set(tel.columns)


def _rc(rows: list[tuple[str, float, str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame([{"date": pd.Timestamp(t, tz="UTC"), "lap_number": lap, "message": msg, "flag": flag,
                          "scope": scope, "category": "Flag"} for t, lap, msg, flag, scope in rows])


def test_neutral_periods_parsing() -> None:
    rc = _rc([
        ("2024-01-01 14:10", 5, "VIRTUAL SAFETY CAR DEPLOYED", "", ""),
        ("2024-01-01 14:12", 6, "VIRTUAL SAFETY CAR ENDING", "", ""),
        ("2024-01-01 14:30", 20, "SAFETY CAR DEPLOYED", "", ""),
        ("2024-01-01 14:36", 23, "SAFETY CAR IN THIS LAP", "", ""),
        ("2024-01-01 14:38", 24, "GREEN LIGHT - PIT EXIT OPEN", "GREEN", "Track"),
        ("2024-01-01 15:30", 57, "CHEQUERED FLAG", "CHEQUERED", "Track"),  # regression: 'CHEQUERED' contains 'RED'
    ])
    p = neutral_periods(rc)
    assert [(x["event_type"], x["start_lap"], x["end_lap"]) for x in p] == [("VSC", 5, 6), ("SC", 20, 23)]
    ts = lap_track_status(np.arange(1, 30), p)
    assert ts[4] == "16" and ts[5] == "6" and ts[19] == "14" and ts[22] == "4" and ts[23] == "1"


def test_openf1_lap_transform() -> None:
    t0 = pd.Timestamp("2024-07-07 14:00", tz="UTC")
    laps, stints, pits = [], [], []
    for drv, base in ((44, 90.0), (1, 90.5)):
        start = t0
        for ln in range(1, 11):
            dur = base + (5 if ln == 1 else 0) + (20 if ln == 5 else 0)
            laps.append({"driver_number": drv, "lap_number": ln, "date_start": start.isoformat(), "lap_duration": dur,
                         "duration_sector_1": dur / 3, "duration_sector_2": dur / 3, "duration_sector_3": dur / 3,
                         "is_pit_out_lap": ln == 6, "st_speed": 300, "i1_speed": 250, "i2_speed": 260})
            start = start + pd.Timedelta(seconds=dur)
        stints += [{"driver_number": drv, "stint_number": 1, "lap_start": 1, "lap_end": 5, "compound": "MEDIUM", "tyre_age_at_start": 0},
                   {"driver_number": drv, "stint_number": 2, "lap_start": 6, "lap_end": 10, "compound": "HARD", "tyre_age_at_start": 2}]
        pits.append({"driver_number": drv, "lap_number": 5, "pit_duration": 21.0})
    drivers = pd.DataFrame([{"driver_number": 44, "name_acronym": "HAM", "team_name": "Mercedes"},
                            {"driver_number": 1, "name_acronym": "VER", "team_name": "Red Bull"}])
    out, start_t = transform_laps(pd.DataFrame(laps), pd.DataFrame(stints), pd.DataFrame(pits), pd.DataFrame(), drivers, "2024_12", "R")
    ham = out[out["driver_code"] == "HAM"].set_index("lap_number")
    assert ham.loc[3, "compound"] == "MEDIUM" and ham.loc[3, "tyre_life"] == 3
    assert ham.loc[6, "compound"] == "HARD" and ham.loc[6, "tyre_life"] == 3  # tyre_age_at_start 2 + 1
    assert bool(ham.loc[5, "is_pit_in_lap"]) and bool(ham.loc[6, "is_pit_out_lap"])
    assert ham.loc[3, "position"] == 1  # HAM faster -> leads every lap
    assert not bool(ham.loc[1, "is_accurate"]) and bool(ham.loc[3, "is_accurate"])
    assert start_t == t0


class _FakeClient:
    def __init__(self, pages: dict[int, Any]) -> None:
        self.pages = pages

    def get_json(self, path: str, params: dict[str, Any] | None = None, max_age_s: float | None = None) -> Any:
        return self.pages[(params or {}).get("offset", 0)]


def test_jolpica_pages_are_merged() -> None:
    def res(pos: int, drv: str) -> dict[str, Any]:
        return {"position": str(pos), "positionText": str(pos), "points": "0", "grid": str(pos), "laps": "57",
                "status": "Finished", "Driver": {"driverId": drv, "code": drv[:3].upper(), "givenName": "A", "familyName": drv},
                "Constructor": {"constructorId": "t", "name": "T"}}
    p0 = {"MRData": {"total": "150", "RaceTable": {"Races": [{"round": "1", "Results": [res(1, "aaa"), res(2, "bbb")]},
                                                           {"round": "2", "Results": [res(1, "aaa")]}]}}}
    p1 = {"MRData": {"total": "150", "RaceTable": {"Races": [{"round": "2", "Results": [res(2, "bbb")]}]}}}
    api = JolpicaClient.__new__(JolpicaClient)
    api.client = _FakeClient({0: p0, 100: p1})  # type: ignore[assignment]
    df, drivers, _ = api.results(2030)
    assert len(df) == 4
    assert sorted(df[df["round"] == 2]["position_order"]) == [1, 2]  # race split across pages merged
    assert len(drivers) == 2
    _ = pytest
