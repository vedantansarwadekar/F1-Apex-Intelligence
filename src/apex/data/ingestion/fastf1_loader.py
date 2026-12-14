"""FastF1 ingestion: lap timing, tyres, weather, race control, track status and telemetry.

FastF1 (https://docs.fastf1.dev) reads the public F1 live-timing archive (2018+). Everything is cached in
``data/raw/fastf1_cache``. Sessions are processed one at a time and are resumable through the ingestion log.
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from apex.config import get_settings
from apex.data.ingestion.jolpica import race_id
from apex.data.storage import MetadataStore, Warehouse
from apex.utils.logging import get_logger
from apex.utils.paths import get_paths

log = get_logger(__name__)

TRACK_STATUS_EVENT = {"4": "SC", "6": "VSC", "7": "VSC", "5": "RED"}


def _fastf1() -> Any:
    import fastf1

    fastf1.Cache.enable_cache(str(get_paths().fastf1_cache))
    try:
        fastf1.set_log_level("WARNING")
    except Exception:  # pragma: no cover - older versions
        pass
    return fastf1


def _td_seconds(s: pd.Series) -> pd.Series:
    if pd.api.types.is_timedelta64_dtype(s):
        return s.dt.total_seconds()
    return pd.to_numeric(s, errors="coerce")


# --------------------------------------------------------------------------- transforms
def transform_laps(laps: pd.DataFrame, rid: str, session_type: str) -> pd.DataFrame:
    if laps is None or laps.empty:
        return pd.DataFrame()
    df = pd.DataFrame({
        "race_id": rid,
        "session_type": session_type,
        "driver_code": laps["Driver"].astype(str),
        "driver_number": laps["DriverNumber"].astype(str),
        "team": laps["Team"].astype(str),
        "lap_number": pd.to_numeric(laps["LapNumber"], errors="coerce"),
        "lap_time_s": _td_seconds(laps["LapTime"]),
        "sector1_s": _td_seconds(laps["Sector1Time"]),
        "sector2_s": _td_seconds(laps["Sector2Time"]),
        "sector3_s": _td_seconds(laps["Sector3Time"]),
        "compound": laps["Compound"].fillna("UNKNOWN").astype(str).str.upper().replace({"NAN": "UNKNOWN", "NONE": "UNKNOWN"}),
        "tyre_life": pd.to_numeric(laps["TyreLife"], errors="coerce"),
        "fresh_tyre": laps["FreshTyre"],
        "stint": pd.to_numeric(laps["Stint"], errors="coerce"),
        "is_pit_in_lap": laps["PitInTime"].notna(),
        "is_pit_out_lap": laps["PitOutTime"].notna(),
        "track_status": laps["TrackStatus"].astype(str),
        "is_accurate": laps["IsAccurate"].astype(bool),
        "position": pd.to_numeric(laps["Position"], errors="coerce"),
        "lap_end_time_s": _td_seconds(laps["Time"]),
        "lap_start_time_s": _td_seconds(laps["LapStartTime"]),
        "lap_start_utc": pd.to_datetime(laps["LapStartDate"], utc=True, errors="coerce"),
        "speed_trap": pd.to_numeric(laps["SpeedST"], errors="coerce"),
        "speed_i1": pd.to_numeric(laps["SpeedI1"], errors="coerce"),
        "speed_i2": pd.to_numeric(laps["SpeedI2"], errors="coerce"),
        "speed_fl": pd.to_numeric(laps["SpeedFL"], errors="coerce"),
        "deleted": laps["Deleted"].fillna(False).astype(bool) if "Deleted" in laps else False,
        "is_personal_best": laps["IsPersonalBest"].fillna(False).astype(bool),
    })
    df = df.dropna(subset=["lap_number"])
    df["lap_number"] = df["lap_number"].astype(int)
    df["fresh_tyre"] = df["fresh_tyre"].astype("boolean")
    df.loc[~df["compound"].isin(["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "TEST_UNKNOWN"]), "compound"] = "UNKNOWN"
    return df.drop_duplicates(["driver_code", "lap_number"]).reset_index(drop=True)


def transform_weather(w: pd.DataFrame, rid: str, session_type: str) -> pd.DataFrame:
    if w is None or w.empty:
        return pd.DataFrame()
    return pd.DataFrame({
        "race_id": rid, "session_type": session_type, "time_s": _td_seconds(w["Time"]),
        "air_temp": w["AirTemp"], "track_temp": w["TrackTemp"], "humidity": w["Humidity"],
        "pressure": w["Pressure"], "rainfall": w["Rainfall"].astype(bool), "wind_speed": w["WindSpeed"],
        "wind_direction": w["WindDirection"],
    })


def transform_race_control(m: pd.DataFrame, rid: str, session_type: str) -> pd.DataFrame:
    if m is None or m.empty:
        return pd.DataFrame()
    col = lambda name: m[name] if name in m else pd.Series([None] * len(m))  # noqa: E731
    return pd.DataFrame({
        "race_id": rid, "session_type": session_type,
        "time_utc": pd.to_datetime(col("Time"), utc=True, errors="coerce"),
        "lap": pd.to_numeric(col("Lap"), errors="coerce"), "category": col("Category").astype(str),
        "message": col("Message").astype(str), "flag": col("Flag").astype(str), "scope": col("Scope").astype(str),
        "sector": pd.to_numeric(col("Sector"), errors="coerce"), "racing_number": col("RacingNumber").astype(str),
    })


def transform_track_status(ts: pd.DataFrame, rid: str, session_type: str) -> pd.DataFrame:
    if ts is None or ts.empty:
        return pd.DataFrame()
    return pd.DataFrame({
        "race_id": rid, "session_type": session_type, "time_s": _td_seconds(ts["Time"]),
        "status": ts["Status"].astype(str), "message": ts["Message"].astype(str),
    })


def lap_of_time(laps: pd.DataFrame) -> Callable[[float], int]:
    """Return f(session_time_s) -> race lap in progress, using the leader's lap start times."""
    starts = (laps.dropna(subset=["lap_start_time_s"]).groupby("lap_number")["lap_start_time_s"].min()
              .sort_index())
    lap_nums, lap_starts = starts.index.to_numpy(), starts.to_numpy()

    def f(t: float) -> int:
        idx = int(np.searchsorted(lap_starts, t, side="right")) - 1
        return int(lap_nums[max(idx, 0)]) if len(lap_nums) else 0

    return f


def derive_race_events(track_status: pd.DataFrame, laps: pd.DataFrame, rid: str) -> pd.DataFrame:
    """Contiguous SC / VSC / RED periods mapped to race laps (lap in progress at start/end)."""
    if track_status.empty or laps.empty:
        return pd.DataFrame(columns=["race_id", "event_type", "start_lap", "end_lap", "duration_laps"])
    ts = track_status.sort_values("time_s").reset_index(drop=True)
    to_lap = lap_of_time(laps)
    events, current, start_t = [], None, None
    for _, row in ts.iterrows():
        ev = TRACK_STATUS_EVENT.get(str(row["status"]))
        if ev != current:
            if current is not None and start_t is not None:
                events.append((current, start_t, row["time_s"]))
            current, start_t = ev, row["time_s"] if ev else None
    if current is not None and start_t is not None:
        events.append((current, start_t, float(laps["lap_end_time_s"].max())))
    out = []
    for ev, t0, t1 in events:
        s, e = to_lap(t0), to_lap(t1)
        if out and out[-1]["event_type"] == ev and s <= out[-1]["end_lap"] + 0:  # merge VSC deployed/ending
            out[-1]["end_lap"] = e
        else:
            out.append({"race_id": rid, "event_type": ev, "start_lap": s, "end_lap": e})
    df = pd.DataFrame(out)
    if not df.empty:
        df["duration_laps"] = (df["end_lap"] - df["start_lap"] + 1).clip(lower=1).astype(float)
    return df


def transform_telemetry(session: Any, laps: Any, max_laps_per_driver: int | None = None) -> pd.DataFrame:
    """Per-lap merged car + position telemetry (``Lap.get_telemetry``)."""
    frames = []
    for drv in laps["Driver"].dropna().unique():
        drv_laps = laps.pick_drivers(drv) if hasattr(laps, "pick_drivers") else laps.pick_driver(drv)
        drv_laps = drv_laps[drv_laps["LapTime"].notna()]
        if max_laps_per_driver:
            drv_laps = drv_laps.head(max_laps_per_driver)
        for _, lap in drv_laps.iterlaps():
            try:
                tel = lap.get_telemetry()
            except Exception:
                continue
            if tel is None or tel.empty:
                continue
            frames.append(pd.DataFrame({
                "driver_code": drv, "lap_number": int(lap["LapNumber"]),
                "time_s": _td_seconds(tel["Time"]).astype("float32"),
                "distance": tel["Distance"].astype("float32"), "speed": tel["Speed"].astype("float32"),
                "throttle": tel["Throttle"].astype("float32"), "brake": tel["Brake"].astype(bool),
                "gear": tel["nGear"].astype("int8"), "rpm": tel["RPM"].astype("float32"),
                "drs": tel["DRS"].astype("int16"), "x": tel["X"].astype("float32"), "y": tel["Y"].astype("float32"),
            }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def transform_circuit_info(info: Any, circuit_key: str) -> pd.DataFrame:
    rows = []
    for kind, frame in (("corner", info.corners), ("marshal_sector", info.marshal_sectors),
                        ("marshal_light", info.marshal_lights)):
        if frame is None or frame.empty:
            continue
        for _, r in frame.iterrows():
            rows.append({"circuit_key": circuit_key, "kind": kind, "number": int(r["Number"]),
                         "letter": str(r.get("Letter", "") or ""), "x": float(r["X"]), "y": float(r["Y"]),
                         "distance": float(r.get("Distance", np.nan)), "angle": float(r.get("Angle", np.nan))})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["rotation"] = float(getattr(info, "rotation", 0.0) or 0.0)
    return df


# --------------------------------------------------------------------------- orchestration
def _circuit_for(wh: Warehouse, rid: str) -> str | None:
    races = wh.read("races")
    hit = races.loc[races["race_id"] == rid, "circuit_id"]
    return str(hit.iloc[0]) if len(hit) else None


def ingest_session(season: int, rnd: int, session_type: str = "R", telemetry: bool = False,
                   wh: Warehouse | None = None, meta: MetadataStore | None = None) -> dict[str, int]:
    ff1 = _fastf1()
    paths = get_paths()
    wh = wh or Warehouse(paths.dataset_dir("real"), "real")
    meta = meta or MetadataStore(paths.metadata_db)
    rid = race_id(season, rnd)
    item = f"{rid}:{session_type}" + (":tel" if telemetry else "")
    session = ff1.get_session(season, rnd, session_type)
    session.load(laps=True, telemetry=telemetry, weather=True, messages=True)
    counts: dict[str, int] = {}
    laps = transform_laps(session.laps, rid, session_type)
    keys = ["race_id", "session_type"]
    if not laps.empty:
        wh.upsert("laps", laps, keys)
        counts["laps"] = len(laps)
    w = transform_weather(session.weather_data, rid, session_type)
    if not w.empty:
        wh.upsert("weather", w, keys)
    rc = transform_race_control(session.race_control_messages, rid, session_type)
    if not rc.empty:
        wh.upsert("race_control", rc, keys)
        counts["race_control"] = len(rc)
    ts = transform_track_status(session.track_status, rid, session_type)
    if not ts.empty:
        wh.upsert("track_status", ts, keys)
    if session_type == "R" and not laps.empty:
        ev = derive_race_events(ts, laps, rid)
        existing = wh.read("race_events")
        if not existing.empty:
            existing = existing[existing["race_id"] != rid]
        frames = [f for f in (existing, ev) if not f.empty]
        wh.write("race_events", pd.concat(frames, ignore_index=True) if frames else ev)
        counts["race_events"] = len(ev)
    circuit = _circuit_for(wh, rid)
    if circuit:
        try:
            ci = transform_circuit_info(session.get_circuit_info(), circuit)
            if not ci.empty:
                wh.upsert("circuit_corners", ci, ["circuit_key"])
        except Exception as exc:
            log.warning("circuit info unavailable for %s: %s", rid, exc)
    if telemetry:
        tel = transform_telemetry(session, session.laps)
        if not tel.empty:
            wh.write_telemetry(rid, session_type, tel)
            counts["telemetry"] = len(tel)
    meta.log_ingestion("fastf1", item, "real", "ok", rows=counts.get("laps", 0))
    del session
    gc.collect()
    return counts


def ingest_fastf1(seasons: list[int] | None = None, rounds: dict[int, list[int]] | None = None,
                  include_telemetry_sessions: bool = True,
                  progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Ingest race sessions for configured seasons (completed races only), then telemetry sessions."""
    settings = get_settings()
    paths = get_paths()
    wh = Warehouse(paths.dataset_dir("real"), "real")
    meta = MetadataStore(paths.metadata_db)
    say = progress or (lambda m: log.info(m))
    lo, hi = settings.get("data.fastf1.seasons", [2023, 2025])
    seasons = seasons or list(range(int(lo), int(hi) + 1))
    session_types = settings.get("data.fastf1.session_types", ["R"])
    races = wh.read("races")
    done = meta.ingested_items("fastf1")
    summary: dict[str, Any] = {"ok": 0, "skipped": 0, "failed": []}
    for season in seasons:
        if rounds and season in rounds:
            season_rounds = rounds[season]
        elif not races.empty:
            season_rounds = sorted(races.loc[(races["season"] == season) & (races["has_results"] == True), "round"])  # noqa: E712
        else:
            season_rounds = []
        for rnd in season_rounds:
            for st in session_types:
                item = f"{race_id(season, rnd)}:{st}"
                if item in done:
                    summary["skipped"] += 1
                    continue
                try:
                    c = ingest_session(season, int(rnd), st, telemetry=False, wh=wh, meta=meta)
                    summary["ok"] += 1
                    say(f"FastF1 {item}: {c}")
                except Exception as exc:
                    meta.log_ingestion("fastf1", item, "real", "failed", message=repr(exc))
                    summary["failed"].append(item)
                    say(f"FastF1 {item} failed: {exc!r}")
                    if "RateLimit" in type(exc).__name__:
                        say("FastF1 rate limit reached - stopping; re-run later to resume")
                        return summary
    if include_telemetry_sessions:
        for spec in settings.get("data.fastf1.telemetry_sessions", []) or []:
            item = f"{race_id(spec['season'], spec['round'])}:{spec['session']}:tel"
            if item in done:
                summary["skipped"] += 1
                continue
            try:
                c = ingest_session(int(spec["season"]), int(spec["round"]), spec["session"], telemetry=True,
                                   wh=wh, meta=meta)
                summary["ok"] += 1
                say(f"FastF1 telemetry {item}: {c}")
            except Exception as exc:
                meta.log_ingestion("fastf1", item, "real", "failed", message=repr(exc))
                summary["failed"].append(item)
                say(f"FastF1 telemetry {item} failed: {exc!r}")
    return summary
