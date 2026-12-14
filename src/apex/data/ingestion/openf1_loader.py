"""OpenF1-based lap / race-control / weather / telemetry ingestion (2023+), plus MultiViewer circuit data.

Why: since 2026 the F1 live-timing archive used by FastF1 returns HTTP 401 without an F1 account sign-in
(FastF1 >= 3.9 supports signing in, which requires the user's own credentials). OpenF1 exposes the same
underlying timing feeds for 2023+ without authentication, so it is the default lap-data source.

Derived fields (documented in DATA_SOURCES.md):
* ``tyre_life`` = stint ``tyre_age_at_start`` + laps into stint + 1 (FastF1 convention)
* ``position``  = running order by lap completion time among cars completing that lap
* ``track_status`` per lap and ``race_events`` from race-control SC / VSC / red-flag messages
* ``is_accurate`` = has lap time, not lap 1, not pit in/out, green track (proxy for FastF1 IsAccurate)
* telemetry ``distance`` = integral of speed over time within each lap
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from apex.config import get_settings
from apex.data.ingestion.openf1 import OpenF1Client
from apex.data.storage import MetadataStore, Warehouse
from apex.utils.http import CachedJsonClient
from apex.utils.logging import get_logger
from apex.utils.paths import get_paths

log = get_logger(__name__)
SESSION_NAMES = {"R": "Race", "Q": "Qualifying", "S": "Sprint"}
MULTIVIEWER_URL = "https://api.multiviewer.app/api/v1"
_DELETED = re.compile(r"CAR (\d+).*?(?:TIME|LAP).*?DELETED.*?LAP (\d+)", re.I)


# --------------------------------------------------------------------------- session matching
def match_sessions(api: OpenF1Client, races: pd.DataFrame, year: int, session_type: str) -> list[tuple[pd.Series, str]]:
    sessions = api.sessions(year, SESSION_NAMES[session_type])
    if sessions.empty:
        return []
    sessions["date_start"] = pd.to_datetime(sessions["date_start"], utc=True, format="ISO8601")
    yr = races[races["season"] == year]
    out = []
    for _, s in sessions.iterrows():
        if yr.empty:
            break
        delta = (yr["date"] - s["date_start"]).abs()
        if delta.min() > pd.Timedelta(days=3):
            continue
        out.append((s, str(yr.loc[delta.idxmin(), "race_id"])))
    return out


# --------------------------------------------------------------------------- neutralisations
def neutral_periods(rc: pd.DataFrame) -> list[dict[str, Any]]:
    """SC / VSC / RED periods from race-control messages (state machine over time-ordered messages)."""
    if rc.empty:
        return []
    msgs = rc.sort_values("date")
    open_: dict[str, dict[str, Any]] = {}
    periods: list[dict[str, Any]] = []

    def close(kind: str, t: pd.Timestamp, lap: float) -> None:
        p = open_.pop(kind, None)
        if p is not None:
            p["end_time"], p["end_lap"] = t, int(lap) if not pd.isna(lap) else p["start_lap"]
            periods.append(p)

    for _, m in msgs.iterrows():
        text = str(m.get("message", "")).upper()
        flag = str(m.get("flag", "") or "").upper()
        lap = m.get("lap_number", np.nan)
        t = m["date"]
        if flag == "CHEQUERED":  # nothing after the chequered flag is a race neutralisation
            break
        if "VIRTUAL SAFETY CAR DEPLOYED" in text:
            open_.setdefault("VSC", {"event_type": "VSC", "start_time": t, "start_lap": int(lap) if not pd.isna(lap) else 0})
        elif "VIRTUAL SAFETY CAR ENDING" in text:
            close("VSC", t, lap)
        elif "SAFETY CAR DEPLOYED" in text:
            open_.setdefault("SC", {"event_type": "SC", "start_time": t, "start_lap": int(lap) if not pd.isna(lap) else 0})
        elif "SAFETY CAR IN THIS LAP" in text and "SC" in open_:
            open_["SC"]["in_lap"] = int(lap) if not pd.isna(lap) else open_["SC"]["start_lap"]
        elif flag == "RED" or re.search(r"\bRED FLAG\b", text):
            if "SC" in open_:
                close("SC", t, lap)
            open_.setdefault("RED", {"event_type": "RED", "start_time": t, "start_lap": int(lap) if not pd.isna(lap) else 0})
        elif flag in ("GREEN", "CLEAR") or "TRACK CLEAR" in text:
            if str(m.get("scope", "")).lower() in ("track", "none", "nan", ""):
                if "SC" in open_ and "in_lap" in open_["SC"]:
                    close("SC", t, open_["SC"]["in_lap"])
                elif "SC" in open_ and "TRACK CLEAR" in text:
                    close("SC", t, lap)
                if "RED" in open_:
                    close("RED", t, lap)
    for kind, p in list(open_.items()):  # unterminated periods
        last = msgs.iloc[-1]
        close(kind, last["date"], p.get("in_lap", last.get("lap_number", p["start_lap"])))
    return sorted(periods, key=lambda p: p["start_time"])


def lap_track_status(lap_numbers: np.ndarray, periods: list[dict[str, Any]]) -> np.ndarray:
    code = {"SC": "4", "VSC": "6", "RED": "5"}
    out = np.array(["1"] * len(lap_numbers), dtype=object)
    for p in periods:
        for i, ln in enumerate(lap_numbers):
            if p["start_lap"] <= ln <= p["end_lap"]:
                prefix = "1" if ln == p["start_lap"] and out[i] == "1" else ""
                out[i] = (prefix + code[p["event_type"]]) if out[i] in ("1",) else out[i] + code[p["event_type"]]
    return out


# --------------------------------------------------------------------------- transforms
def running_positions(laps: pd.DataFrame) -> pd.Series:
    """Running position = rank of lap-completion time among the cars completing that lap (one race session).

    OpenF1 sometimes omits whole lap rows for some cars. Ranking only the cars present would compress the order
    (a P19 car shown as P9), so a lap whose completion times are missing for any car still running (a car with
    a later lap) gets no position (NaN) instead of a fabricated one."""
    pos = laps.groupby("lap_number")["lap_end_time_s"].rank(method="first")
    last = laps.groupby("driver_number")["lap_number"].max()
    have = laps.dropna(subset=["lap_end_time_s"]).groupby("lap_number")["driver_number"].nunique()
    laps_n = sorted(laps["lap_number"].unique())
    running = pd.Series({n: int((last >= n).sum()) for n in laps_n})
    incomplete = set(running.index[have.reindex(running.index).fillna(0) < running])
    return pos.where(~laps["lap_number"].isin(incomplete))


def repair_running_positions(wh: Any) -> dict[str, int]:
    """Re-derive stored lap positions with :func:`running_positions` (no download). Returns laps blanked."""
    laps = wh.read("laps")
    if laps.empty:
        return {"sessions": 0, "laps_without_position": 0}
    parts = []
    for _, g in laps.groupby(["race_id", "session_type"], sort=False):
        g = g.copy()
        g["position"] = running_positions(g)
        parts.append(g)
    out = pd.concat(parts).sort_index()
    wh.write("laps", out)
    return {"sessions": len(parts), "laps_without_position": int(out["position"].isna().sum())}


def transform_laps(laps: pd.DataFrame, stints: pd.DataFrame, pits: pd.DataFrame, rc: pd.DataFrame,
                   drivers: pd.DataFrame, rid: str, session_type: str) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    if laps.empty:
        return pd.DataFrame(), None
    df = laps.copy()
    df["date_start"] = pd.to_datetime(df["date_start"], utc=True, errors="coerce", format="ISO8601")
    df = df.sort_values(["driver_number", "lap_number"])
    nxt = df.groupby("driver_number")["date_start"].shift(-1)
    end = df["date_start"] + pd.to_timedelta(df["lap_duration"], unit="s")
    df["lap_end_utc"] = end.fillna(nxt)
    t0 = df.loc[df["lap_number"] == 1, "date_start"].min()
    if pd.isna(t0):
        t0 = df["date_start"].min()
    info = drivers.drop_duplicates("driver_number").set_index("driver_number") if not drivers.empty else pd.DataFrame()
    code = df["driver_number"].map(info["name_acronym"]) if "name_acronym" in info else df["driver_number"].astype(str)
    team = df["driver_number"].map(info["team_name"]) if "team_name" in info else None
    out = pd.DataFrame({
        "race_id": rid, "session_type": session_type, "driver_code": code.astype(str),
        "driver_number": df["driver_number"].astype(str), "team": team,
        "lap_number": df["lap_number"].astype(int), "lap_time_s": pd.to_numeric(df["lap_duration"], errors="coerce"),
        "sector1_s": pd.to_numeric(df.get("duration_sector_1"), errors="coerce"),
        "sector2_s": pd.to_numeric(df.get("duration_sector_2"), errors="coerce"),
        "sector3_s": pd.to_numeric(df.get("duration_sector_3"), errors="coerce"),
        "is_pit_out_lap": df["is_pit_out_lap"].fillna(False).astype(bool),
        "lap_start_utc": df["date_start"],
        "lap_start_time_s": (df["date_start"] - t0).dt.total_seconds(),
        "lap_end_time_s": (df["lap_end_utc"] - t0).dt.total_seconds(),
        "speed_trap": pd.to_numeric(df.get("st_speed"), errors="coerce"),
        "speed_i1": pd.to_numeric(df.get("i1_speed"), errors="coerce"),
        "speed_i2": pd.to_numeric(df.get("i2_speed"), errors="coerce"),
    })
    # tyres from stints
    out["compound"], out["tyre_life"], out["stint"], out["fresh_tyre"] = "UNKNOWN", np.nan, np.nan, pd.NA
    if not stints.empty:
        for s in stints.itertuples():
            m = (out["driver_number"] == str(s.driver_number)) & out["lap_number"].between(s.lap_start, s.lap_end)
            comp = str(s.compound).upper() if isinstance(s.compound, str) else "UNKNOWN"
            out.loc[m, "compound"] = comp if comp in ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET") else "UNKNOWN"
            age0 = s.tyre_age_at_start if not pd.isna(s.tyre_age_at_start) else 0
            out.loc[m, "tyre_life"] = age0 + (out.loc[m, "lap_number"] - s.lap_start) + 1
            out.loc[m, "stint"] = s.stint_number
            out.loc[m, "fresh_tyre"] = bool(age0 == 0)
    out["fresh_tyre"] = out["fresh_tyre"].astype("boolean")
    out["is_pit_in_lap"] = False
    if not pits.empty and "lap_number" in pits:
        keys = set(zip(pits["driver_number"].astype(str), pits["lap_number"].astype(int), strict=False))
        out["is_pit_in_lap"] = [(d, ln) in keys for d, ln in zip(out["driver_number"], out["lap_number"], strict=False)]
    out["position"] = running_positions(out)
    periods = neutral_periods(rc.assign(date=pd.to_datetime(rc["date"], utc=True, format="ISO8601"))) if not rc.empty else []
    out["track_status"] = lap_track_status(out["lap_number"].to_numpy(), periods)
    out["deleted"] = False
    if not rc.empty:
        for msg in rc["message"].astype(str):
            mm = _DELETED.search(msg)
            if mm:
                out.loc[(out["driver_number"] == mm.group(1)) & (out["lap_number"] == int(mm.group(2))), "deleted"] = True
    out["is_accurate"] = (out["lap_time_s"].notna() & (out["lap_number"] > 1) & ~out["is_pit_in_lap"]
                          & ~out["is_pit_out_lap"] & (out["track_status"] == "1"))
    out["is_personal_best"] = False
    return out.reset_index(drop=True), t0


def transform_weather(w: pd.DataFrame, rid: str, session_type: str, t0: pd.Timestamp) -> pd.DataFrame:
    if w.empty:
        return pd.DataFrame()
    d = pd.to_datetime(w["date"], utc=True, format="ISO8601")
    return pd.DataFrame({
        "race_id": rid, "session_type": session_type, "time_s": (d - t0).dt.total_seconds(),
        "air_temp": w["air_temperature"], "track_temp": w["track_temperature"], "humidity": w["humidity"],
        "pressure": w["pressure"], "rainfall": pd.to_numeric(w["rainfall"], errors="coerce").fillna(0) > 0,
        "wind_speed": w["wind_speed"], "wind_direction": w["wind_direction"],
    })


def transform_race_control(rc: pd.DataFrame, rid: str, session_type: str) -> pd.DataFrame:
    if rc.empty:
        return pd.DataFrame()
    g = lambda c: rc[c] if c in rc else pd.Series([None] * len(rc))  # noqa: E731
    return pd.DataFrame({
        "race_id": rid, "session_type": session_type, "time_utc": pd.to_datetime(g("date"), utc=True, format="ISO8601"),
        "lap": pd.to_numeric(g("lap_number"), errors="coerce"), "category": g("category").astype(str),
        "message": g("message").astype(str), "flag": g("flag").astype(str), "scope": g("scope").astype(str),
        "sector": pd.to_numeric(g("sector"), errors="coerce"), "racing_number": g("driver_number").astype(str),
    })


def events_frame(periods: list[dict[str, Any]], rid: str, t0: pd.Timestamp | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    ev = pd.DataFrame([{"race_id": rid, "event_type": p["event_type"], "start_lap": max(int(p["start_lap"]), 0),
                        "end_lap": max(int(p["end_lap"]), int(p["start_lap"]))} for p in periods])
    if not ev.empty:
        ev["duration_laps"] = (ev["end_lap"] - ev["start_lap"] + 1).astype(float)
    code = {"SC": "4", "VSC": "6", "RED": "5"}
    ts_rows = []
    for p in periods:
        if t0 is None:
            break
        ts_rows.append({"race_id": rid, "session_type": "R", "time_s": (p["start_time"] - t0).total_seconds(),
                        "status": code[p["event_type"]], "message": p["event_type"]})
        ts_rows.append({"race_id": rid, "session_type": "R", "time_s": (p["end_time"] - t0).total_seconds(),
                        "status": "1", "message": "AllClear"})
    return ev, pd.DataFrame(ts_rows)


# --------------------------------------------------------------------------- telemetry
def fetch_telemetry(client: CachedJsonClient, session_key: int, driver_number: str, start: pd.Timestamp,
                    end: pd.Timestamp) -> pd.DataFrame:
    """car_data + location for one driver and a time window, merged on nearest timestamp."""
    fmt = lambda t: t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]  # noqa: E731
    q = f"session_key={session_key}&driver_number={driver_number}&date>={fmt(start)}&date<{fmt(end)}"
    car = pd.DataFrame(client.get_json(f"car_data?{q}") or [])
    loc = pd.DataFrame(client.get_json(f"location?{q}") or [])
    if car.empty:
        return pd.DataFrame()
    car["date"] = pd.to_datetime(car["date"], utc=True, format="ISO8601")
    car = car.sort_values("date")
    if not loc.empty:
        loc["date"] = pd.to_datetime(loc["date"], utc=True, format="ISO8601")
        car = pd.merge_asof(car, loc.sort_values("date")[["date", "x", "y"]], on="date", direction="nearest",
                            tolerance=pd.Timedelta("500ms"))
    else:
        car["x"], car["y"] = np.nan, np.nan
    return car


def telemetry_for_laps(car: pd.DataFrame, laps: pd.DataFrame, code: str) -> pd.DataFrame:
    """Assign lap numbers using lap start times; compute per-lap time and integrated distance."""
    if car.empty:
        return car
    dl = laps.dropna(subset=["lap_start_utc"]).sort_values("lap_number")
    starts = dl["lap_start_utc"].astype("int64").to_numpy()
    ends = pd.to_datetime(dl["lap_start_utc"], utc=True, format="ISO8601") + pd.to_timedelta(dl["lap_time_s"].fillna(0), unit="s")
    t = car["date"].astype("int64").to_numpy()
    idx = np.searchsorted(starts, t, side="right") - 1
    valid = idx >= 0
    car = car[valid].copy()
    idx = idx[valid]
    car["lap_number"] = dl["lap_number"].to_numpy()[idx]
    car["lap_end_ns"] = ends.astype("int64").to_numpy()[idx]
    car = car[(car["date"].astype("int64") <= car["lap_end_ns"]) | (dl["lap_time_s"].isna().to_numpy()[idx])]
    frames = []
    for ln, g in car.groupby("lap_number"):
        start_ns = starts[list(dl["lap_number"]).index(ln)]
        g = g.dropna(subset=["speed"])
        if len(g) < 10:
            continue
        ts = (g["date"].astype("int64").to_numpy() - start_ns) / 1e9
        v = g["speed"].to_numpy(dtype=float) / 3.6
        dist = np.concatenate([[0.0], np.cumsum(np.diff(ts) * (v[1:] + v[:-1]) / 2)])
        frames.append(pd.DataFrame({
            "driver_code": code, "lap_number": int(ln), "time_s": ts.astype("float32"),
            "distance": dist.astype("float32"), "speed": g["speed"].astype("float32").to_numpy(),
            "throttle": g["throttle"].astype("float32").to_numpy(), "brake": (g["brake"].fillna(0).to_numpy() > 0),
            "gear": g["n_gear"].fillna(0).astype("int8").to_numpy(), "rpm": g["rpm"].astype("float32").to_numpy(),
            "drs": g["drs"].fillna(0).astype("int16").to_numpy(),
            "x": g["x"].astype("float32").to_numpy(), "y": g["y"].astype("float32").to_numpy(),
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def ingest_session_telemetry(session_key: int, rid: str, session_type: str, wh: Warehouse,
                             drivers: list[str] | None = None, laps_filter: dict[str, list[int]] | None = None,
                             say: Callable[[str], None] | None = None) -> int:
    """Download telemetry for a session (whole session per driver, or selected laps) into the warehouse."""
    say = say or log.info
    s = get_settings()
    client = CachedJsonClient(s.get("data.openf1.base_url"), get_paths().raw / "openf1_telemetry_tmp",
                              min_interval_s=float(s.get("data.openf1.min_interval_s", 2.2)))
    laps = wh.read("laps")
    laps = laps[(laps["race_id"] == rid) & (laps["session_type"] == session_type)]
    if laps.empty:
        return 0
    codes = drivers or sorted(laps["driver_code"].unique())
    existing = wh.read_telemetry(rid, session_type)
    frames = [existing] if not existing.empty else []
    for code in codes:
        dl = laps[laps["driver_code"] == code]
        if dl.empty:
            continue
        num = str(dl["driver_number"].iloc[0])
        wanted = (laps_filter or {}).get(code)
        sel = dl[dl["lap_number"].isin(wanted)] if wanted else dl
        if sel.empty:
            continue
        start = pd.to_datetime(sel["lap_start_utc"].min(), utc=True, format="ISO8601")
        last = sel.sort_values("lap_number").iloc[-1]
        last_dur = float(last["lap_time_s"]) if pd.notna(last["lap_time_s"]) else 200.0
        end = pd.to_datetime(last["lap_start_utc"], utc=True, format="ISO8601") + pd.Timedelta(seconds=last_dur + 2)
        try:
            car = fetch_telemetry(client, session_key, num, start, end)
        except Exception as exc:
            say(f"telemetry {rid} {code} failed: {exc}")
            continue
        tel = telemetry_for_laps(car, dl, code)
        if wanted and not tel.empty:
            tel = tel[tel["lap_number"].isin(wanted)]
        if not existing.empty and not tel.empty:
            frames[0] = frames[0][~((frames[0]["driver_code"] == code) & frames[0]["lap_number"].isin(tel["lap_number"].unique()))]
        frames.append(tel)
        say(f"telemetry {rid}:{session_type} {code}: {len(tel)} samples")
    frames = [f for f in frames if not f.empty]
    if not frames:
        return 0
    out = pd.concat(frames, ignore_index=True)
    wh.write_telemetry(rid, session_type, out)
    # cached raw telemetry JSON is large; it is converted to parquet so the raw cache can be dropped
    for p in client.cache_dir.glob("*.json"):
        p.unlink(missing_ok=True)
    return len(out)


# --------------------------------------------------------------------------- circuits (MultiViewer)
def ingest_circuit_info(circuit_key: int, year: int, circuit_id: str, wh: Warehouse) -> int:
    client = CachedJsonClient(MULTIVIEWER_URL, get_paths().http_cache / "multiviewer", min_interval_s=1.0)
    data = client.get_json(f"circuits/{circuit_key}/{year}")
    if not data or not isinstance(data, dict):
        return 0
    rot = float(data.get("rotation", 0) or 0)
    rows = []
    for kind, key in (("corner", "corners"), ("marshal_sector", "marshalSectors"), ("marshal_light", "marshalLights")):
        for c in data.get(key, []) or []:
            tp = c.get("trackPosition", {})
            rows.append({"circuit_key": circuit_id, "kind": kind, "number": int(c.get("number", 0)),
                         "letter": str(c.get("letter", "") or ""), "x": float(tp.get("x", np.nan)),
                         "y": float(tp.get("y", np.nan)), "distance": np.nan, "angle": float(c.get("angle", np.nan)),
                         "rotation": rot})
    if rows:
        wh.upsert("circuit_corners", pd.DataFrame(rows), ["circuit_key"])
    xs, ys = data.get("x") or [], data.get("y") or []
    if xs and ys:
        layout = pd.DataFrame({"circuit_key": circuit_id, "idx": np.arange(len(xs)), "x": xs, "y": ys, "rotation": rot})
        wh.upsert("circuit_layouts", layout, ["circuit_key"])
    return len(rows)


# --------------------------------------------------------------------------- orchestration
def ingest_openf1_session(api: OpenF1Client, s: pd.Series, rid: str, session_type: str, wh: Warehouse) -> dict[str, int]:
    key = int(s["session_key"])
    laps = api._get("laps", session_key=key)
    stints = api._get("stints", session_key=key)
    pits = api._get("pit", session_key=key)
    rc = api._get("race_control", session_key=key)
    weather = api._get("weather", session_key=key)
    drivers = api.drivers(key)
    lap_df, t0 = transform_laps(laps, stints, pits, rc, drivers, rid, session_type)
    keys = ["race_id", "session_type"]
    counts: dict[str, int] = {}
    if lap_df.empty:
        return counts
    lap_df["session_key"] = key
    wh.upsert("laps", lap_df, keys)
    counts["laps"] = len(lap_df)
    if not weather.empty and t0 is not None:
        wh.upsert("weather", transform_weather(weather, rid, session_type, t0), keys)
    if not rc.empty:
        rcf = transform_race_control(rc, rid, session_type)
        wh.upsert("race_control", rcf, keys)
        counts["race_control"] = len(rcf)
    if session_type == "R":
        periods = neutral_periods(rc.assign(date=pd.to_datetime(rc["date"], utc=True, format="ISO8601"))) if not rc.empty else []
        ev, ts = events_frame(periods, rid, t0)
        old = wh.read("race_events")
        old = old[old["race_id"] != rid] if not old.empty else old
        frames = [f for f in (old, ev) if not f.empty]
        wh.write("race_events", pd.concat(frames, ignore_index=True) if frames else
                 pd.DataFrame(columns=["race_id", "event_type", "start_lap", "end_lap", "duration_laps"]))
        if not ts.empty:
            wh.upsert("track_status", ts, keys)
        counts["race_events"] = len(ev)
    return counts


def ingest_openf1(seasons: list[int] | None = None, session_types: list[str] | None = None,
                  telemetry: bool = True, progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    settings = get_settings()
    paths = get_paths()
    wh = Warehouse(paths.dataset_dir("real"), "real")
    meta = MetadataStore(paths.metadata_db)
    say = progress or (lambda m: log.info(m))
    lo, hi = settings.get("data.openf1.seasons", [2023, 2026])
    seasons = seasons or list(range(int(lo), int(hi) + 1))
    session_types = session_types or settings.get("data.openf1.session_types", ["R"])
    api = OpenF1Client()
    races = wh.read("races")
    done = meta.ingested_items("openf1")
    summary: dict[str, Any] = {"ok": 0, "skipped": 0, "failed": []}
    circuits_done: set[str] = set(wh.read("circuit_corners")["circuit_key"].unique()) if wh.has("circuit_corners") else set()
    for year in seasons:
        for st in session_types:
            for s, rid in match_sessions(api, races, year, st):
                item = f"{rid}:{st}"
                has_res = bool(races.loc[races["race_id"] == rid, "has_results"].fillna(False).iloc[0])
                if st == "R" and not has_res:
                    continue  # future race
                if item in done:
                    summary["skipped"] += 1
                    continue
                try:
                    c = ingest_openf1_session(api, s, rid, st, wh)
                    if not c:
                        continue
                    meta.log_ingestion("openf1", item, "real", "ok", rows=c.get("laps", 0))
                    summary["ok"] += 1
                    say(f"OpenF1 {item}: {c}")
                    cid = str(races.loc[races["race_id"] == rid, "circuit_id"].iloc[0])
                    if cid not in circuits_done and "circuit_key" in s:
                        try:
                            ingest_circuit_info(int(s["circuit_key"]), year, cid, wh)
                            circuits_done.add(cid)
                        except Exception as exc:
                            log.warning("circuit info %s failed: %s", cid, exc)
                except Exception as exc:
                    meta.log_ingestion("openf1", item, "real", "failed", message=repr(exc))
                    summary["failed"].append(item)
                    say(f"OpenF1 {item} failed: {exc!r}")
    if telemetry:
        for spec in settings.get("data.openf1.telemetry_sessions", []) or []:
            rid = f"{int(spec['season'])}_{int(spec['round']):02d}"
            st = spec["session"]
            item = f"{rid}:{st}:tel"
            if item in done:
                continue
            try:
                matches = [m for m in match_sessions(api, races, int(spec["season"]), st) if m[1] == rid]
                if not matches:
                    continue
                s, _ = matches[0]
                if not ((wh.read("laps")["race_id"] == rid) & (wh.read("laps")["session_type"] == st)).any():
                    ingest_openf1_session(api, s, rid, st, wh)
                lap_filter = None
                if st == "R":  # race: keep telemetry volume modest - fastest + every 5th lap per driver
                    laps = wh.read("laps")
                    laps = laps[(laps["race_id"] == rid) & (laps["session_type"] == st)]
                    lap_filter = {}
                    for code, g in laps.groupby("driver_code"):
                        fl = g.loc[g["lap_time_s"].idxmin(), "lap_number"] if g["lap_time_s"].notna().any() else None
                        sel = set(g["lap_number"][g["lap_number"] % 5 == 0]) | ({int(fl)} if fl is not None else set())
                        lap_filter[code] = sorted(int(x) for x in sel)
                n = ingest_session_telemetry(int(s["session_key"]), rid, st, wh, laps_filter=lap_filter, say=say)
                meta.log_ingestion("openf1", item, "real", "ok", rows=n)
            except Exception as exc:
                meta.log_ingestion("openf1", item, "real", "failed", message=repr(exc))
                say(f"telemetry {item} failed: {exc!r}")
    return summary
