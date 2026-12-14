"""Jolpica-F1 (Ergast-compatible) ingestion: schedule, results, sprint, qualifying, pit stops.

API docs: https://github.com/jolpica/jolpica-f1 . Published unauthenticated limits are 4 req/s burst and
500 req/hour; the client throttles to ``data.jolpica.min_interval_s`` and caches every response on disk.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from datetime import date
from typing import Any

import pandas as pd

from apex.config import get_settings
from apex.data.processing.status import categorise_status, is_dnf
from apex.data.processing.timeparse import laptime_to_seconds
from apex.data.storage import MetadataStore, Warehouse
from apex.utils.http import CachedJsonClient
from apex.utils.logging import get_logger
from apex.utils.paths import get_paths

log = get_logger(__name__)
PAGE = 100
CURRENT_SEASON_MAX_AGE_S = 6 * 3600  # re-fetch current-season pages after 6 h


def race_id(season: int | str, rnd: int | str) -> str:
    return f"{int(season)}_{int(rnd):02d}"


class JolpicaClient:
    def __init__(self, client: CachedJsonClient | None = None) -> None:
        s = get_settings()
        self.client = client or CachedJsonClient(
            s.get("data.jolpica.base_url"),
            get_paths().http_cache / "jolpica",
            min_interval_s=float(s.get("data.jolpica.min_interval_s", 1.2)),
            timeout_s=float(s.get("data.jolpica.timeout_s", 30)),
        )

    def _max_age(self, season: int) -> float | None:
        return CURRENT_SEASON_MAX_AGE_S if season >= date.today().year else None

    def _paged_races(self, path: str, season: int) -> list[dict[str, Any]]:
        """Fetch all pages of a ``RaceTable`` endpoint and merge race fragments split across pages."""
        races: dict[str, dict[str, Any]] = {}
        offset, total = 0, None
        while total is None or offset < total:
            payload = self.client.get_json(path, {"limit": PAGE, "offset": offset}, max_age_s=self._max_age(season))
            if not payload:
                break
            mr = payload["MRData"]
            total = int(mr.get("total", 0))
            for race in mr.get("RaceTable", {}).get("Races", []):
                key = race["round"]
                if key not in races:
                    races[key] = race
                else:
                    for list_key in ("Results", "QualifyingResults", "SprintResults", "PitStops"):
                        if list_key in race:
                            races[key].setdefault(list_key, []).extend(race[list_key])
            offset += PAGE
            if total == 0:
                break
        return [races[k] for k in sorted(races, key=int)]

    # --------------------------------------------------------------- schedule
    def schedule(self, season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        payload = self.client.get_json(f"{season}/races.json", {"limit": PAGE}, max_age_s=self._max_age(season))
        races, circuits = [], {}
        for r in payload["MRData"]["RaceTable"]["Races"]:
            c = r["Circuit"]
            circuits[c["circuitId"]] = {
                "circuit_id": c["circuitId"], "circuit_name": c["circuitName"],
                "locality": c["Location"].get("locality"), "country": c["Location"].get("country"),
                "lat": float(c["Location"]["lat"]), "lon": float(c["Location"]["long"]), "url": c.get("url"),
            }
            races.append({
                "race_id": race_id(season, r["round"]), "season": int(season), "round": int(r["round"]),
                "race_name": r["raceName"], "circuit_id": c["circuitId"],
                "date": pd.Timestamp(r["date"] + "T" + r.get("time", "12:00:00Z").replace("Z", ""), tz="UTC"),
                "has_sprint": "Sprint" in r,
                "qualifying_date": pd.Timestamp(r["Qualifying"]["date"], tz="UTC") if "Qualifying" in r else pd.NaT,
            })
        return pd.DataFrame(races), pd.DataFrame(list(circuits.values()))

    # ---------------------------------------------------------------- results
    def results(self, season: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        rows, drivers, constructors = [], {}, {}
        for race in self._paged_races(f"{season}/results.json", season):
            rid = race_id(season, race["round"])
            for res in race.get("Results", []):
                d, c = res["Driver"], res["Constructor"]
                drivers[d["driverId"]] = _driver_row(d)
                constructors[c["constructorId"]] = {"constructor_id": c["constructorId"], "name": c["name"],
                                                    "nationality": c.get("nationality"), "url": c.get("url")}
                cat = categorise_status(res.get("status"), res.get("positionText"))
                fl = res.get("FastestLap", {})
                rows.append({
                    "race_id": rid, "season": int(season), "round": int(race["round"]),
                    "driver_id": d["driverId"], "driver_code": d.get("code"),
                    "constructor_id": c["constructorId"], "number": _num(res.get("number")),
                    "grid": int(res.get("grid", 0) or 0),
                    "position": _num(res.get("position")) if res.get("positionText", "").isdigit() else math.nan,
                    "position_text": res.get("positionText"), "position_order": int(res["position"]),
                    "points": float(res.get("points", 0)), "laps": int(res.get("laps", 0) or 0),
                    "status": res.get("status"), "status_category": cat,
                    "is_dnf": is_dnf(cat, res.get("positionText")),
                    "race_time_s": float(res["Time"]["millis"]) / 1000 if "Time" in res and "millis" in res["Time"] else math.nan,
                    "fastest_lap_rank": _num(fl.get("rank")), "fastest_lap_number": _num(fl.get("lap")),
                    "fastest_lap_time_s": laptime_to_seconds(fl.get("Time", {}).get("time")),
                })
        return pd.DataFrame(rows), pd.DataFrame(list(drivers.values())), pd.DataFrame(list(constructors.values()))

    def sprint_results(self, season: int) -> pd.DataFrame:
        rows = []
        for race in self._paged_races(f"{season}/sprint.json", season):
            rid = race_id(season, race["round"])
            for res in race.get("SprintResults", []):
                cat = categorise_status(res.get("status"), res.get("positionText"))
                rows.append({
                    "race_id": rid, "season": int(season), "round": int(race["round"]),
                    "driver_id": res["Driver"]["driverId"], "constructor_id": res["Constructor"]["constructorId"],
                    "grid": int(res.get("grid", 0) or 0), "position_order": int(res["position"]),
                    "points": float(res.get("points", 0)), "status_category": cat,
                })
        return pd.DataFrame(rows)

    def qualifying(self, season: int) -> pd.DataFrame:
        rows = []
        for race in self._paged_races(f"{season}/qualifying.json", season):
            rid = race_id(season, race["round"])
            for q in race.get("QualifyingResults", []):
                times = [laptime_to_seconds(q.get(k)) for k in ("Q1", "Q2", "Q3")]
                valid = [t for t in times if not math.isnan(t)]
                rows.append({
                    "race_id": rid, "season": int(season), "round": int(race["round"]),
                    "driver_id": q["Driver"]["driverId"], "constructor_id": q["Constructor"]["constructorId"],
                    "position": int(q["position"]), "q1_s": times[0], "q2_s": times[1], "q3_s": times[2],
                    "best_s": min(valid) if valid else math.nan,
                })
        return pd.DataFrame(rows)

    def pit_stops(self, season: int, rnd: int) -> pd.DataFrame:
        rows = []
        offset, total = 0, None
        while total is None or offset < total:
            payload = self.client.get_json(f"{season}/{rnd}/pitstops.json", {"limit": PAGE, "offset": offset},
                                           max_age_s=self._max_age(season))
            if not payload:
                break
            mr = payload["MRData"]
            total = int(mr.get("total", 0))
            for race in mr["RaceTable"]["Races"]:
                for p in race.get("PitStops", []):
                    rows.append({"race_id": race_id(season, rnd), "driver_id": p["driverId"], "stop": int(p["stop"]),
                                 "lap": int(p["lap"]), "duration_s": laptime_to_seconds(p.get("duration"))})
            offset += PAGE
            if total == 0:
                break
        return pd.DataFrame(rows)


def final_standings(api: JolpicaClient, season: int, kind: str = "driver") -> pd.DataFrame:
    """Official championship standings after the last completed round (driver or constructor)."""
    path = f"{season}/{'driverStandings' if kind == 'driver' else 'constructorStandings'}.json"
    rows: list[dict[str, Any]] = []
    offset, total = 0, None
    while total is None or offset < total:
        payload = api.client.get_json(path, {"limit": PAGE, "offset": offset}, max_age_s=api._max_age(season))
        if not payload:
            break
        mr = payload["MRData"]
        total = int(mr.get("total", 0))
        for lst in mr.get("StandingsTable", {}).get("StandingsLists", []):
            rnd = int(lst.get("round", 0) or 0)
            for s in lst.get("DriverStandings" if kind == "driver" else "ConstructorStandings", []):
                pos = s.get("position") or s.get("positionText")
                base = {"season": int(season), "round": rnd, "position": _num(pos), "points": _num(s.get("points")),
                        "wins": _num(s.get("wins"))}
                if kind == "driver":
                    cons = [c["constructorId"] for c in s.get("Constructors", [])]
                    rows.append({**base, "driver_id": s["Driver"]["driverId"], "constructor_ids": ",".join(cons)})
                else:
                    rows.append({**base, "constructor_id": s["Constructor"]["constructorId"]})
        offset += PAGE
        if total == 0:
            break
    return pd.DataFrame(rows)


def circuit_history(api: JolpicaClient, circuit_id: str) -> dict[str, Any]:
    """All-time Grand Prix count and first season at a circuit (from the full Jolpica race list)."""
    payload = api.client.get_json(f"circuits/{circuit_id}/races.json", {"limit": 1}, max_age_s=7 * 24 * 3600)
    if not payload:
        return {}
    mr = payload["MRData"]
    races = mr.get("RaceTable", {}).get("Races", [])
    return {"circuit_id": circuit_id, "gp_count_all_time": int(mr.get("total", 0)),
            "first_season": int(races[0]["season"]) if races else None,
            "first_race_name": races[0]["raceName"] if races else None}


def ingest_jolpica_history(first_season: int = 1950, last_season: int = 2013,
                           standings_range: tuple[int, int] | None = None,
                           progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Extend the real warehouse back to 1950 (results/qualifying), add official final standings for every
    season and all-time circuit history. Resumable: completed items are skipped via the ingestion log."""
    paths = get_paths()
    wh = Warehouse(paths.dataset_dir("real"), "real")
    meta = MetadataStore(paths.metadata_db)
    say = progress or (lambda m: log.info(m))
    done = meta.ingested_items("jolpica")
    todo = [s for s in range(first_season, last_season + 1) if f"season:{s}" not in done]
    if todo:
        ingest_jolpica(seasons=todo, pitstop_seasons=[-1], progress=say)
    api = JolpicaClient()
    lo, hi = standings_range or (first_season, int(get_settings().get("data.jolpica.seasons", [2014, 2026])[1]))
    drv, con, failed = [], [], []
    for season in range(lo, hi + 1):
        for attempt in range(3):  # rate limits (HTTP 429) can outlast the client's own retries
            try:
                d = final_standings(api, season, "driver")
                k = final_standings(api, season, "constructor") if season >= 1958 else pd.DataFrame()  # WCC from 1958
                if d.empty:
                    raise RuntimeError("empty standings response")
                drv.append(d)
                con.append(k)
                break
            except Exception as exc:
                if attempt == 2:
                    failed.append(season)
                    meta.log_ingestion("jolpica", f"standings:{season}", "real", "failed", message=str(exc))
                    log.warning("standings %s failed: %s", season, exc)
                else:
                    time.sleep(20 * (attempt + 1))
    drv_df = pd.concat([d for d in drv if not d.empty], ignore_index=True) if drv else pd.DataFrame()
    con_df = pd.concat([c for c in con if not c.empty], ignore_index=True) if con else pd.DataFrame()
    for table, new in (("driver_standings", drv_df), ("constructor_standings", con_df)):
        if new.empty:
            continue
        old = wh.read(table) if wh.has(table) else pd.DataFrame()
        if not old.empty:  # merge by season: a partial re-run must not drop other seasons
            new = pd.concat([old[~old["season"].isin(set(new["season"]))], new], ignore_index=True)
        wh.write(table, new.sort_values(["season", "position"]).reset_index(drop=True), validate=False)
    hist = []
    for cid in wh.read("circuits")["circuit_id"]:
        try:
            h = circuit_history(api, str(cid))
            if h:
                hist.append(h)
        except Exception as exc:
            log.warning("circuit history %s: %s", cid, exc)
    if hist:
        wh.write("circuit_history", pd.DataFrame(hist), validate=False)
    meta.log_ingestion("jolpica", f"history:{first_season}-{last_season}", "real", "ok", rows=len(drv_df))
    out = {"seasons_ingested": len(todo), "driver_standings": len(drv_df), "constructor_standings": len(con_df),
           "circuits": len(hist), "standings_failed_seasons": failed}
    say(f"Jolpica history done: {out}")
    return out


def _num(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _driver_row(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "driver_id": d["driverId"], "code": d.get("code"), "permanent_number": _num(d.get("permanentNumber")),
        "given_name": d.get("givenName"), "family_name": d.get("familyName"),
        "full_name": f"{d.get('givenName', '')} {d.get('familyName', '')}".strip(),
        "nationality": d.get("nationality"),
        "dob": pd.Timestamp(d["dateOfBirth"], tz="UTC") if d.get("dateOfBirth") else pd.NaT,
        "url": d.get("url"),
    }


def _merge_dim(wh: Warehouse, table: str, new: pd.DataFrame, key: str) -> None:
    if new.empty:
        return
    old = wh.read(table)
    merged = pd.concat([old, new], ignore_index=True) if not old.empty else new
    merged = merged.drop_duplicates(key, keep="last")
    wh.write(table, merged)


def ingest_jolpica(seasons: list[int] | None = None, pitstop_seasons: list[int] | None = None,
                   progress: Callable[[str], None] | None = None) -> dict[str, int]:
    """Download and store schedule/results/qualifying/sprint/pit-stop data into the *real* warehouse."""
    settings = get_settings()
    paths = get_paths()
    wh = Warehouse(paths.dataset_dir("real"), "real")
    meta = MetadataStore(paths.metadata_db)
    lo, hi = settings.get("data.jolpica.seasons", [2014, 2026])
    seasons = seasons or list(range(int(lo), int(hi) + 1))
    plo, phi = settings.get("data.jolpica.pitstop_seasons", [2019, 2026])
    pit_seasons = set(pitstop_seasons or range(int(plo), int(phi) + 1))
    api = JolpicaClient()
    counts: dict[str, int] = {}
    say = progress or (lambda m: log.info(m))

    for season in seasons:
        try:
            races, circuits = api.schedule(season)
            res, drivers, constructors = api.results(season)
            quali = api.qualifying(season)
            sprint = api.sprint_results(season) if season >= 2021 else pd.DataFrame()
        except Exception as exc:  # keep going with other seasons
            meta.log_ingestion("jolpica", f"season:{season}", "real", "failed", message=str(exc))
            say(f"Jolpica season {season} failed: {exc}")
            continue
        if not res.empty:
            races["has_results"] = races["race_id"].isin(set(res["race_id"]))
        else:
            races["has_results"] = False
        _merge_dim(wh, "circuits", circuits, "circuit_id")
        _merge_dim(wh, "drivers", drivers, "driver_id")
        _merge_dim(wh, "constructors", constructors, "constructor_id")
        wh.upsert("races", races, ["season"])
        if not res.empty:
            wh.upsert("results", res, ["season"])
        if not quali.empty:
            wh.upsert("qualifying", quali, ["season"])
        if not sprint.empty:
            wh.upsert("sprint_results", sprint, ["season"])
        counts[f"results_{season}"] = len(res)
        meta.log_ingestion("jolpica", f"season:{season}", "real", "ok", rows=len(res))
        say(f"Jolpica {season}: {len(races)} races, {len(res)} results, {len(quali)} quali, {len(sprint)} sprint")

        if season in pit_seasons:
            done_rounds = races.loc[races["has_results"], "round"].tolist()
            frames = []
            for rnd in done_rounds:
                try:
                    frames.append(api.pit_stops(season, int(rnd)))
                except Exception as exc:
                    meta.log_ingestion("jolpica", f"pitstops:{season}:{rnd}", "real", "failed", message=str(exc))
            frames = [f for f in frames if not f.empty]
            if frames:
                pits = pd.concat(frames, ignore_index=True)
                pits["season"] = season
                wh.upsert("pit_stops", pits, ["season"])
                counts[f"pit_stops_{season}"] = len(pits)
                say(f"Jolpica {season}: {len(pits)} pit stops")
    say(f"Jolpica done: {api.client.network_calls} network calls, {api.client.cache_hits} cache hits")
    return counts
