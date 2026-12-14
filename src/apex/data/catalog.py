"""Unified data access layer.

All analytics, models and dashboard pages read data through :class:`DataCatalog`, which binds to exactly
one dataset (``real`` or ``synthetic``). The active dataset is resolved from (1) a runtime override saved
by the Settings page, then (2) ``data.mode`` in the configuration.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from apex.config import get_settings
from apex.data.storage import MetadataStore, Warehouse
from apex.data.validation.schemas import SCHEMAS
from apex.data.validation.validators import validate_table
from apex.utils.paths import DATASETS, get_paths

STATE_FILE = "app_state.json"


# ------------------------------------------------------------------ mode handling
def _state_path() -> Path:
    return get_paths().root / STATE_FILE


def read_app_state() -> dict[str, Any]:
    p = _state_path()
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def write_app_state(**updates: Any) -> dict[str, Any]:
    state = read_app_state()
    state.update(updates)
    _state_path().write_text(json.dumps(state, indent=2), encoding="utf-8")
    get_catalog.cache_clear()
    return state


def dataset_available(dataset: str) -> bool:
    wh = Warehouse(get_paths().dataset_dir(dataset), dataset)
    return wh.has("results") and wh.has("races")


def resolve_dataset(mode: str | None = None) -> str:
    mode = (mode or read_app_state().get("mode") or get_settings().data_mode).lower()
    if mode in ("real",):
        return "real"
    if mode in ("demo", "synthetic"):
        return "synthetic"
    return "real" if dataset_available("real") else "synthetic"


# ------------------------------------------------------------------ catalog
class DataCatalog:
    def __init__(self, dataset: str) -> None:
        if dataset not in DATASETS:
            raise ValueError(dataset)
        self.dataset = dataset
        self.paths = get_paths()
        self.wh = Warehouse(self.paths.dataset_dir(dataset), dataset)
        self._memo: dict[str, tuple[tuple[float, ...], pd.DataFrame]] = {}

    def _cached(self, key: str, tables: tuple[str, ...], build: Any) -> pd.DataFrame:
        """Memoise an enriched frame on the modification times of its source tables (returns a copy)."""
        stamp = tuple(self.wh.table_path(t).stat().st_mtime if self.wh.has(t) else 0.0 for t in tables)
        hit = self._memo.get(key)
        if hit is None or hit[0] != stamp:
            hit = (stamp, build())
            self._memo[key] = hit
        return hit[1].copy()

    @property
    def is_synthetic(self) -> bool:
        return self.dataset == "synthetic"

    @property
    def label(self) -> str:
        return "SYNTHETIC DEMO DATA" if self.is_synthetic else "REAL DATA"

    def available(self) -> bool:
        return self.wh.has("results") and self.wh.has("races")

    # -------------------------------------------------------------- raw tables
    def table(self, name: str) -> pd.DataFrame:
        return self.wh.read(name)

    def races(self) -> pd.DataFrame:
        return self._cached("races", ("races", "circuits"), self._races)

    def _races(self) -> pd.DataFrame:
        df = self.wh.read("races")
        if df.empty:
            return df
        circuits = self.wh.read("circuits")
        if not circuits.empty:
            df = df.merge(circuits[["circuit_id", "circuit_name", "locality", "country"]], on="circuit_id", how="left")
        return df.sort_values(["season", "round"]).reset_index(drop=True)

    def results(self) -> pd.DataFrame:
        """Race results enriched with race, driver and constructor attributes."""
        return self._cached("results", ("results", "races", "circuits", "drivers", "constructors"), self._results)

    def _results(self) -> pd.DataFrame:
        res = self.wh.read("results")
        if res.empty:
            return res
        races = self.races()[["race_id", "race_name", "circuit_id", "date"]]
        drivers = self.wh.read("drivers")[["driver_id", "full_name", "code", "nationality"]]
        cons = self.wh.read("constructors")[["constructor_id", "name"]].rename(columns={"name": "constructor_name"})
        out = (res.merge(races, on="race_id", how="left")
               .merge(drivers.rename(columns={"code": "driver_code_dim"}), on="driver_id", how="left")
               .merge(cons, on="constructor_id", how="left"))
        out["driver_code"] = out["driver_code"].fillna(out["driver_code_dim"])
        out = out.drop(columns=["driver_code_dim"])
        return out.sort_values(["season", "round", "position_order"]).reset_index(drop=True)

    def qualifying(self) -> pd.DataFrame:
        return self._cached("qualifying", ("qualifying", "races", "circuits", "drivers", "constructors"), self._qualifying)

    def _qualifying(self) -> pd.DataFrame:
        q = self.wh.read("qualifying")
        if q.empty:
            return q
        drivers = self.wh.read("drivers")[["driver_id", "full_name", "code"]]
        cons = self.wh.read("constructors")[["constructor_id", "name"]].rename(columns={"name": "constructor_name"})
        races = self.races()[["race_id", "race_name", "circuit_id", "date"]]
        return (q.merge(races, on="race_id", how="left").merge(drivers, on="driver_id", how="left")
                .merge(cons, on="constructor_id", how="left").sort_values(["season", "round", "position"])
                .reset_index(drop=True))

    def sprint_results(self) -> pd.DataFrame:
        return self.wh.read("sprint_results")

    def pit_stops(self) -> pd.DataFrame:
        return self.wh.read("pit_stops")

    def laps(self, race_id: str | None = None, session_type: str = "R") -> pd.DataFrame:
        df = self.wh.read("laps")
        if df.empty:
            return df
        df = df[df["session_type"] == session_type]
        if race_id:
            df = df[df["race_id"] == race_id]
        return df.reset_index(drop=True)

    def weather(self, race_id: str | None = None, session_type: str = "R") -> pd.DataFrame:
        df = self.wh.read("weather")
        if df.empty:
            return df
        df = df[df["session_type"] == session_type]
        return df[df["race_id"] == race_id].reset_index(drop=True) if race_id else df

    def race_control(self, race_id: str | None = None, session_type: str = "R") -> pd.DataFrame:
        df = self.wh.read("race_control")
        if df.empty:
            return df
        df = df[df["session_type"] == session_type]
        return df[df["race_id"] == race_id].reset_index(drop=True) if race_id else df

    def race_events(self) -> pd.DataFrame:
        return self.wh.read("race_events")

    def radio(self) -> pd.DataFrame:
        return self.wh.read("radio")

    def circuits(self) -> pd.DataFrame:
        return self.wh.read("circuits")

    def drivers(self) -> pd.DataFrame:
        return self.wh.read("drivers")

    def constructors(self) -> pd.DataFrame:
        return self.wh.read("constructors")

    def circuit_corners(self, circuit_id: str | None = None, kind: str = "corner") -> pd.DataFrame:
        df = self.wh.read("circuit_corners")
        if df.empty:
            return df
        df = df[df["kind"] == kind]
        return df[df["circuit_key"] == circuit_id].reset_index(drop=True) if circuit_id else df

    def telemetry_sessions(self) -> list[tuple[str, str]]:
        return self.wh.telemetry_sessions()

    def telemetry(self, race_id: str, session: str, drivers: list[str] | None = None,
                  laps: list[int] | None = None) -> pd.DataFrame:
        return self.wh.read_telemetry(race_id, session, drivers, laps)

    # -------------------------------------------------------------- helpers
    def seasons(self) -> list[int]:
        r = self.wh.read("races")
        return sorted(int(s) for s in r["season"].unique()) if not r.empty else []

    def completed_races(self, season: int | None = None) -> pd.DataFrame:
        r = self.races()
        if r.empty:
            return r
        r = r[r["has_results"].fillna(False).astype(bool)]
        if season is not None:
            r = r[r["season"] == season]
        return r.reset_index(drop=True)

    def lap_race_ids(self) -> list[str]:
        def build() -> pd.DataFrame:
            laps = self.wh.read("laps")
            ids = sorted(laps.loc[laps["session_type"] == "R", "race_id"].unique()) if not laps.empty else []
            return pd.DataFrame({"race_id": ids})

        return list(self._cached("lap_race_ids", ("laps",), build)["race_id"])

    def race_label(self, race_id: str) -> str:
        r = self.races()
        hit = r[r["race_id"] == race_id]
        if hit.empty:
            return race_id
        row = hit.iloc[0]
        return f"{int(row['season'])} R{int(row['round']):02d} · {row['race_name']}"

    def race_options(self, with_laps_only: bool = False, completed_only: bool = True) -> list[dict[str, str]]:
        r = self.completed_races() if completed_only else self.races()
        if r.empty:
            return []
        if with_laps_only:
            r = r[r["race_id"].isin(self.lap_race_ids())]
        r = r.sort_values(["season", "round"], ascending=False)
        return [{"label": f"{int(x.season)} · R{int(x.round):02d} · {x.race_name}", "value": x.race_id}
                for x in r.itertuples()]

    def next_race(self) -> pd.Series | None:
        """First scheduled race without results (if the schedule contains one)."""
        r = self.races()
        if r.empty:
            return None
        pending = r[~r["has_results"].fillna(False).astype(bool)]
        if pending.empty:
            return None
        return pending.sort_values("date").iloc[0]

    def freshness(self) -> dict[str, Any]:
        res = self.wh.read("results")
        races = self.wh.read("races")
        latest = None
        if not res.empty and not races.empty:
            done = races[races["race_id"].isin(res["race_id"].unique())]
            if not done.empty:
                latest = done.sort_values("date").iloc[-1]
        return {
            "latest_race_id": latest["race_id"] if latest is not None else None,
            "latest_race_name": latest["race_name"] if latest is not None else None,
            "latest_race_date": latest["date"] if latest is not None else None,
            "results_updated_at": self.wh.modified_at("results"),
            "laps_updated_at": self.wh.modified_at("laps"),
        }


@lru_cache(maxsize=4)
def _catalog_for(dataset: str, root: str) -> DataCatalog:
    return DataCatalog(dataset)


def get_catalog(dataset: str | None = None) -> DataCatalog:
    ds = dataset if dataset in DATASETS else resolve_dataset(dataset)
    return _catalog_for(ds, str(get_paths().root))


get_catalog.cache_clear = _catalog_for.cache_clear  # type: ignore[attr-defined]


# ------------------------------------------------------------------ status / validation
def data_status() -> dict[str, Any]:
    paths = get_paths()
    out: dict[str, Any] = {"active_dataset": resolve_dataset(), "configured_mode": get_settings().data_mode,
                           "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "datasets": {}}
    for ds in DATASETS:
        wh = Warehouse(paths.dataset_dir(ds), ds)
        tables = {}
        for t in wh.tables():
            try:
                n = len(wh.read(t))
            except Exception:
                n = -1
            tables[t] = {"rows": n, "updated_at": wh.modified_at(t)}
        cat = DataCatalog(ds)
        out["datasets"][ds] = {
            "available": cat.available(), "tables": tables,
            "telemetry_sessions": [f"{r}_{s}" for r, s in wh.telemetry_sessions()],
            "seasons": cat.seasons(), "freshness": cat.freshness() if cat.available() else {},
        }
    out["ingestion"] = MetadataStore(paths.metadata_db).ingestion_summary()
    return out


def validate_all() -> dict[str, list[dict[str, Any]]]:
    paths = get_paths()
    reports: dict[str, list[dict[str, Any]]] = {}
    for ds in DATASETS:
        wh = Warehouse(paths.dataset_dir(ds), ds)
        reports[ds] = [validate_table(wh.read(t), t).as_dict() for t in wh.tables() if t in SCHEMAS]
    return reports
