"""Parquet-backed analytical warehouse with DuckDB SQL access.

Layout::

    data/processed/<dataset>/<table>.parquet
    data/processed/<dataset>/telemetry/<race_id>_<session>.parquet

``dataset`` is ``real`` or ``synthetic``; the two are never mixed.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from apex.data.validation.schemas import SCHEMAS
from apex.data.validation.validators import ValidationReport, coerce_to_schema, validate_table
from apex.utils.logging import get_logger

log = get_logger(__name__)


class Warehouse:
    def __init__(self, dataset_dir: Path, dataset: str) -> None:
        self.dir = dataset_dir
        self.dataset = dataset
        self.dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, tuple[float, pd.DataFrame]] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ paths
    def table_path(self, table: str) -> Path:
        return self.dir / f"{table}.parquet"

    @property
    def telemetry_dir(self) -> Path:
        p = self.dir / "telemetry"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def has(self, table: str) -> bool:
        return self.table_path(table).exists()

    def tables(self) -> list[str]:
        return sorted(p.stem for p in self.dir.glob("*.parquet"))

    # ------------------------------------------------------------------ write
    def write(self, table: str, df: pd.DataFrame, validate: bool = True) -> ValidationReport | None:
        report = None
        if table in SCHEMAS:
            df = coerce_to_schema(df, SCHEMAS[table])
            if validate:
                report = validate_table(df, table)
                if not report.ok:
                    raise ValueError(f"validation failed for {table}: {report.errors}")
                for w in report.warnings:
                    log.debug("%s: %s", table, w)
        path = self.table_path(table)
        tmp = path.with_suffix(".tmp.parquet")
        df.to_parquet(tmp, index=False)
        tmp.replace(path)
        with self._lock:
            self._cache.pop(table, None)
        log.info("[%s] wrote %s (%d rows)", self.dataset, table, len(df))
        return report

    def upsert(self, table: str, df: pd.DataFrame, keys: list[str]) -> ValidationReport | None:
        """Append rows, replacing existing rows that share ``keys`` values (e.g. race_id)."""
        if self.has(table):
            existing = self.read(table)
            if not existing.empty and not df.empty:
                key_vals = df[keys].drop_duplicates()
                merged = existing.merge(key_vals, on=keys, how="left", indicator=True)
                existing = existing[(merged["_merge"] == "left_only").to_numpy()]
            frames = [f for f in (existing, df) if not f.empty]
            df = pd.concat(frames, ignore_index=True) if frames else df
        return self.write(table, df)

    # ------------------------------------------------------------------- read
    def read(self, table: str, columns: list[str] | None = None) -> pd.DataFrame:
        path = self.table_path(table)
        if not path.exists():
            return pd.DataFrame(columns=SCHEMAS[table].column_names if table in SCHEMAS else [])
        mtime = path.stat().st_mtime
        with self._lock:
            hit = self._cache.get(table)
            if hit is None or hit[0] != mtime:
                hit = (mtime, pd.read_parquet(path))
                self._cache[table] = hit
        df = hit[1]
        return df[columns].copy() if columns else df.copy()

    def modified_at(self, table: str) -> datetime | None:
        path = self.table_path(table)
        if not path.exists():
            return None
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)

    # ------------------------------------------------------------------ query
    def connect(self) -> duckdb.DuckDBPyConnection:
        """In-memory DuckDB connection with one view per Parquet table."""
        con = duckdb.connect(database=":memory:")
        for table in self.tables():
            path = self.table_path(table).as_posix()
            con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{path}')")
        return con

    def sql(self, query: str, params: list[object] | None = None) -> pd.DataFrame:
        con = self.connect()
        try:
            return con.execute(query, params or []).df()
        finally:
            con.close()

    # -------------------------------------------------------------- telemetry
    def telemetry_path(self, race_id: str, session: str) -> Path:
        return self.telemetry_dir / f"{race_id}_{session}.parquet"

    def telemetry_sessions(self) -> list[tuple[str, str]]:
        out = []
        for p in sorted(self.telemetry_dir.glob("*.parquet")):
            race_id, _, session = p.stem.rpartition("_")
            out.append((race_id, session))
        return out

    def write_telemetry(self, race_id: str, session: str, df: pd.DataFrame) -> Path:
        path = self.telemetry_path(race_id, session)
        df.to_parquet(path, index=False)
        return path

    def read_telemetry(self, race_id: str, session: str, drivers: list[str] | None = None,
                       laps: list[int] | None = None) -> pd.DataFrame:
        path = self.telemetry_path(race_id, session)
        if not path.exists():
            return pd.DataFrame()
        filters = []
        if drivers:
            filters.append(("driver_code", "in", list(drivers)))
        if laps:
            filters.append(("lap_number", "in", [int(x) for x in laps]))
        return pd.read_parquet(path, filters=filters or None)
