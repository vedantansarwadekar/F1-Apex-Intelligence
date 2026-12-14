"""SQLite application metadata: ingestion log, experiment tracking and background jobs."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS ingestion_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    item TEXT NOT NULL,
    dataset TEXT NOT NULL,
    status TEXT NOT NULL,
    rows INTEGER,
    message TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_ingestion_item ON ingestion_log(source, item);

CREATE TABLE IF NOT EXISTS experiment_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    dataset TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    params TEXT,
    metrics TEXT,
    artifact_dir TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    message TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MetadataStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as con:
            con.executescript(SCHEMA)

    @contextmanager
    def _conn(self):  # type: ignore[no-untyped-def]
        con = sqlite3.connect(self.path, timeout=30)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()

    # ----------------------------------------------------------- ingestion log
    def log_ingestion(self, source: str, item: str, dataset: str, status: str,
                      rows: int | None = None, message: str = "") -> None:
        with self._lock, self._conn() as con:
            con.execute(
                "INSERT INTO ingestion_log(source,item,dataset,status,rows,message,created_at) VALUES (?,?,?,?,?,?,?)",
                (source, item, dataset, status, rows, message[:2000], _now()),
            )

    def ingested_items(self, source: str, status: str = "ok") -> set[str]:
        with self._conn() as con:
            rows = con.execute("SELECT DISTINCT item FROM ingestion_log WHERE source=? AND status=?",
                               (source, status)).fetchall()
        return {r["item"] for r in rows}

    def ingestion_summary(self) -> list[dict[str, Any]]:
        with self._conn() as con:
            rows = con.execute(
                """SELECT source, dataset, status, COUNT(*) AS n, MAX(created_at) AS last_at
                   FROM ingestion_log GROUP BY source, dataset, status ORDER BY source"""
            ).fetchall()
        return [dict(r) for r in rows]

    def recent_ingestion(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._conn() as con:
            rows = con.execute("SELECT * FROM ingestion_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------- experiment runs
    def start_run(self, model_name: str, dataset: str, params: dict[str, Any]) -> int:
        with self._lock, self._conn() as con:
            cur = con.execute(
                "INSERT INTO experiment_runs(model_name,dataset,started_at,params) VALUES (?,?,?,?)",
                (model_name, dataset, _now(), json.dumps(params, default=str)),
            )
            return int(cur.lastrowid or 0)

    def finish_run(self, run_id: int, metrics: dict[str, Any], artifact_dir: str = "", notes: str = "") -> None:
        with self._lock, self._conn() as con:
            con.execute(
                "UPDATE experiment_runs SET finished_at=?, metrics=?, artifact_dir=?, notes=? WHERE run_id=?",
                (_now(), json.dumps(metrics, default=str), artifact_dir, notes, run_id),
            )

    def runs(self, model_name: str | None = None, dataset: str | None = None) -> list[dict[str, Any]]:
        q = "SELECT * FROM experiment_runs WHERE 1=1"
        args: list[Any] = []
        if model_name:
            q += " AND model_name=?"
            args.append(model_name)
        if dataset:
            q += " AND dataset=?"
            args.append(dataset)
        q += " ORDER BY run_id DESC"
        with self._conn() as con:
            rows = con.execute(q, args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["params"] = json.loads(d["params"]) if d.get("params") else {}
            d["metrics"] = json.loads(d["metrics"]) if d.get("metrics") else {}
            out.append(d)
        return out

    # -------------------------------------------------------------------- jobs
    def upsert_job(self, job_id: str, kind: str, status: str, message: str = "") -> None:
        finished = _now() if status in ("done", "failed") else None
        with self._lock, self._conn() as con:
            con.execute(
                """INSERT INTO jobs(job_id,kind,status,started_at,finished_at,message) VALUES (?,?,?,?,?,?)
                   ON CONFLICT(job_id) DO UPDATE SET status=excluded.status, finished_at=excluded.finished_at,
                   message=excluded.message""",
                (job_id, kind, status, _now(), finished, message[-4000:]),
            )

    def jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._conn() as con:
            rows = con.execute("SELECT * FROM jobs ORDER BY started_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
