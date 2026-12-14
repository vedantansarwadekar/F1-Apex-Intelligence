"""Single-worker background job runner for long operations started from the UI (ingest, train, index)."""

from __future__ import annotations

import logging
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from typing import Any

from apex.data.storage import MetadataStore
from apex.utils.paths import get_paths

_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"job": None}


class _Capture(logging.Handler):
    def __init__(self, buf: list[str]) -> None:
        super().__init__(logging.INFO)
        self.buf = buf

    def emit(self, record: logging.LogRecord) -> None:
        self.buf.append(f"{time.strftime('%H:%M:%S')} {record.getMessage()}"[:300])
        del self.buf[:-200]


def current() -> dict[str, Any] | None:
    return _STATE["job"]


def start(kind: str, fn: Callable[[], Any]) -> tuple[bool, str]:
    with _LOCK:
        job = _STATE["job"]
        if job and job["status"] == "running":
            return False, f"Job '{job['kind']}' is still running."
        job_id = uuid.uuid4().hex[:10]
        buf: list[str] = []
        _STATE["job"] = {"id": job_id, "kind": kind, "status": "running", "log": buf, "started": time.time(), "result": None}
    meta = MetadataStore(get_paths().metadata_db)
    meta.upsert_job(job_id, kind, "running")

    def worker() -> None:
        handler = _Capture(buf)
        root = logging.getLogger("apex")
        root.addHandler(handler)
        try:
            res = fn()
            _STATE["job"].update(status="done", result=res)
            meta.upsert_job(job_id, kind, "done", str(res)[:2000])
        except Exception as exc:
            buf.append(traceback.format_exc(limit=4))
            _STATE["job"].update(status="failed", result=repr(exc))
            meta.upsert_job(job_id, kind, "failed", repr(exc))
        finally:
            root.removeHandler(handler)
            from apex.data.catalog import get_catalog
            from apex.rag.index import get_retriever

            get_catalog.cache_clear()
            get_retriever.cache_clear()

    threading.Thread(target=worker, daemon=True, name=f"apex-job-{kind}").start()
    return True, f"Started '{kind}' (job {job_id})."
