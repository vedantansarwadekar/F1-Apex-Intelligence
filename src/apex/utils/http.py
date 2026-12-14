"""Throttled, file-cached JSON HTTP client with retry/backoff.

Responses are cached on disk keyed by URL + params so repeated ingestion runs never re-download data.
A cache entry is considered permanent unless ``max_age_s`` is given (used for "current season"
endpoints whose content changes).
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

import requests

from apex.utils.logging import get_logger

log = get_logger(__name__)

USER_AGENT = "f1-apex-intelligence/0.1 (local research platform)"


class HttpError(RuntimeError):
    pass


class CachedJsonClient:
    def __init__(
        self,
        base_url: str,
        cache_dir: Path,
        min_interval_s: float = 1.0,
        timeout_s: float = 30.0,
        max_retries: int = 5,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval_s = min_interval_s
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
        self._last_request = 0.0
        self._lock = threading.Lock()
        self.network_calls = 0
        self.cache_hits = 0

    # ----------------------------------------------------------------- caching
    def _cache_path(self, path: str, params: dict[str, Any] | None) -> Path:
        key = path + "?" + json.dumps(params or {}, sort_keys=True)
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]
        safe = "".join(c if c.isalnum() else "_" for c in path.strip("/"))[:80]
        return self.cache_dir / f"{safe}__{digest}.json"

    def cached(self, path: str, params: dict[str, Any] | None = None) -> bool:
        return self._cache_path(path, params).exists()

    # ---------------------------------------------------------------- requests
    def _throttle(self) -> None:
        with self._lock:
            wait = self.min_interval_s - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()

    def get_json(self, path: str, params: dict[str, Any] | None = None, max_age_s: float | None = None) -> Any:
        cache_file = self._cache_path(path, params)
        if cache_file.exists():
            fresh = max_age_s is None or (time.time() - cache_file.stat().st_mtime) < max_age_s
            if fresh:
                self.cache_hits += 1
                with cache_file.open("r", encoding="utf-8") as fh:
                    return json.load(fh)

        url = f"{self.base_url}/{path.lstrip('/')}"
        backoff = 2.0
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout_s)
                self.network_calls += 1
            except requests.RequestException as exc:  # network error -> retry
                last_err = exc
                log.warning("GET %s failed (%s), attempt %d/%d", url, exc, attempt, self.max_retries)
                time.sleep(backoff)
                backoff *= 2
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                retry_after = resp.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else backoff
                log.warning("GET %s -> HTTP %d; sleeping %.0fs", url, resp.status_code, delay)
                time.sleep(min(delay, 120))
                backoff *= 2
                last_err = HttpError(f"HTTP {resp.status_code}")
                continue
            if resp.status_code == 404:
                payload: Any = None
            elif resp.status_code >= 400:
                # OpenF1 returns 404/422 style JSON for "no results"; treat explicit "No results" as empty.
                text = resp.text[:300]
                if "No results" in text:
                    payload = []
                else:
                    raise HttpError(f"GET {url} params={params} -> HTTP {resp.status_code}: {text}")
            else:
                payload = resp.json()
            tmp = cache_file.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            tmp.replace(cache_file)
            return payload
        raise HttpError(f"GET {url} failed after {self.max_retries} attempts: {last_err}")
