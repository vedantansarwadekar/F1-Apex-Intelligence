"""Driver portraits from Wikipedia lead images (Wikimedia Commons, free licences) with attribution.

Policy
* Only the Wikipedia page *lead image* is used, and only when the file is hosted on **Wikimedia Commons**
  (``upload.wikimedia.org/wikipedia/commons/...``). Commons accepts only freely licensed media. Files hosted locally
  on English Wikipedia (``/wikipedia/en/...``) can be non-free "fair use" images - typically of deceased historical
  drivers - and are rejected (status ``non-commons image skipped``). Each file's licence is still to be checked on
  its Commons page (stored as ``commons_page``) and attribution is shown in the UI.
* Images are cached locally under ``data/external/images/drivers`` (git-ignored) and served by the dashboard;
  nothing is hot-linked at render time. Missing images fall back to an initials monogram.
* No team logos or official F1 imagery are downloaded (trademarks / non-free).
"""

from __future__ import annotations

import time
from datetime import date
from typing import Any
from urllib.parse import unquote

import pandas as pd
import requests

from apex.data.storage import Warehouse
from apex.utils.http import USER_AGENT, CachedJsonClient
from apex.utils.logging import get_logger
from apex.utils.paths import get_paths

log = get_logger(__name__)


def image_dir() -> Any:
    p = get_paths().external / "images" / "drivers"
    p.mkdir(parents=True, exist_ok=True)
    return p


def is_commons(url: str | None) -> bool:
    """True for files served from Wikimedia Commons (``upload.`` or ``thumb.wikimedia.org/wikipedia/commons/``);
    False for files local to a Wikipedia language edition (``/wikipedia/en/`` etc., possibly non-free)."""
    if not isinstance(url, str):
        return False
    host_ok = url.startswith(("https://upload.wikimedia.org/", "https://thumb.wikimedia.org/"))
    return host_ok and "/wikipedia/commons/" in url


def ingest_driver_portraits(min_season: int = 2005, limit: int | None = None, min_podiums: int = 0) -> dict[str, Any]:
    """Drivers who raced in ``min_season`` or later, plus (if ``min_podiums`` > 0) any driver with at least that many
    career podiums - so historical champions and winners get portraits too."""
    wh = Warehouse(get_paths().dataset_dir("real"), "real")
    drivers, res = wh.read("drivers"), wh.read("results")
    if drivers.empty or "url" not in drivers:
        return {"status": "no driver URLs - run `python -m apex ingest jolpica` first"}
    want = set(res.loc[res["season"] >= min_season, "driver_id"])
    if min_podiums > 0:
        pod = res[res["position_order"] <= 3].groupby("driver_id").size()
        want |= set(pod[pod >= min_podiums].index)
    todo = drivers[drivers["driver_id"].isin(want) & drivers["url"].notna()]
    if limit:
        todo = todo.head(limit)
    wiki = CachedJsonClient("https://en.wikipedia.org/api/rest_v1", get_paths().http_cache / "wikipedia", min_interval_s=1.0)
    http = requests.Session()
    http.headers["User-Agent"] = USER_AGENT
    existing = wh.read("driver_media") if wh.has("driver_media") else pd.DataFrame()
    rows = existing.to_dict("records") if not existing.empty else []
    for r in rows:  # re-check the cache against the Commons-only policy
        if r.get("status") == "ok" and not is_commons(r.get("image_url")):
            f = image_dir() / str(r.get("file"))
            if f.exists():
                f.unlink()
            r.update(file=None, status="non-commons image skipped")
    # rows skipped although their image is on Commons (or whose file is missing) are retried
    rows = [r for r in rows if not (r.get("status") == "non-commons image skipped" and is_commons(r.get("image_url")))
            and not (r.get("status") == "ok" and not (image_dir() / str(r.get("file"))).exists())]
    have = {r["driver_id"] for r in rows}
    n_new = 0
    for d in todo.itertuples():
        if d.driver_id in have or "wikipedia.org/wiki/" not in str(d.url):
            continue
        title = unquote(str(d.url).rsplit("/wiki/", 1)[-1])
        try:
            data = wiki.get_json(f"page/summary/{title}")
        except Exception as exc:
            log.warning("wikipedia %s: %s", title, exc)
            continue
        thumb = (data or {}).get("thumbnail", {}).get("source")
        if not thumb or not is_commons(thumb):
            rows.append({"driver_id": d.driver_id, "file": None, "source_page": d.url, "image_url": thumb,
                         "commons_page": None, "retrieved": str(date.today()),
                         "status": "no lead image" if not thumb else "non-commons image skipped"})
            continue
        ext = thumb.rsplit(".", 1)[-1].split("?")[0].lower()
        ext = ext if ext in ("jpg", "jpeg", "png", "webp") else "jpg"
        fname = f"{d.driver_id}.{ext}"
        try:
            time.sleep(1.0)
            r = http.get(thumb, timeout=30)
            if r.status_code != 200 or len(r.content) < 1000:
                raise RuntimeError(f"HTTP {r.status_code}")
            (image_dir() / fname).write_bytes(r.content)
        except Exception as exc:
            log.warning("image %s: %s", d.driver_id, exc)
            continue
        commons_file = unquote(thumb.split("/")[-2]) if "/thumb/" in thumb else unquote(thumb.split("/")[-1])
        rows.append({"driver_id": d.driver_id, "file": fname, "source_page": d.url, "image_url": thumb,
                     "commons_page": f"https://commons.wikimedia.org/wiki/File:{commons_file}",
                     "retrieved": str(date.today()), "status": "ok"})
        n_new += 1
    out = pd.DataFrame(rows)
    if not out.empty:
        wh.write("driver_media", out, validate=False)
    return {"downloaded_now": n_new, "with_image": int((out.get("status") == "ok").sum()) if not out.empty else 0,
            "folder": str(image_dir())}
