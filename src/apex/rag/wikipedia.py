"""Optional circuit summaries from the Wikipedia REST API (content licensed CC BY-SA 4.0).

Only the page *summary* (lead extract) is stored, with title, URL, retrieval date and license attribution.
"""

from __future__ import annotations

from datetime import date
from typing import Any
from urllib.parse import unquote

from apex.data.catalog import get_catalog
from apex.utils.http import CachedJsonClient
from apex.utils.logging import get_logger
from apex.utils.paths import get_paths

log = get_logger(__name__)


def ingest_circuit_summaries() -> dict[str, Any]:
    cat = get_catalog("real")
    circuits = cat.circuits()
    if circuits.empty:
        return {"status": "no real circuits (run `python -m apex ingest jolpica`)"}
    client = CachedJsonClient("https://en.wikipedia.org/api/rest_v1", get_paths().http_cache / "wikipedia",
                              min_interval_s=1.0)
    out = get_paths().external / "documents" / "wikipedia"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for c in circuits.itertuples():
        if not isinstance(c.url, str) or "wikipedia.org/wiki/" not in c.url:
            continue
        title = unquote(c.url.rsplit("/wiki/", 1)[-1])
        try:
            data = client.get_json(f"page/summary/{title}")
        except Exception as exc:
            log.warning("wikipedia %s: %s", title, exc)
            continue
        if not data or "extract" not in data:
            continue
        text = (f"# {c.circuit_name}\n\nLocation: {c.locality}, {c.country}.\n\n{data['extract']}\n\n"
                f"Source: Wikipedia, \"{data.get('title', title)}\" ({c.url}), retrieved {date.today()}. "
                "Text licensed under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).\n")
        (out / f"{c.circuit_id}.md").write_text(text, encoding="utf-8")
        n += 1
    return {"circuits_written": n, "folder": str(out)}
