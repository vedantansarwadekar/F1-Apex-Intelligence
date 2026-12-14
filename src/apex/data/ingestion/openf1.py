"""OpenF1 client (https://openf1.org). Historical data (2023+) is free without authentication.

Only endpoints used by the platform are wrapped. Requests are throttled conservatively and cached.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from apex.config import get_settings
from apex.utils.http import CachedJsonClient
from apex.utils.paths import get_paths


class OpenF1Client:
    def __init__(self, client: CachedJsonClient | None = None) -> None:
        s = get_settings()
        self.client = client or CachedJsonClient(
            s.get("data.openf1.base_url"),
            get_paths().http_cache / "openf1",
            min_interval_s=float(s.get("data.openf1.min_interval_s", 2.2)),
            timeout_s=float(s.get("data.openf1.timeout_s", 30)),
        )

    def _get(self, endpoint: str, **params: Any) -> pd.DataFrame:
        payload = self.client.get_json(endpoint, params)
        if not payload or isinstance(payload, dict):
            return pd.DataFrame()
        return pd.DataFrame(payload)

    def sessions(self, year: int, session_name: str = "Race") -> pd.DataFrame:
        return self._get("sessions", year=year, session_name=session_name)

    def meetings(self, year: int) -> pd.DataFrame:
        return self._get("meetings", year=year)

    def team_radio(self, session_key: int) -> pd.DataFrame:
        return self._get("team_radio", session_key=session_key)

    def drivers(self, session_key: int) -> pd.DataFrame:
        return self._get("drivers", session_key=session_key)
