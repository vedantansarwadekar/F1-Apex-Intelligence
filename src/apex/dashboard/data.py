"""Shared data helpers for the shell and pages (options for selectors, defaults, media, status)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd

from apex.data.catalog import DataCatalog, get_catalog
from apex.models.common import load_cards


def cat() -> DataCatalog:
    return get_catalog()


# ------------------------------------------------------------------ seasons / races / sessions
def season_options(c: DataCatalog, completed_only: bool = True) -> list[dict[str, Any]]:
    races = c.completed_races() if completed_only else c.races()
    seasons = sorted(races["season"].unique(), reverse=True) if not races.empty else []
    return [{"label": str(s), "value": int(s)} for s in seasons]


def latest_season(c: DataCatalog) -> int | None:
    r = c.completed_races()
    return int(r["season"].max()) if not r.empty else None


def global_race_options(c: DataCatalog, season: int | None) -> list[dict[str, Any]]:
    """Completed races of the season (latest first) plus the upcoming race when it belongs to the season."""
    if season is None:
        return []
    out = []
    nxt = c.next_race()
    if nxt is not None and int(nxt["season"]) == int(season):
        out.append({"label": f"▶ R{int(nxt['round']):02d} · {nxt['race_name']} (upcoming)", "value": str(nxt["race_id"])})
    r = c.completed_races(season)
    if not r.empty:
        lap_ids = set(c.lap_race_ids())
        for x in r.sort_values("round", ascending=False).itertuples():
            mark = " ·⏱" if x.race_id in lap_ids else ""
            out.append({"label": f"R{int(x.round):02d} · {x.race_name}{mark}", "value": x.race_id})
    return out


def default_race(c: DataCatalog, season: int | None) -> str | None:
    r = c.completed_races(season) if season else c.completed_races()
    if r.empty:
        return None
    return str(r.sort_values("round").iloc[-1]["race_id"])


def session_options(c: DataCatalog, race_id: str | None) -> list[dict[str, Any]]:
    opts = [{"label": "Race", "value": "R"}]
    if not race_id:
        return opts
    q = c.wh.read("qualifying")
    if not q.empty and (q["race_id"] == race_id).any():
        opts.append({"label": "Qualifying", "value": "Q"})
    s = c.sprint_results()
    if not s.empty and (s["race_id"] == race_id).any():
        opts.append({"label": "Sprint", "value": "S"})
    return opts


def race_row(c: DataCatalog, race_id: str | None) -> pd.Series | None:
    if not race_id:
        return None
    r = c.races()
    hit = r[r["race_id"] == race_id]
    return hit.iloc[0] if not hit.empty else None


def races_for_season(c: DataCatalog, season: int | None, with_laps: bool = False) -> list[dict[str, Any]]:
    r = c.completed_races(season) if season else c.completed_races()
    if r.empty:
        return []
    if with_laps:
        r = r[r["race_id"].isin(c.lap_race_ids())]
    r = r.sort_values("round", ascending=False)
    return [{"label": f"R{int(x.round):02d} · {x.race_name}", "value": x.race_id} for x in r.itertuples()]


def latest_race(c: DataCatalog, with_laps: bool = False) -> str | None:
    ids = c.lap_race_ids() if with_laps else list(c.completed_races()["race_id"])
    if not ids:
        return None
    races = c.races().set_index("race_id")
    return max(ids, key=lambda r: races.loc[r, "date"] if r in races.index else pd.Timestamp(0, tz="UTC"))


def pick_race(c: DataCatalog, wanted: str | None, options: list[dict[str, Any]]) -> tuple[str | None, bool]:
    """Use the global race if the page supports it, else the first option. Returns (race_id, used_global)."""
    vals = [o["value"] for o in options]
    if wanted in vals:
        return wanted, True
    return (vals[0] if vals else None), False


# ------------------------------------------------------------------ entities
def driver_options_for_race(c: DataCatalog, race_id: str | None, session: str = "R") -> list[dict[str, Any]]:
    if not race_id:
        return []
    laps = c.laps(race_id, session)
    if not laps.empty:
        res = c.results()
        names = res[res["race_id"] == race_id].set_index("driver_code")["full_name"].to_dict()
        codes = sorted(laps["driver_code"].dropna().unique())
        return [{"label": f"{k} · {names.get(k, '')}".strip(" ·"), "value": k} for k in codes]
    res = c.results()
    r = res[res["race_id"] == race_id].sort_values("position_order")
    return [{"label": f"{x.driver_code} · {x.full_name}", "value": x.driver_code} for x in r.itertuples()]


def driver_options_all(c: DataCatalog, season: int | None = None) -> list[dict[str, Any]]:
    res = c.results()
    if season:
        res = res[res["season"] == season]
    d = res.sort_values("date").drop_duplicates("driver_id", keep="last")
    d = d.sort_values(["season", "full_name"], ascending=[False, True])
    return [{"label": f"{x.full_name} ({x.driver_code})" if isinstance(x.driver_code, str) else f"{x.full_name}",
             "value": x.driver_id} for x in d.itertuples()]


def constructor_options(c: DataCatalog, season: int | None = None) -> list[dict[str, Any]]:
    res = c.results()
    if season:
        res = res[res["season"] == season]
    d = res.sort_values("date").drop_duplicates("constructor_id", keep="last").sort_values(["season", "constructor_name"],
                                                                                         ascending=[False, True])
    return [{"label": f"{x.constructor_name}  ·  {x.season}" if not season else x.constructor_name, "value": x.constructor_id}
            for x in d.itertuples()]


def circuit_options(c: DataCatalog) -> list[dict[str, Any]]:
    races = c.completed_races()
    if races.empty:
        return []
    d = races.drop_duplicates("circuit_id").sort_values("circuit_name")
    return [{"label": f"{x.circuit_name} ({x.country})", "value": x.circuit_id} for x in d.itertuples()]


def driver_image(c: DataCatalog, driver_id: str | None) -> tuple[str | None, str | None]:
    """(url, credit) of a locally cached free-licensed portrait, else (None, None)."""
    if not driver_id or not c.wh.has("driver_media"):
        return None, None
    m = c.table("driver_media")
    hit = m[(m["driver_id"] == driver_id) & (m["status"] == "ok")]
    if hit.empty:
        return None, None
    row = hit.iloc[0]
    from apex.data.ingestion.media import image_dir

    if not (image_dir() / str(row["file"])).exists():
        return None, None
    return f"/media/drivers/{row['file']}", "Photo: Wikimedia Commons (see file page for licence)"


@lru_cache(maxsize=4)
def _search_options(dataset: str, stamp: float) -> tuple[tuple[str, str], ...]:
    c = get_catalog(dataset)
    out: list[tuple[str, str]] = []
    from apex.dashboard.shell import PAGES

    out += [(f"⧉ {p.title}", f"page:{p.path}") for p in PAGES]
    res = c.results()
    if not res.empty:
        d = res.sort_values("date").drop_duplicates("driver_id", keep="last").sort_values("season", ascending=False)
        out += [(f"◉ {x.full_name} · driver · {x.season}", f"driver:{x.driver_id}") for x in d.itertuples()]
        t = res.sort_values("date").drop_duplicates("constructor_id", keep="last").sort_values("season", ascending=False)
        out += [(f"◆ {x.constructor_name} · constructor · {x.season}", f"constructor:{x.constructor_id}") for x in t.itertuples()]
    for x in c.circuits().itertuples():
        out.append((f"◌ {x.circuit_name} · circuit · {x.country}", f"circuit:{x.circuit_id}"))
    return tuple(out)


def search_options(c: DataCatalog) -> list[dict[str, str]]:
    stamp = c.wh.table_path("results").stat().st_mtime if c.wh.has("results") else 0.0
    return [{"label": a, "value": b} for a, b in _search_options(c.dataset, stamp)]


def model_status(c: DataCatalog) -> tuple[int, int]:
    from apex.dashboard.pages.evaluation import EXPECTED

    have = {(x["group"], x["name"]) for x in load_cards(c.dataset)}
    return sum((g, n) in have for g, n, *_ in EXPECTED), len(EXPECTED)
