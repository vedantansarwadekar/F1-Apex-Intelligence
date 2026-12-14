"""Helpers shared by pages: focus selectors (cross-filter state), drill-through buttons, accents, click parsing."""

from __future__ import annotations

from typing import Any

from dash import html

from apex.dashboard import components as C
from apex.dashboard.theme import CYAN
from apex.dashboard.themes import driver_constructor, team_accent


def focus_id(kind: str, page: str) -> dict[str, str]:
    return {"type": "focus", "kind": kind, "page": page}


def focus_dd(kind: str, page: str, options: list[dict[str, Any]], value: Any, placeholder: str = "Search…",
             clearable: bool = True) -> Any:
    """Searchable focus selector; its value is mirrored into the global state (theme + drill-through)."""
    return C.dropdown(focus_id(kind, page), options, value, clearable=clearable, searchable=True, placeholder=placeholder)


def drill_btn(kind: str, ident: str, label: str, primary: bool = False) -> html.Button:
    return html.Button(label, id={"type": "drill", "kind": kind, "id": ident}, n_clicks=0,
                       className="btn sm primary" if primary else "btn sm")


def accent_for(cat: Any, kind: str | None, ident: str | None, season: int | None = None) -> str:
    if kind == "driver" and ident:
        return team_accent(driver_constructor(cat, ident, season))
    if kind == "constructor" and ident:
        return team_accent(ident)
    return CYAN


def clicked(click: dict[str, Any] | None, index: int = 0) -> Any:
    """Return customdata[index] of the first clicked point (or None)."""
    if not click or not click.get("points"):
        return None
    cd = click["points"][0].get("customdata")
    if isinstance(cd, list):
        return cd[index] if len(cd) > index else None
    return cd


def valid(value: Any, options: list[dict[str, Any]]) -> Any:
    vals = [o["value"] for o in options]
    return value if value in vals else None


def state_value(state: dict[str, Any] | None, key: str) -> Any:
    return (state or {}).get(key)
