"""Dash application factory, command-center shell, global state, dynamic theme and router.

Global state (``apex-state`` store, session storage):
    season, race_id, session  - set by the header slicers (global filters)
    focus                     - "driver" | "constructor" | "circuit" | None (drives the theme engine)
    driver_id / constructor_id / circuit_id - current focus entities (cross-page drill-through)
Pages read the header slicers directly (Inputs) and write focus via pattern-matching ids
``{"type": "focus", "kind": <kind>, "page": <page>}``; drill-through buttons use
``{"type": "drill", "kind": <kind>, "id": <entity id>}``.
"""

from __future__ import annotations

import importlib
import inspect
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import flask
from dash import ALL, Dash, Input, Output, State, callback, ctx, html, no_update

from apex.config import get_settings
from apex.dashboard import components as C
from apex.dashboard import data as D
from apex.dashboard.shell import ALIASES, NAV_GROUPS, PAGES, frame
from apex.dashboard.theme import register_template
from apex.dashboard.themes import circuit_watermark, css_vars, resolve_theme
from apex.utils.logging import get_logger, setup_logging

log = get_logger(__name__)
_MODULES: dict[str, Any] = {}
FOCUS_PAGE = {"driver": "/drivers", "constructor": "/constructors", "circuit": "/circuits"}


def _module(name: str) -> Any:
    if name not in _MODULES:
        _MODULES[name] = importlib.import_module(f"apex.dashboard.pages.{name}")
    return _MODULES[name]


def _render(page: Any, state: dict[str, Any]) -> Any:
    fn = _module(page.module).layout
    content = fn(state) if inspect.signature(fn).parameters else fn()
    return [C.page_head(page.title, page.subtitle, page.code), content]


def register_callbacks() -> None:
    nav_pages = [p for p in PAGES if p.group in NAV_GROUPS]  # Settings lives in the header, not the sidebar
    nav_outputs = [Output(f"nav-{p.module}", "className") for p in nav_pages]

    # ---------------- router
    @callback(Output("page-content", "children"), *nav_outputs, Input("url", "pathname"), State("apex-state", "data"))
    def route(pathname: str | None, state: dict[str, Any] | None) -> Any:
        path = ALIASES.get(pathname or "/", pathname or "/")
        page = next((p for p in PAGES if p.path == path), None)
        classes = ["nav-item active" if page and p.path == page.path else "nav-item" for p in nav_pages]
        if page is None:
            return C.empty_state("Route not found", f"No page at {pathname}."), *classes
        try:
            content = _render(page, state or {})
        except Exception as exc:  # never let one page take the command center down
            log.exception("page %s failed", page.module)
            content = C.empty_state(f"{page.title} failed to render", f"{type(exc).__name__}: {exc}",
                                    traceback.format_exc(limit=3))
        return content, *classes

    # ---------------- global slicers
    @callback(Output("g-season", "options"), Output("g-season", "value"), Output("g-search", "options"),
              Input("url", "pathname"), State("apex-state", "data"), State("g-season", "value"))
    def init_seasons(_: Any, state: dict[str, Any] | None, current: int | None) -> Any:
        c = D.cat()
        opts = D.season_options(c)
        vals = [o["value"] for o in opts]
        if current is not None and current in vals:  # already initialised: avoid cascading re-renders
            return no_update, no_update, no_update
        want = (state or {}).get("season")
        season = want if want in vals else (vals[0] if vals else None)
        return opts, season, D.search_options(c) if c.available() else []

    @callback(Output("g-race", "options"), Output("g-race", "value"), Input("g-season", "value"),
              State("apex-state", "data"), State("g-race", "value"))
    def season_changed(season: int | None, state: dict[str, Any] | None, current: str | None) -> Any:
        c = D.cat()
        opts = D.global_race_options(c, season)
        vals = [o["value"] for o in opts]
        want = current if current in vals else (state or {}).get("race_id")
        value = want if want in vals else D.default_race(c, season)
        return opts, value if value in vals else (vals[0] if vals else None)

    @callback(Output("g-session", "options"), Output("g-session", "value"), Input("g-race", "value"),
              State("g-session", "value"))
    def race_changed(race_id: str | None, current: str | None) -> Any:
        opts = D.session_options(D.cat(), race_id)
        vals = [o["value"] for o in opts]
        return opts, current if current in vals else "R"

    @callback(Output("apex-state", "data"), Input("g-season", "value"), Input("g-race", "value"),
              Input("g-session", "value"), State("apex-state", "data"))
    def sync_state(season: int | None, race_id: str | None, session: str | None, state: dict[str, Any] | None) -> Any:
        st = dict(state or {})
        st.update(season=season, race_id=race_id, session=session or "R")
        return st

    # ---------------- focus, drill-through, search, reset
    @callback(Output("apex-state", "data", allow_duplicate=True),
              Input({"type": "focus", "kind": ALL, "page": ALL}, "value"), State("apex-state", "data"),
              prevent_initial_call=True)
    def focus_changed(_: list[Any], state: dict[str, Any] | None) -> Any:
        t = ctx.triggered_id
        val = ctx.triggered[0]["value"] if ctx.triggered else None
        if not t or not val:
            return no_update
        st = dict(state or {})
        st.update(focus=t["kind"], **{f"{t['kind']}_id": val})
        return st

    @callback(Output("url", "pathname", allow_duplicate=True), Output("apex-state", "data", allow_duplicate=True),
              Input({"type": "drill", "kind": ALL, "id": ALL}, "n_clicks"), State("apex-state", "data"),
              prevent_initial_call=True)
    def drill(_: list[Any], state: dict[str, Any] | None) -> Any:
        t = ctx.triggered_id
        if not t or not ctx.triggered or not ctx.triggered[0]["value"]:
            return no_update, no_update
        st = dict(state or {})
        ident = str(t["id"]).split("|", 1)[0]  # "<id>|<suffix>" keeps component ids unique (e.g. per season)
        st.update(focus=t["kind"], **{f"{t['kind']}_id": ident})
        return FOCUS_PAGE.get(t["kind"], "/"), st

    @callback(Output("url", "pathname", allow_duplicate=True), Output("apex-state", "data", allow_duplicate=True),
              Output("g-search", "value"), Input("g-search", "value"), State("apex-state", "data"),
              prevent_initial_call=True)
    def search(value: str | None, state: dict[str, Any] | None) -> Any:
        if not value or ":" not in value:
            return no_update, no_update, no_update
        kind, ident = value.split(":", 1)
        if kind == "page":
            return ident, no_update, None
        st = dict(state or {})
        st.update(focus=kind, **{f"{kind}_id": ident})
        return FOCUS_PAGE.get(kind, "/"), st, None

    @callback(Output("apex-state", "data", allow_duplicate=True), Output("g-season", "value", allow_duplicate=True),
              Output("g-race", "value", allow_duplicate=True), Input("g-reset", "n_clicks"), State("apex-state", "data"),
              prevent_initial_call=True)
    def reset(_: int, state: dict[str, Any] | None) -> Any:
        c = D.cat()
        season = D.latest_season(c)
        st = {"season": season, "race_id": D.default_race(c, season), "session": "R"}
        return st, season, st["race_id"]

    # ---------------- theme engine + header status + sidebar
    @callback(Output("apex-shell", "style"), Output("hdr-status", "children"), Input("apex-state", "data"))
    def apply_theme(state: dict[str, Any] | None) -> Any:
        c = D.cat()
        st = state or {}
        th = resolve_theme(st, c)
        circuit = st.get("circuit_id") if st.get("focus") == "circuit" else None
        if not circuit:
            row = D.race_row(c, st.get("race_id"))
            circuit = str(row["circuit_id"]) if row is not None else None
        style = css_vars(th, circuit_watermark(c, circuit, th["accent"]))
        chips: list[Any] = [C.dataset_badge(c.label, c.is_synthetic)]
        if c.available():
            fr = c.freshness()
            chips.append(html.Span([html.Span(className="dot"), f"Data → {str(fr.get('latest_race_date'))[:10]}"],
                                   className="chip opt", title=f"Latest results: {fr.get('latest_race_name')}"))
            have, total = D.model_status(c)
            chips.append(html.Span([html.Span(className="dot"), f"Models {have}/{total}"],
                                   className="chip" + ("" if have == total else " warn"), title="Trained model cards"))
        else:
            chips.append(html.Span([html.Span(className="dot"), "No dataset"], className="chip crit"))
        if th["source"] != "default":
            chips.append(html.Span([html.Span(className="dot", style={"background": th["accent"], "boxShadow": f"0 0 6px {th['accent']}"}),
                                    f"Focus · {_display_name(c, th['source'], th['label'])}"], className="chip opt",
                                   title="Theme follows the focused driver / constructor / circuit"))
        return style, chips

    @callback(Output("apex-shell", "className"), Output("sb-toggled", "data"), Input("sb-toggle", "n_clicks"),
              State("sb-toggled", "data"))
    def toggle_sidebar(n: int | None, toggled: bool | None) -> Any:
        t = bool(toggled)
        if n:
            t = not t
        return "apex-shell toggled" if t else "apex-shell", t


def _display_name(c: Any, kind: str, ident: str) -> str:
    table, key, col = {"driver": ("drivers", "driver_id", "full_name"), "constructor": ("constructors", "constructor_id", "name"),
                       "circuit": ("circuits", "circuit_id", "circuit_name")}.get(kind, (None, None, None))
    if table and c.available():
        df = c.table(table)
        hit = df[df[key] == ident] if key in df else df.iloc[0:0]
        if not hit.empty:
            return str(hit.iloc[0][col])
    return str(ident).replace("_", " ")


def create_app() -> Dash:
    register_template()
    app = Dash(__name__, title="Apex Intelligence · F1 Command Center", suppress_callback_exceptions=True,
               assets_folder=str(Path(__file__).parent / "assets"), update_title=None)

    @app.server.route("/media/drivers/<path:fname>")
    def media(fname: str) -> Any:  # locally cached, free-licensed portraits
        from apex.data.ingestion.media import image_dir

        return flask.send_from_directory(image_dir(), fname, max_age=86400)

    for p in PAGES:  # import pages so their callbacks register
        _module(p.module)
    register_callbacks()
    app.layout = frame
    return app


def _warm_caches() -> None:
    """Prime catalog memos and the upcoming-race forecast in the background so the first page view is fast."""
    t0 = time.time()
    try:
        c = D.cat()
        if not c.available():
            return
        c.results(), c.qualifying(), c.races(), c.lap_race_ids()
        nxt = c.next_race()
        if nxt is not None:
            from apex.models.race_prediction.predict import race_predictions

            race_predictions(c, str(nxt["race_id"]), "pre")
        log.info("caches warmed in %.1f s", time.time() - t0)
    except Exception:  # warm-up is best effort
        log.exception("cache warm-up failed")


def run(host: str | None = None, port: int | None = None, debug: bool = False) -> None:
    setup_logging()
    s = get_settings()
    app = create_app()
    threading.Thread(target=_warm_caches, name="apex-warmup", daemon=True).start()
    host = host or s.get("app.host", "127.0.0.1")
    port = int(port or s.get("app.port", 8050))
    log.info("Apex Intelligence command center on http://%s:%d", host, port)
    app.run(host=host, port=port, debug=debug or bool(s.get("app.debug", False)))
