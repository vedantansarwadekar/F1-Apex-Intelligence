"""CMD-01 Command Center - season / race situation with cross-filtered standings and an intelligence feed."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html, no_update

from apex.analytics import historical as H
from apex.dashboard import components as C
from apex.dashboard import data as D
from apex.dashboard import figures as F
from apex.dashboard import theme
from apex.dashboard.pages._common import accent_for, clicked, drill_btn, focus_dd, focus_id, valid
from apex.dashboard.themes import team_accent

PAGE = "cc"


def layout(state: dict[str, Any]) -> Any:
    c = D.cat()
    if not c.available():
        return html.Div([
            C.empty_state("No dataset loaded",
                          "Download real data (Jolpica-F1 results, OpenF1 timing) or generate the clearly-labelled synthetic "
                          "demo dataset (fictional drivers, teams and circuits) to explore every module offline.",
                          "python -m apex ingest jolpica\npython -m apex ingest openf1\npython -m apex train all"),
            html.Div([html.Button("Generate synthetic demo dataset", id="cc-demo-btn", className="btn primary"),
                      html.Span(id="cc-demo-status", className="muted small")], className="row"),
        ])
    season = state.get("season") or D.latest_season(c)
    dopts, copts = D.driver_options_all(c, season), D.constructor_options(c, season)
    return html.Div([
        C.filters(C.field("Focus driver", focus_dd("driver", PAGE, dopts, valid(state.get("driver_id"), dopts)), "wide"),
                  C.field("Focus constructor", focus_dd("constructor", PAGE, copts, valid(state.get("constructor_id"), copts)), "wide"),
                  html.Div(id="cc-open", className="row"),
                  html.Div("Click any bar, line or marker to focus it - every panel and the theme follow.", className="muted small")),
        html.Div(id="cc-kpis", className="kpi-strip"),
        html.Div([
            C.panel("Race situation", html.Div(id="cc-race"), C.graph("cc-map"), code="RAC", meta=html.Span(id="cc-race-meta")),
            C.panel("Title fight · cumulative points", C.graph("cc-title"), code="TTL",
                    meta="Race + sprint points; official totals in Championship Analytics"),
        ], className="grid g-1-2"),
        html.Div([
            C.panel("Drivers' standings", C.graph("cc-dstand"), code="DST", meta="after the selected round"),
            C.panel("Constructors' standings", C.graph("cc-cstand"), code="CST", meta="after the selected round"),
            C.panel("Intelligence feed", html.Div(id="cc-feed"), code="FED"),
        ], className="grid g3"),
        C.panel("Grid → finish · selected Grand Prix", C.graph("cc-grid"), code="GRD", meta="Places gained or lost"),
    ], className="stack")


@callback(Output("cc-demo-status", "children"), Input("cc-demo-btn", "n_clicks"), prevent_initial_call=True)
def make_demo(_: int | None) -> Any:
    from apex.data.catalog import write_app_state
    from apex.data.synthetic.generator import generate_synthetic_dataset

    s = generate_synthetic_dataset()
    write_app_state(mode="demo")
    return dcc.Markdown(f"Generated {s['results']} synthetic results. [Reload](/) - then train models from Settings.")


@callback(Output(focus_id("driver", PAGE), "value", allow_duplicate=True),
          Input("cc-dstand", "clickData"), Input("cc-title", "clickData"), Input("cc-grid", "clickData"),
          prevent_initial_call=True)
def click_driver(a: Any, b: Any, g: Any) -> Any:
    from dash import ctx

    src = {"cc-dstand": a, "cc-title": b, "cc-grid": g}.get(ctx.triggered_id)
    v = clicked(src)
    return v if v else no_update


@callback(Output(focus_id("constructor", PAGE), "value", allow_duplicate=True), Input("cc-cstand", "clickData"),
          prevent_initial_call=True)
def click_constructor(cl: Any) -> Any:
    v = clicked(cl)
    return v if v else no_update


@callback(Output("cc-kpis", "children"), Output("cc-race", "children"), Output("cc-race-meta", "children"),
          Output("cc-map", "figure"), Output("cc-title", "figure"), Output("cc-dstand", "figure"), Output("cc-cstand", "figure"),
          Output("cc-feed", "children"), Output("cc-grid", "figure"), Output("cc-open", "children"),
          Input("g-season", "value"), Input("g-race", "value"), Input(focus_id("driver", PAGE), "value"),
          Input(focus_id("constructor", PAGE), "value"))
def render(season: int | None, race_id: str | None, drv: str | None, con: str | None) -> Any:
    c = D.cat()
    e = theme.empty_figure("Select a season")
    if not season:
        return [], None, "", e, e, e, e, None, e, None
    res = c.results()
    rs = res[res["season"] == season]
    row = D.race_row(c, race_id)
    upcoming = row is not None and not bool(row.get("has_results", False))
    rnd = int(row["round"]) if row is not None and not upcoming else int(rs["round"].max()) if not rs.empty else None
    accent = accent_for(c, "driver" if drv else ("constructor" if con else None), drv or con, season)
    team_drivers = set(rs.loc[rs["constructor_id"] == con, "driver_id"]) if con else set()
    hl_drivers: Any = drv or (list(team_drivers) if team_drivers else None)

    ds = H.driver_standings(res, c.sprint_results(), season, rnd) if rnd else pd.DataFrame()
    cs = H.constructor_standings(res, c.sprint_results(), season, rnd) if rnd else pd.DataFrame()
    n_total = int((c.races()["season"] == season).sum())
    n_done = int(c.completed_races(season)["round"].count())
    leader = ds.iloc[0] if not ds.empty else None
    gap = (float(ds.iloc[0]["points"]) - float(ds.iloc[1]["points"])) if len(ds) > 1 else None
    cleader = cs.iloc[0] if not cs.empty else None
    last = rs[rs["round"] == rs["round"].max()] if not rs.empty else rs
    last_win = last[last["position_order"] == 1].iloc[0] if not last.empty and (last["position_order"] == 1).any() else None
    nxt = c.next_race()
    kpis = [
        C.kpi("Season", str(season), f"{n_done}/{n_total} rounds completed"),
        C.kpi("Drivers' leader", leader["driver_name"] if leader is not None else "—",
              f"{leader['points']:g} pts · +{gap:g} ahead" if leader is not None and gap is not None else "", accent=True),
        C.kpi("Constructors' leader", cleader["constructor_name"] if cleader is not None else "—",
              f"{cleader['points']:g} pts · {int(cleader['wins'])} wins" if cleader is not None else ""),
        C.kpi("Latest winner", last_win["full_name"] if last_win is not None else "—",
              f"{last_win['race_name']} · {last_win['constructor_name']}" if last_win is not None else ""),
        C.kpi("Next race", nxt["race_name"] if nxt is not None else "season complete",
              str(nxt["date"])[:10] if nxt is not None else ""),
        C.kpi("Race wins this season", f"{int((rs['position_order'] == 1).sum())}",
              f"{rs.loc[rs['position_order'] == 1, 'driver_id'].nunique()} different winners"),
    ]

    # ---- race situation
    if row is None:
        race_panel, meta, fmap = C.empty_state("No race selected", "Pick a Grand Prix in the header."), "", e
    else:
        meta = f"{row['race_name']} · {str(row['date'])[:10]}"
        fmap = F.circuit_map(c, str(row["circuit_id"]), accent, height=260)
        if upcoming:
            race_panel = html.Div([C.note(html.B("Upcoming race. "), "Open Race Intelligence for pre-qualifying probabilities.",
                                          dcc.Link(" → Race Intelligence", href="/race-intelligence"))])
        else:
            s = H.race_summary(res, c.qualifying(), c.pit_stops(), c.race_events(), str(race_id),
                               events_known=str(race_id) in set(c.lap_race_ids()))
            pod = res[res["race_id"] == race_id].sort_values("position_order").head(3)
            cards = [C.driver_card({"type": "drill", "kind": "driver", "id": x.driver_id}, f"P{x.position_order} · {x.full_name}",
                                   f"{x.constructor_name} · grid {x.grid}", D.driver_image(c, x.driver_id)[0],
                                   team_accent(x.constructor_id)) for x in pod.itertuples()]
            neutral = f"{s['safety_cars']} SC · {s['vscs']} VSC" if s.get("events_available") else "no timing data"
            race_panel = html.Div([html.Div(cards, className="cards"),
                                   C.mini_table([("Pole", s.get("pole") or "—", C.laptime(s.get("pole_time_s"))),
                                                 ("Fastest lap", s.get("fastest_lap_driver") or "—", C.laptime(s.get("fastest_lap_s"))),
                                                 ("Retirements", f"{s.get('dnfs')} of {s.get('starters')}", f"{s.get('pit_stops')} pit stops"),
                                                 ("Neutralisations", neutral, "")])], className="stack")

    # ---- title fight
    prog = H.points_progression(res, c.sprint_results(), season)
    top_ids = ds["driver_id"].head(6).tolist() if not ds.empty else []
    ftitle = F.points_progression(prog, drv if drv else None, accent, top_ids, height=360)
    if team_drivers and not drv:
        ftitle = F.points_progression(prog[prog["driver_id"].isin(team_drivers | set(top_ids))], None, accent, list(team_drivers) or top_ids, height=360)

    fd = F.standings_bars(ds, "driver_code", "points", "driver_id", hl_drivers, accent, hover="driver_name")
    fc = F.standings_bars(cs, "constructor_name", "points", "constructor_id", con, accent, hover="constructor_name")

    # ---- intelligence feed
    feed: list[Any] = []
    if nxt is not None and int(nxt["season"]) == int(season):
        from apex.models.race_prediction.predict import race_predictions

        pred = race_predictions(c, str(nxt["race_id"]), "pre")
        t = pred["table"]
        if not t.empty:
            fav = t.iloc[0]
            feed.append(html.Div([html.Div("NEXT RACE · PRE-QUALIFYING MODEL", className="kpi-label"),
                                  html.Div(f"{nxt['race_name']}", className="panel-title", style={"marginTop": "2px"}),
                                  C.mini_table([(x.full_name, C.fmt(x.p_win, ".0%"), C.fmt(getattr(x, "p_podium", None), ".0%"))
                                                for x in t.head(5).itertuples()], ("Driver", "Win", "Podium"), (1, 2)),
                                  html.Div(f"Favourite: {fav['full_name']} ({fav['p_win']:.0%}). Entry list assumed = last race.",
                                           className="muted small")]))
        else:
            feed.append(C.note(pred["message"], kind="warn"))
    have, total = D.model_status(c)
    fr = c.freshness()
    feed.append(html.Div([html.Div("SYSTEM STATUS", className="kpi-label", style={"marginTop": "10px"}),
                          C.mini_table([("Models trained", f"{have}/{total}"), ("Results through", str(fr.get("latest_race_date"))[:10]),
                                        ("Seasons", f"{c.seasons()[0]}–{c.seasons()[-1]}" if c.seasons() else "—"),
                                        ("Lap-timing races", str(len(c.lap_race_ids()))),
                                        ("Telemetry sessions", str(len(c.telemetry_sessions())))]),
                          html.Div([dcc.Link("Model evaluation →", href="/evaluation"), html.Span("  ·  "),
                                    dcc.Link("Ask the engineer →", href="/engineer")], className="small")]))

    # ---- grid -> finish
    fg = _grid_finish(res, str(race_id) if race_id and not upcoming else None, hl_drivers, accent)
    opens = []
    if drv:
        opens.append(drill_btn("driver", drv, "Open driver profile →", primary=True))
    if con:
        opens.append(drill_btn("constructor", con, "Open constructor profile →"))
    if row is not None:
        opens.append(drill_btn("circuit", str(row["circuit_id"]), "Circuit intelligence →"))
    return kpis, race_panel, meta, fmap, ftitle, fd, fc, feed, fg, opens


def _grid_finish(res: pd.DataFrame, race_id: str | None, hl: Any, accent: str) -> go.Figure:
    if not race_id:
        return theme.empty_figure("Select a completed Grand Prix", 300)
    r = res[(res["race_id"] == race_id) & (res["grid"] > 0)].sort_values("position_order")
    if r.empty:
        return theme.empty_figure("No classification", 300)
    sel = {hl} if isinstance(hl, str) else set(hl or [])
    fig = go.Figure()
    for x in r.itertuples():
        on = not sel or x.driver_id in sel
        fig.add_trace(go.Scatter(x=[x.driver_code] * 2, y=[x.grid, x.position_order], mode="lines",
                                 line=dict(color=accent if on else theme.MUTED_MARK, width=2), hoverinfo="skip", showlegend=False))
    colors = [accent if (not sel or d in sel) else theme.MUTED_MARK for d in r["driver_id"]]
    fig.add_trace(go.Scatter(x=r["driver_code"], y=r["grid"], mode="markers", name="Grid",
                             marker=dict(symbol="circle-open", size=9, color=theme.MUTED, line=dict(width=2)),
                             customdata=r[["driver_id"]].to_numpy(), hovertemplate="%{x}: grid P%{y}<extra></extra>"))
    fig.add_trace(go.Scatter(x=r["driver_code"], y=r["position_order"], mode="markers", name="Finish",
                             marker=dict(size=10, color=colors), customdata=r[["driver_id", "status"]].to_numpy(),
                             hovertemplate="%{x}: finished P%{y} (%{customdata[1]})<br><i>click to focus</i><extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="Position", dtick=2)
    fig.update_xaxes(tickfont=dict(family=theme.MONO, size=10), showgrid=False)
    return theme.style(fig, height=300, showlegend=True, margin=dict(l=48, r=14, t=30, b=36))
