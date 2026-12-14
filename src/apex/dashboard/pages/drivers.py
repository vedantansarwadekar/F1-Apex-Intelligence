"""DRV-03 Driver Profiles - athlete intelligence card, career timeline and coordinated career analytics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import ALL, Input, Output, State, callback, ctx, html, no_update

from apex.analytics import historical as H
from apex.analytics.profiles import driver_career, driver_circuit_matrix, rivalry
from apex.dashboard import components as C
from apex.dashboard import data as D
from apex.dashboard import theme
from apex.dashboard.pages._common import clicked, drill_btn, focus_dd, focus_id
from apex.dashboard.themes import team_accent, team_colors

PAGE = "dp"


def _default_driver(c: Any, state: dict[str, Any]) -> str | None:
    if state.get("driver_id"):
        return state["driver_id"]
    season = state.get("season") or D.latest_season(c)
    ds = H.driver_standings(c.results(), c.sprint_results(), season) if season else pd.DataFrame()
    return str(ds.iloc[0]["driver_id"]) if not ds.empty else None


def layout(state: dict[str, Any]) -> Any:
    c = D.cat()
    if not c.available():
        return C.empty_state("No data", "Load a dataset first (Settings).")
    opts = D.driver_options_all(c)
    drv = _default_driver(c, state)
    return html.Div([
        C.filters(C.field("Driver", focus_dd("driver", PAGE, opts, drv, clearable=False), "wide"),
                  C.field("Season context", C.dropdown("dp-season", [], None), "narrow"),
                  C.field("Rival comparison", C.dropdown("dp-rival", opts, None, clearable=True, searchable=True,
                                                         placeholder="Select a rival…"), "wide"),
                  html.Div(id="dp-links", className="row")),
        html.Div(id="dp-hero"),
        C.panel("Career timeline · click a season to inspect it, a team to open its profile", html.Div(id="dp-timeline"), code="TLN"),
        html.Div(id="dp-season-kpis", className="kpi-strip"),
        html.Div([C.panel("Points by season", C.graph("dp-points"), code="PTS", meta="Official totals where available; amber = title"),
                  C.panel("Championship position", C.graph("dp-champ"), code="CHP", meta="Official final standings")],
                 className="grid g2"),
        html.Div([C.panel("Wins & podiums by season", C.graph("dp-wins"), code="WIN"),
                  C.panel("Finishing position distribution", C.graph("dp-dist"), code="DST", meta="Career vs selected season"),
                  C.panel("Qualifying vs race · selected season", C.graph("dp-qvr"), code="QVR", meta="Above the diagonal = positions gained")],
                 className="grid g3"),
        html.Div([C.panel("Team journey", C.graph("dp-journey"), code="JRN", meta="Constructor per season (team identity colours)"),
                  C.panel("Consistency by season", C.graph("dp-cons"), code="CNS", meta="Spread of classified finishes")],
                 className="grid g2"),
        html.Div([C.panel("Circuit performance heatmap · click a cell", C.graph("dp-heat"), code="CIR",
                          meta="Best classified finish per circuit and season (blank = DNF / not raced)"),
                  C.panel("Selected circuit", html.Div(id="dp-circuit"), code="SEL")], className="grid g-2-1"),
        html.Div([C.panel("Teammate head-to-head · selected season", html.Div(id="dp-mates"), code="TMT",
                          meta="Exact binomial sign test; races count only when both finished"),
                  C.panel("Rivalry", html.Div(id="dp-rivalry"), C.graph("dp-rival-fig"), code="RIV")], className="grid g2"),
    ], className="stack")


@callback(Output("dp-season", "options"), Output("dp-season", "value"), Input(focus_id("driver", PAGE), "value"),
          State("apex-state", "data"))
def seasons(drv: str | None, state: dict[str, Any] | None) -> Any:
    if not drv:
        return [], None
    res = D.cat().results()
    ss = sorted(res.loc[res["driver_id"] == drv, "season"].unique(), reverse=True)
    opts = [{"label": str(int(s)), "value": int(s)} for s in ss]
    want = (state or {}).get("season")
    return opts, (want if want in ss else (int(ss[0]) if ss else None))


@callback(Output("dp-season", "value", allow_duplicate=True), Input({"type": "dp-tl", "season": ALL}, "n_clicks"),
          prevent_initial_call=True)
def season_click(_: list[Any]) -> Any:
    t = ctx.triggered_id
    if not t or not ctx.triggered or not ctx.triggered[0]["value"]:
        return no_update
    return int(t["season"])


@callback(Output("dp-hero", "children"), Output("dp-timeline", "children"), Output("dp-season-kpis", "children"),
          Output("dp-points", "figure"), Output("dp-champ", "figure"), Output("dp-wins", "figure"), Output("dp-dist", "figure"),
          Output("dp-qvr", "figure"), Output("dp-journey", "figure"), Output("dp-cons", "figure"), Output("dp-heat", "figure"),
          Output("dp-mates", "children"), Output("dp-links", "children"),
          Input(focus_id("driver", PAGE), "value"), Input("dp-season", "value"))
def render(drv: str | None, season: int | None) -> Any:
    c = D.cat()
    e = theme.empty_figure("Select a driver")
    if not drv:
        return None, None, [], e, e, e, e, e, e, e, e, None, None
    car = driver_career(c, drv)
    if not car:
        return C.empty_state("No results", drv), None, [], e, e, e, e, e, e, e, e, None, None
    info, ss, races, tot = car["info"], car["seasons"], car["races"], car["totals"]
    season = season if season in set(ss["season"]) else int(ss["season"].max())
    srow = ss[ss["season"] == season].iloc[0]
    cid = str(srow["constructor_id"])
    accent = team_accent(cid)
    img, credit = D.driver_image(c, drv)
    num = info.get("permanent_number")
    name = str(info.get("full_name", drv))
    first, last = (info.get("given_name") or ""), (info.get("family_name") or name)
    hero = html.Div([
        C.portrait(img, name, credit=credit),
        html.Div([
            html.H2([html.Span(first, className="first"), last], className="hero-name"),
            html.Div([html.Span([html.B(info.get("nationality") or "—")]),
                      html.Span(["Born ", html.B(str(info.get("dob"))[:10] if pd.notna(info.get("dob")) else "—")]),
                      html.Span(["Code ", html.B(info.get("code") or "—")]),
                      html.Span(["Career ", html.B(f"{tot['first_season']}–{tot['last_season']}")])], className="hero-meta"),
            html.Div([C.team_mark(team_colors(cid).get("monogram", "?"), accent),
                      html.Span(f" {srow['constructors']} · {season}", style={"marginLeft": "8px", "color": theme.TEXT_2}),
                      html.Span(f"#{int(num)}" if pd.notna(num) else "", className="hero-number", style={"marginLeft": "auto"})],
                     className="row", style={"marginTop": "12px"}),
        ]),
        html.Div([_stat(tot["titles"], "World titles"), _stat(tot["wins"], "Wins"), _stat(tot["podiums"], "Podiums"),
                  _stat(tot["poles"], "Pole positions"), _stat(tot["fastest_laps"], "Fastest laps"),
                  _stat(tot["starts"], "Starts")], className="hero-stats"),
    ], className="hero")

    tl = []
    for r in ss.itertuples():
        col = team_accent(r.constructor_id)
        pos = (f"P{int(r.champ_pos)}" + ("" if r.season_complete else " (live)")) if pd.notna(r.champ_pos) else "—"
        tl.append(html.Div([
            html.Button([html.Div(str(int(r.season)), className="tl-year"),
                         html.Div(f"{pos} · {r.points:g} pts", className="tl-pos champ" if r.champion else "tl-pos"),
                         html.Div(f"{int(r.wins)}W {int(r.podiums)}P", className="tl-pos")],
                        id={"type": "dp-tl", "season": int(r.season)}, n_clicks=0,
                        className="tl-season sel" if r.season == season else "tl-season", style={"--team": col}),
            html.Button(r.constructors, id={"type": "drill", "kind": "constructor", "id": f"{r.constructor_id}|{int(r.season)}"}, n_clicks=0,
                        className="btn sm", style={"width": "100%", "marginTop": "3px", "fontSize": "9.5px", "padding": "2px 4px",
                                                   "borderColor": col, "overflow": "hidden", "textOverflow": "ellipsis",
                                                   "whiteSpace": "nowrap"}),
        ], style={"minWidth": "96px"}))
    timeline = html.Div(tl, className="timeline")
    kp = [C.kpi(f"{season} championship", f"P{int(srow['champ_pos'])}" if pd.notna(srow["champ_pos"]) else "—",
                srow["champ_source"] if pd.notna(srow["champ_pos"]) else "standings unavailable", accent=True),
          C.kpi("Points", f"{srow['points']:g}"), C.kpi("Starts", f"{int(srow['races'])}"),
          C.kpi("Wins / podiums", f"{int(srow['wins'])} / {int(srow['podiums'])}"),
          C.kpi("Poles · fastest laps", f"{int(srow['poles'])} · {int(srow['fastest_laps'])}"),
          C.kpi("Avg finish · DNFs", f"{C.fmt(srow['avg_finish'], '.1f')} · {int(srow['dnfs'])}")]

    yrs = ss["season"].astype(int)
    colors = [theme.AMBER if ch else (accent if s == season else theme.MUTED_MARK) for s, ch in zip(yrs, ss["champion"], strict=False)]
    fp = go.Figure(go.Bar(x=yrs, y=ss["points"], marker=dict(color=colors), customdata=ss[["constructors"]].to_numpy(),
                          hovertemplate="%{x}: %{y:g} pts · %{customdata[0]}<extra></extra>"))
    fp.update_xaxes(dtick=1 if len(yrs) < 16 else 2, title="Season")
    fp.update_yaxes(title="Points")
    fch = go.Figure(go.Scatter(x=yrs, y=ss["champ_pos"], mode="lines+markers", line=dict(color=accent),
                               marker=dict(color=[theme.AMBER if ch else accent for ch in ss["champion"]], size=9,
                                           symbol=["circle" if done else "circle-open" for done in ss["season_complete"]],
                                           line=dict(width=2, color=accent)),
                               customdata=ss[["champ_source"]].to_numpy(),
                               hovertemplate="%{x}: P%{y} (%{customdata[0]})<extra></extra>"))
    fch.update_yaxes(autorange="reversed", title="Final position (hollow = season in progress)",
                     dtick=2 if ss["champ_pos"].max() > 10 else 1)
    fch.update_xaxes(dtick=1 if len(yrs) < 16 else 2, title="Season")
    fw = go.Figure([go.Bar(x=yrs, y=ss["podiums"] - ss["wins"], name="Other podiums", marker=dict(color=theme.series_color(0))),
                    go.Bar(x=yrs, y=ss["wins"], name="Wins", marker=dict(color=theme.AMBER))])
    fw.update_xaxes(dtick=1 if len(yrs) < 16 else 2)
    fw.update_yaxes(title="Races")
    fin = races[races["position"].notna()]
    fd = go.Figure()
    fd.add_trace(go.Histogram(x=fin["position"], xbins=dict(start=0.5, end=25.5, size=1), name="Career",
                              marker=dict(color=theme.MUTED_MARK), hovertemplate="P%{x}: %{y} finishes<extra>career</extra>"))
    fd.add_trace(go.Histogram(x=fin.loc[fin["season"] == season, "position"], xbins=dict(start=0.5, end=25.5, size=1),
                              name=str(season), marker=dict(color=accent), hovertemplate="P%{x}: %{y}<extra>season</extra>"))
    fd.update_xaxes(title="Classified position", dtick=2)
    sr = races[(races["season"] == season) & (races["grid"] > 0)]
    fq = go.Figure()
    mx = max(20, int(sr[["grid", "position_order"]].max().max()) if not sr.empty else 20)
    fq.add_trace(go.Scatter(x=[1, mx], y=[1, mx], mode="lines", line=dict(color=theme.AXIS, width=1), hoverinfo="skip", showlegend=False))
    fq.add_trace(go.Scatter(x=sr["grid"], y=sr["position_order"], mode="markers", marker=dict(color=accent, size=9),
                            customdata=sr[["race_name", "status"]].to_numpy(),
                            hovertemplate="%{customdata[0]}: grid P%{x} → P%{y} (%{customdata[1]})<extra></extra>", showlegend=False))
    fq.update_xaxes(title="Grid", range=[mx + 1, 0])
    fq.update_yaxes(title="Finish", range=[mx + 1, 0])
    fj = go.Figure()
    for r in ss.itertuples():
        fj.add_trace(go.Bar(x=[1], y=[str(int(r.season))], base=[0], orientation="h", marker=dict(color=team_accent(r.constructor_id)),
                            text=[r.constructors], textposition="inside", insidetextanchor="start",
                            textfont=dict(color="#041018", size=10), hovertemplate=f"{int(r.season)}: {r.constructors}<extra></extra>",
                            showlegend=False))
    fj.update_xaxes(visible=False, range=[0, 1])
    fj.update_yaxes(type="category", autorange="reversed", tickfont=dict(family=theme.MONO, size=9.5), showgrid=False)
    fcons = go.Figure()
    for s, g in fin.groupby("season"):
        fcons.add_trace(go.Box(y=g["position"], name=str(int(s)), marker=dict(color=accent if s == season else theme.CYAN_2, size=3),
                               line=dict(width=1.3, color=accent if s == season else theme.CYAN_2), boxpoints="outliers",
                               fillcolor=theme.SURFACE, showlegend=False, hovertemplate="P%{y}<extra></extra>"))
    fcons.update_yaxes(autorange="reversed", title="Classified position")
    mat = driver_circuit_matrix(races).head(30)
    cnames = c.circuits().set_index("circuit_id")["circuit_name"]
    ylabels = [_short_circuit(cnames.get(k, k)) for k in mat.index]
    fh = go.Figure(go.Heatmap(z=mat.to_numpy(), x=[str(int(x)) for x in mat.columns], y=ylabels, colorscale=theme.SEQ_SCALE,
                              reversescale=True, zmin=1, zmax=20, xgap=1, ygap=1,
                              customdata=np.repeat(np.array(mat.index)[:, None], mat.shape[1], axis=1),
                              colorbar=dict(thickness=8, outlinewidth=0, title=dict(text="pos", font=dict(color=theme.MUTED, size=10)),
                                            tickfont=dict(color=theme.MUTED, size=9)),
                              hovertemplate="%{y} %{x}: best P%{z}<br><i>click to inspect circuit</i><extra></extra>"))
    fh.update_yaxes(autorange="reversed", tickfont=dict(size=9.5), type="category")
    fh.update_xaxes(type="category")
    mates = H.teammate_head_to_head(c.results(), c.qualifying(), drv, season)
    mates_view = C.table(mates, columns=["teammate_name", "race_wins", "race_comparisons", "race_p_value", "quali_wins",
                                         "quali_comparisons", "quali_p_value"],
                         formats={"race_p_value": ".3f", "quali_p_value": ".3f"}, sort=False) if not mates.empty else \
        C.empty_state("No teammate data", "No shared races this season.")
    links = [drill_btn("constructor", cid, f"{srow['constructors'].split(' / ')[0]} profile →")]
    for f in (fp, fch, fw):
        theme.style(f, height=250, margin=dict(l=46, r=10, t=20, b=36), barmode="stack")
    theme.style(fd, height=260, barmode="overlay", margin=dict(l=40, r=10, t=30, b=36))
    fd.update_traces(opacity=0.85)
    theme.style(fq, height=260, margin=dict(l=46, r=10, t=10, b=40))
    theme.style(fj, height=max(220, 24 * len(ss) + 40), margin=dict(l=48, r=10, t=8, b=8), barmode="overlay", bargap=0.15)
    theme.style(fcons, height=max(220, 24 * len(ss) + 40) if len(ss) < 6 else 300, margin=dict(l=46, r=10, t=10, b=36))
    theme.style(fh, height=max(300, 18 * len(mat) + 70), margin=dict(l=120, r=10, t=10, b=36))
    return hero, timeline, kp, fp, fch, fw, fd, fq, fj, fcons, fh, mates_view, links


def _short_circuit(name: str) -> str:
    for k in ("International Circuit", "Grand Prix Circuit", "International Raceway", "Circuit", "Autodromo", "Autódromo"):
        name = name.replace(k, "").strip()
    return name[:26]


def _stat(v: Any, label: str) -> html.Div:
    return html.Div([html.Div(f"{v:,}" if isinstance(v, (int, np.integer)) else str(v), className="v"),
                     html.Div(label, className="l")], className="hero-stat")


@callback(Output("dp-circuit", "children"), Input("dp-heat", "clickData"), Input(focus_id("driver", PAGE), "value"))
def circuit_panel(click: Any, drv: str | None) -> Any:
    if not drv:
        return None
    circuit = clicked(click)
    if not circuit:
        return C.empty_state("Pick a circuit", "Click a heatmap cell to see this driver's record at that venue.")
    c = D.cat()
    res = c.results()
    r = res[(res["driver_id"] == drv) & (res["circuit_id"] == circuit)].sort_values("season", ascending=False)
    if r.empty:
        return C.empty_state("No starts", circuit)
    wins = int((r["position_order"] == 1).sum())
    pods = int((r["position_order"] <= 3).sum())
    return html.Div([
        html.Div([html.Span(str(r["circuit_name"].iloc[0]) if "circuit_name" in r else circuit, className="panel-title"),
                  drill_btn("circuit", str(circuit), "Circuit intelligence →")], className="row"),
        C.mini_table([("Starts", len(r)), ("Wins", wins), ("Podiums", pods), ("Best finish", C.fmt(r["position"].min(), ".0f")),
                      ("DNFs", int(r["is_dnf"].sum()))]),
        C.table(r, columns=["season", "constructor_name", "grid", "position_order", "points", "status"], page_size=8,
                formats={"points": "g"}, sort=False),
    ], className="stack")


@callback(Output("dp-rivalry", "children"), Output("dp-rival-fig", "figure"), Input(focus_id("driver", PAGE), "value"),
          Input("dp-rival", "value"))
def rival(drv: str | None, riv: str | None) -> Any:
    if not drv or not riv or riv == drv:
        return C.note("Choose a rival to compare head-to-head across shared races."), theme.empty_figure("No rival selected", 240)
    c = D.cat()
    rv = rivalry(c, drv, riv)
    names = c.drivers().set_index("driver_id")["full_name"]
    na, nb = names.get(drv, drv), names.get(riv, riv)
    txt = C.mini_table([("Shared races", rv["common_races"]), ("Both classified", rv["both_finished"]),
                        (f"{na} ahead", rv["a_ahead"]), (f"{nb} ahead", rv["b_ahead"]), ("As teammates", rv["teammate_races"])])
    ps = rv["per_season"]
    car = driver_career(c, drv)
    acc = team_accent(str(car["seasons"].iloc[-1]["constructor_id"])) if car else theme.CYAN
    fig = go.Figure([go.Scatter(x=ps["season"], y=ps["a"], name=na, mode="lines+markers", line=dict(color=acc)),
                     go.Scatter(x=ps["season"], y=ps["b"], name=nb, mode="lines+markers", line=dict(color=theme.series_color(1)))])
    fig.update_yaxes(title="Points (race results)")
    return txt, theme.style(fig, height=240, margin=dict(l=46, r=10, t=30, b=30))
