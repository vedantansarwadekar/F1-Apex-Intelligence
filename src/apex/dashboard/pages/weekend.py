"""RWA-06 Race Weekend Analytics - follows the header slicers (season / Grand Prix / session).

Lap-by-lap content (positions, replay, pace, stints, race control) comes only from OpenF1 timing data (2023+);
for other races the page says so instead of inventing laps.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, ctx, dcc, html, no_update

from apex.analytics.historical import race_summary, representative_laps
from apex.dashboard import components as C
from apex.dashboard import data as D
from apex.dashboard import figures as F
from apex.dashboard import theme
from apex.dashboard.pages._common import accent_for, clicked

PAGE = "rw"
SESSION_NAMES = {"R": "Race", "Q": "Qualifying", "S": "Sprint"}


def layout(state: dict[str, Any]) -> Any:
    c = D.cat()
    if not c.available():
        return C.empty_state("No data", "Load a dataset first (Settings).")
    return html.Div([
        dcc.Interval(id="rw-int", interval=650, disabled=True),
        C.note("Follows the header slicers: choose the season, Grand Prix and session at the top of the screen."),
        C.loading(html.Div(id="rw-body", className="stack")),
    ], className="stack")


# ------------------------------------------------------------------ helpers
def session_results(c: Any, race_id: str | None, session: str) -> pd.DataFrame:
    """Classification of the race (R) or sprint (S), with names/codes/team names and a DNF flag on both."""
    if session != "S":
        res = c.results()
        return res[res["race_id"] == race_id].sort_values("position_order")
    sp = c.sprint_results()
    sp = sp[sp["race_id"] == race_id].sort_values("position_order") if not sp.empty else sp
    if sp.empty:
        return sp
    drv = c.drivers()[["driver_id", "full_name", "code"]].rename(columns={"code": "driver_code"})
    cons = c.constructors()[["constructor_id", "name"]].rename(columns={"name": "constructor_name"})
    sp = sp.merge(drv, on="driver_id", how="left").merge(cons, on="constructor_id", how="left")
    sp["is_dnf"] = sp["status_category"].isin(["mechanical", "accident", "collision"])
    sp["status"] = sp["status_category"].str.replace("_", " ")
    sp["fastest_lap_rank"] = np.nan
    return sp


def _codes(res: pd.DataFrame) -> dict[str, str]:
    return {str(r.driver_code): str(r.driver_id) for r in res.itertuples() if isinstance(r.driver_code, str)}


def _weather(c: Any, race_id: str, session: str) -> str:
    w = c.weather(race_id, session)
    if w.empty:
        return "—"
    rain = bool(w["rainfall"].fillna(False).astype(bool).any()) if "rainfall" in w else False
    return f"{w['air_temp'].mean():.0f}°C air · {w['track_temp'].mean():.0f}°C track" + (" · rain" if rain else "")


def _rc_figure(rc: pd.DataFrame) -> go.Figure:
    if rc.empty:
        return theme.empty_figure("No race-control messages stored for this session", 240)
    d = rc[rc["lap"].notna()].copy()
    d = d[~d["flag"].str.upper().eq("BLUE")]  # blue flags would swamp the timeline
    colors = {"RED": theme.RED, "YELLOW": theme.AMBER, "DOUBLE YELLOW": theme.AMBER, "GREEN": theme.STATUS["good"],
              "CHEQUERED": theme.TEXT, "CLEAR": theme.STATUS["good"]}
    d["col"] = [colors.get(f.upper(), theme.CYAN_2 if cat == "SafetyCar" else theme.MUTED) for f, cat in zip(d["flag"], d["category"], strict=False)]
    fig = go.Figure(go.Scatter(x=d["lap"], y=d["category"], mode="markers", marker=dict(size=9, color=d["col"], symbol="line-ns-open",
                                                                                       line=dict(width=2.5, color=d["col"])),
                               customdata=d[["message"]].to_numpy(), hovertemplate="Lap %{x}: %{customdata[0]}<extra></extra>"))
    fig.update_xaxes(title="Lap")
    fig.update_yaxes(showgrid=False)
    return theme.style(fig, height=240, margin=dict(l=110, r=10, t=10, b=34))


def _slope(res: pd.DataFrame, hl: list[str], accent: str) -> go.Figure:
    r = res[res["grid"] > 0].sort_values("position_order")
    if r.empty:
        return theme.empty_figure("No grid data", 420)
    fig = go.Figure()
    for x in r.itertuples():
        code = x.driver_code if isinstance(x.driver_code, str) else x.full_name
        delta = x.grid - x.position_order
        if hl:
            col, w = (accent, 3) if code in hl else (theme.MUTED_MARK, 1)
        else:
            col = theme.STATUS["good"] if delta > 0 else (theme.STATUS["critical"] if delta < 0 else theme.MUTED)
            w = 1.6
        fig.add_trace(go.Scatter(x=["Grid", "Finish"], y=[x.grid, x.position_order], mode="lines+markers+text",
                                 line=dict(color=col, width=w), marker=dict(size=6, color=col),
                                 text=["", f"{code}{' DNF' if x.is_dnf else ''}"], textposition="middle right",
                                 textfont=dict(size=9, family=theme.MONO, color=col if (not hl or code in hl) else theme.MUTED),
                                 customdata=[code, code], showlegend=False,
                                 hovertemplate=f"{x.full_name}: P{x.grid} → P{x.position_order} ({delta:+d})<br><i>click to highlight</i><extra></extra>"))
    fig.update_yaxes(autorange="reversed", dtick=1, showgrid=False, title="Position")
    return theme.style(fig, height=460, margin=dict(l=40, r=90, t=10, b=30))


# ------------------------------------------------------------------ body
@callback(Output("rw-int", "disabled", allow_duplicate=True), Input("g-race", "value"), Input("g-session", "value"),
          prevent_initial_call=True)
def stop_replay(_: Any, __: Any) -> Any:
    return True  # changing race / session stops a running replay


@callback(Output("rw-body", "children"), Input("g-race", "value"), Input("g-session", "value"))
def body(race_id: str | None, session: str | None) -> Any:
    c = D.cat()
    session = session or "R"
    row = D.race_row(c, race_id)
    if row is None:
        return C.empty_state("Select a Grand Prix", "Use the Grand Prix selector in the header.")
    title = html.Div([html.H2([html.Span(f"{int(row['season'])} · Round {int(row['round'])} · {SESSION_NAMES.get(session, session)}",
                                         className="first"), row["race_name"]], className="hero-name"),
                      html.Div([html.Span(["Circuit ", html.B(str(row.get("circuit_name", row["circuit_id"])))]),
                                html.Span(["Date ", html.B(str(row["date"])[:10])]),
                                html.Span(["Weather ", html.B(_weather(c, race_id, session))])], className="hero-meta")],
                     className="hero", style={"gridTemplateColumns": "1fr"})
    if not bool(row.get("has_results")):
        return [title, C.empty_state("This Grand Prix has not been run yet",
                                     "There are no results or laps to analyse. Race Intelligence shows model forecasts for it.")]
    if session == "Q":
        return [title, *_quali_body(c, race_id)]
    return [title, *_race_body(c, race_id, session)]


def _race_body(c: Any, race_id: str, session: str) -> list[Any]:
    res = session_results(c, race_id, session)
    if res.empty:
        return [C.empty_state(f"No {SESSION_NAMES[session].lower()} results", "This weekend has no sprint." if session == "S" else "")]
    laps = c.laps(race_id, session)
    has_laps = not laps.empty
    ev = c.race_events()
    ev = ev[ev["race_id"] == race_id] if (not ev.empty and session == "R") else pd.DataFrame()
    s = race_summary(c.results(), c.qualifying(), c.pit_stops(), c.race_events(), race_id,
                     events_known=race_id in c.lap_race_ids()) if session == "R" else {}
    win = res.iloc[0]
    fl = res[res["fastest_lap_rank"] == 1] if "fastest_lap_rank" in res else pd.DataFrame()
    pit_n = int(laps["is_pit_in_lap"].fillna(False).astype(bool).sum()) if has_laps else s.get("pit_stops")
    kpis = C.kpi_strip([
        C.kpi("Winner", win["full_name"], f"from grid P{int(win['grid'])}", accent=True),
        C.kpi("Pole", s.get("pole") or "—", C.laptime(s.get("pole_time_s")) if s.get("pole_time_s") else "Qualifying P1"),
        C.kpi("Fastest lap", fl.iloc[0]["full_name"] if not fl.empty else "—",
              C.laptime(fl.iloc[0]["fastest_lap_time_s"]) if not fl.empty else None),
        C.kpi("Pit stops", C.fmt(pit_n, "d") if pit_n is not None else "—", "pit-in laps (OpenF1)" if has_laps else "Jolpica pit data"),
        C.kpi("SC / VSC / Red", f"{s['safety_cars']} / {s['vscs']} / {s['red_flags']}" if s.get("events_available") else "—",
              "from race control" if s.get("events_available") else "needs lap data (2023+)"),
        C.kpi("Classified / DNF", f"{int((~res['is_dnf'].astype(bool)).sum())} / {int(res['is_dnf'].astype(bool).sum())}", None),
    ])
    podium = [C.driver_card({"type": "drill", "kind": "driver", "id": f"{x.driver_id}|pod"}, f"P{int(x.position_order)} · {x.full_name}",
                            f"grid P{int(x.grid)} · {x.points:g} pts", D.driver_image(c, x.driver_id)[0],
                            accent_for(c, "driver", x.driver_id, int(x.season))) for x in res.head(3).itertuples()]
    codes = [x for x in res["driver_code"].tolist() if isinstance(x, str)]
    opts = [{"label": f"{x.driver_code} · {x.full_name}", "value": x.driver_code} for x in res.itertuples() if isinstance(x.driver_code, str)]
    n_laps = int(laps["lap_number"].max()) if has_laps else 0
    out: list[Any] = [kpis, C.panel("Podium · click for driver profile", html.Div(podium, className="cards"), code="POD"),
                      C.filters(C.field("Highlight drivers (or click a line)", C.dropdown("rw-drivers", opts, [], multi=True, searchable=True), "wide"))]
    out.append(html.Div([C.panel("Lap-by-lap positions", C.graph("rw-pos"), code="LAP", meta="OpenF1 timing · shaded = SC/VSC/red flag"),
                         C.panel("Grid → finish · click a driver", C.graph("rw-gf"), code="G2F")], className="grid g-3-2"))
    if has_laps:
        marks = {i: str(i) for i in range(1, n_laps + 1, max(1, n_laps // 12))}
        out.append(C.panel("Race replay · gap to leader at the end of the selected lap", html.Div([
            html.Div([html.Button([C.icon("simulate", 14), html.Span("Play", id="rw-play-lbl", style={"marginLeft": "6px"})],
                                  id="rw-play", className="btn sm primary", n_clicks=0),
                      html.Div(dcc.Slider(id="rw-lap", min=1, max=n_laps, step=1, value=1, marks=marks, updatemode="drag"),
                               style={"flex": "1", "minWidth": "220px"}),
                      html.Span(id="rw-lap-meta", className="chip")], className="row", style={"gap": "12px", "alignItems": "center"}),
            C.graph("rw-tower")]), code="RPL", meta="Bars coloured by tyre compound"))
        pits = laps[laps["is_pit_in_lap"].fillna(False).astype(bool)][["driver_code", "lap_number"]].rename(
            columns={"driver_code": "who", "lap_number": "lap"})
        out.append(html.Div([C.panel("Race pace · representative laps", C.graph("rw-pace"), code="PCE",
                                     meta="Green-flag, no pit laps, ≤107% of driver median"),
                             C.panel("Strategy timeline", C.graph("rw-gantt", F.stint_gantt(F.stints_from_laps(laps), codes, pits=pits)),
                                     code="STR")], className="grid g2"))
    else:
        out.append(C.note("No lap-by-lap timing is stored for this session (OpenF1 covers 2023+). Lap chart, replay, pace and "
                          "stint panels need it - nothing is reconstructed.", kind="note warn"))
    rc = c.race_control(race_id, session)
    out.append(html.Div([C.panel("Race-control timeline", C.graph("rw-rc", _rc_figure(rc)), code="RCM", meta="Blue flags hidden"),
                         C.panel("Classification", C.table(res.assign(team=res.get("constructor_name", res.get("constructor_id"))),
                                                           columns=["position_order", "full_name", "team", "grid", "points", "status"],
                                                           page_size=10), code="CLS", meta=C.export_button("rw-export"))],
                        className="grid g2"))
    if not ev.empty:
        out.append(C.panel("Neutralisations", C.mini_table([(e.event_type, int(e.start_lap), int(e.end_lap) if pd.notna(e.end_lap) else "—")
                                                            for e in ev.itertuples()], header=("Event", "From lap", "To lap"),
                                                           num_cols=(1, 2)), code="NEU"))
    return out


def _quali_body(c: Any, race_id: str) -> list[Any]:
    q = c.qualifying()
    q = q[q["race_id"] == race_id].sort_values("position") if not q.empty else q
    if q.empty:
        return [C.empty_state("No qualifying classification", "Jolpica publishes qualifying from 1994.")]
    names = c.results().drop_duplicates("driver_id").set_index("driver_id")
    q = q.assign(full_name=q["driver_id"].map(names["full_name"]), code=q["driver_id"].map(names["driver_code"]),
                 team=q["constructor_id"].map(c.results().drop_duplicates("constructor_id").set_index("constructor_id")["constructor_name"]))
    pole = q["best_s"].min()
    q["gap_s"] = q["best_s"] - pole
    d = q.dropna(subset=["gap_s"]).iloc[::-1]
    fig = go.Figure(go.Bar(x=d["gap_s"], y=d["full_name"], orientation="h",
                           marker=dict(color=[theme.AMBER if p == 1 else theme.CYAN_2 for p in d["position"]]),
                           text=[f"+{g:.3f}" if g > 0 else C.laptime(pole) for g in d["gap_s"]], textposition="outside", cliponaxis=False,
                           textfont=dict(size=9.5, color=theme.TEXT_2), hovertemplate="%{y}: +%{x:.3f} s<extra></extra>"))
    fig.update_xaxes(title="Gap to pole (s, best of Q1-Q3)")
    fig = theme.style(fig, height=max(320, 22 * len(d) + 40), margin=dict(l=140, r=60, t=10, b=34))
    laps = c.laps(race_id, "Q")
    if not laps.empty:
        L = laps.dropna(subset=["lap_time_s"])
        L = L[L["lap_time_s"] < L["lap_time_s"].min() * 1.12]
        top = q["code"].head(10).tolist()
        ev = go.Figure()
        for i, code in enumerate(top):
            g = L[L["driver_code"] == code]
            ev.add_trace(go.Scatter(x=g["lap_start_utc"] if g["lap_start_utc"].notna().any() else g["lap_number"], y=g["lap_time_s"],
                                    mode="markers", name=code, marker=dict(size=7, color=theme.series_color(i % 8)),
                                    hovertemplate=f"{code}: %{{y:.3f}} s<extra></extra>"))
        ev.update_yaxes(title="Lap time (s)")
        lap_panel = C.panel("Session lap times · top 10", C.graph("rw-qlaps", theme.style(ev, height=360, margin=dict(l=50, r=10, t=10, b=34))),
                            code="QLT", meta="Laps within 112% of the session best")
    else:
        lap_panel = C.note("No qualifying lap timing stored (OpenF1 covers 2023+).")
    kp = C.kpi_strip([C.kpi("Pole", q.iloc[0]["full_name"], C.laptime(pole), accent=True),
                      C.kpi("P2 gap", f"+{q.iloc[1]['gap_s']:.3f} s" if len(q) > 1 and pd.notna(q.iloc[1]["gap_s"]) else "—", q.iloc[1]["full_name"] if len(q) > 1 else None),
                      C.kpi("Top-10 spread", f"{q['gap_s'].head(10).max():.3f} s" if q["gap_s"].head(10).notna().any() else "—", "P1 → P10"),
                      C.kpi("Classified", str(len(q)), None)])
    return [kp, html.Div([C.panel("Qualifying gaps", C.graph("rw-qgap", fig), code="QGP"), lap_panel], className="grid g2"),
            C.panel("Classification", C.table(q, columns=["position", "full_name", "team", "q1_s", "q2_s", "q3_s"], page_size=10,
                                              formats={"q1_s": ".3f", "q2_s": ".3f", "q3_s": ".3f"}), code="CLS")]


# ------------------------------------------------------------------ interactions
@callback(Output("rw-pos", "figure"), Output("rw-gf", "figure"), Input("rw-drivers", "value"), State("g-race", "value"),
          State("g-session", "value"))
def highlight(hl: list[str] | None, race_id: str | None, session: str | None) -> Any:
    c = D.cat()
    session = session or "R"
    res = session_results(c, race_id, session)
    if res.empty:
        e = theme.empty_figure("No results")
        return e, e
    hl = hl or []
    lead = _codes(res).get(hl[0]) if hl else None
    accent = accent_for(c, "driver", lead, int(res["season"].iloc[0])) if lead else theme.CYAN
    ev = c.race_events()
    ev = ev[ev["race_id"] == race_id] if not ev.empty and session == "R" else None
    laps = c.laps(race_id, session)
    order = [x for x in res["driver_code"].tolist() if isinstance(x, str)]
    return F.position_chart(laps, order, hl, accent, height=460, events=ev), _slope(res, hl, accent)


@callback(Output("rw-drivers", "value"), Input("rw-pos", "clickData"), Input("rw-gf", "clickData"), State("rw-drivers", "value"),
          prevent_initial_call=True)
def click_highlight(pclick: Any, gclick: Any, cur: list[str] | None) -> Any:
    code = clicked(pclick if ctx.triggered_id == "rw-pos" else gclick)
    if not code:
        return no_update
    cur = list(cur or [])
    return [x for x in cur if x != code] if code in cur else cur + [code]


@callback(Output("rw-tower", "figure"), Output("rw-lap-meta", "children"), Input("rw-lap", "value"), Input("rw-drivers", "value"),
          State("g-race", "value"), State("g-session", "value"))
def replay(lap: int | None, hl: list[str] | None, race_id: str | None, session: str | None) -> Any:
    c = D.cat()
    laps = c.laps(race_id, session or "R")
    if laps.empty or not lap:
        return theme.empty_figure("No lap data"), ""
    n = int(laps["lap_number"].max())
    at = laps[laps["lap_number"] == lap].dropna(subset=["position"]).sort_values("position")
    if at.empty:
        return theme.empty_figure(f"No timing for lap {lap}"), f"Lap {lap}/{n}"
    gap = at["lap_end_time_s"] - at["lap_end_time_s"].min() if at["lap_end_time_s"].notna().any() else pd.Series(np.nan, index=at.index)
    hl = hl or []
    cols = [theme.COMPOUND_SERIES.get(str(cp), theme.MUTED_MARK) for cp in at["compound"]]
    fig = go.Figure(go.Bar(x=gap.fillna(0), y=at["driver_code"], orientation="h", marker=dict(color=cols, line=dict(
        color=[theme.TEXT if code in hl else theme.SURFACE for code in at["driver_code"]], width=[2 if code in hl else 1 for code in at["driver_code"]])),
                           text=[f"P{int(p)} · +{g:.1f}s" if pd.notna(g) else f"P{int(p)}" for p, g in zip(at["position"], gap, strict=False)],
                           textposition="outside", cliponaxis=False, textfont=dict(size=9.5, color=theme.TEXT_2, family=theme.MONO),
                           customdata=np.column_stack([at["compound"].astype(str), at["tyre_life"].fillna(-1)]),
                           hovertemplate="%{y}: %{customdata[0]} (age %{customdata[1]:.0f})<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(family=theme.MONO, size=10))
    fig.update_xaxes(title="Gap to leader (s)")
    status = str(at["track_status"].mode().iloc[0]) if at["track_status"].notna().any() else "1"
    flag = {"1": "green", "2": "yellow", "4": "SC", "5": "red", "6": "VSC", "7": "VSC ending"}
    label = next((v for k, v in flag.items() if k in status and k != "1"), "green")
    return theme.style(fig, height=max(320, 18 * len(at) + 40), margin=dict(l=50, r=90, t=10, b=34)), f"Lap {lap}/{n} · track {label}"


@callback(Output("rw-int", "disabled"), Output("rw-play-lbl", "children"), Input("rw-play", "n_clicks"), State("rw-int", "disabled"),
          prevent_initial_call=True)
def play(n: int | None, disabled: bool) -> Any:
    if not n:  # the button is re-inserted with n_clicks=0 whenever the body re-renders: never auto-start
        return True, "Play"
    return (not disabled), ("Play" if not disabled else "Pause")


@callback(Output("rw-lap", "value"), Output("rw-int", "disabled", allow_duplicate=True), Input("rw-int", "n_intervals"),
          State("rw-lap", "value"), State("rw-lap", "max"), prevent_initial_call=True)
def tick(_: int, lap: int | None, mx: int | None) -> Any:
    lap = int(lap or 1)
    if mx is None or lap >= mx:
        return no_update, True
    return lap + 1, False


@callback(Output("rw-export-dl", "data"), Input("rw-export", "n_clicks"), State("g-race", "value"), State("g-session", "value"),
          prevent_initial_call=True)
def export(_: int, race_id: str | None, session: str | None) -> Any:
    res = session_results(D.cat(), race_id, session or "R")
    return dcc.send_data_frame(res.to_csv, f"apex_{race_id}_{session or 'R'}_classification.csv", index=False) if not res.empty else no_update


def pace_figure(c: Any, race_id: str, session: str, codes: list[str], hl: list[str], accent: str) -> go.Figure:
    laps = c.laps(race_id, session)
    rep = representative_laps(laps) if not laps.empty else laps
    if rep.empty:
        return theme.empty_figure("No representative laps", 360)
    show = hl or codes[:10]
    fig = go.Figure()
    for code in show:
        g = rep[rep["driver_code"] == code]
        if g.empty:
            continue
        col = accent if code in hl else theme.CYAN_2
        fig.add_trace(go.Box(y=g["lap_time_s"], name=code, marker=dict(color=col, size=3), line=dict(color=col, width=1.2),
                             fillcolor="rgba(0,0,0,0)", boxpoints="outliers", hovertemplate=f"{code}: %{{y:.3f}} s<extra></extra>"))
    fig.update_yaxes(title="Lap time (s)")
    return theme.style(fig, height=360, showlegend=False, margin=dict(l=50, r=10, t=10, b=34))


@callback(Output("rw-pace", "figure"), Input("rw-drivers", "value"), State("g-race", "value"), State("g-session", "value"))
def pace(hl: list[str] | None, race_id: str | None, session: str | None) -> Any:
    c = D.cat()
    session = session or "R"
    res = session_results(c, race_id, session)
    codes = [x for x in res["driver_code"].tolist() if isinstance(x, str)] if not res.empty else []
    hl = hl or []
    lead = _codes(res).get(hl[0]) if hl else None
    accent = accent_for(c, "driver", lead, int(res["season"].iloc[0])) if lead and not res.empty else theme.CYAN
    return pace_figure(c, race_id, session, codes, hl, accent)
