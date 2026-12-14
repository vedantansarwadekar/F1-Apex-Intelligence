"""CHP-12 Championship Analytics - season-level title fight, constructors, teammates, qualifying, pit stops, DNFs, form.

Follows the header season slicer. Driver / constructor focus selectors cross-highlight every chart and drive the theme.
Replaces the former Historical Analytics page (all of its analyses are kept here or on the profile/circuit pages).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, ctx, dcc, html, no_update

from apex.analytics import historical as H
from apex.analytics.profiles import season_final_standings
from apex.dashboard import components as C
from apex.dashboard import data as D
from apex.dashboard import figures as F
from apex.dashboard import theme
from apex.dashboard.pages._common import accent_for, clicked, focus_dd, focus_id
from apex.dashboard.themes import team_accent

PAGE = "ch"


def _tab(label: str, value: str, children: list[Any]) -> dcc.Tab:
    return dcc.Tab(label=label, value=value, children=html.Div(children, className="stack", style={"paddingTop": "12px"}),
                   className="apex-tab", selected_className="apex-tab--selected")


def layout(state: dict[str, Any] | None = None) -> Any:
    state = state or {}
    c = D.cat()
    if not c.available():
        return C.empty_state("No data", "Load a dataset first (Settings).")
    seasons = D.season_options(c)
    drivers_all = D.driver_options_all(c)
    drv = state.get("driver_id") if state.get("focus") == "driver" else None
    con = state.get("constructor_id") if state.get("focus") == "constructor" else None
    return html.Div([
        C.filters(C.field("Focus driver (cross-highlight)", focus_dd("driver", PAGE, drivers_all, drv), "wide"),
                  C.field("Focus constructor", focus_dd("constructor", PAGE, D.constructor_options(c), con), "wide"),
                  html.Div(C.export_button("ch-export", "Export standings"), className="field")),
        C.note("Season follows the header slicer. Click any bar or line to focus that driver / team."),
        dcc.Tabs(value="drivers", className="apex-tabs", children=[
            _tab("Drivers' title", "drivers", [
                html.Div(id="ch-kpis"),
                html.Div([C.panel("Points progression", C.graph("ch-prog"), code="PRG",
                                  meta="Cumulative points as awarded (pre-1991 dropped scores not applied)"),
                          C.panel("Standings", C.graph("ch-dst"), code="STD", meta=html.Span(id="ch-dst-meta"))], className="grid g-3-2"),
                html.Div([C.panel("Championship position after each round", C.graph("ch-bump"), code="BMP", meta="Top 10 at season end"),
                          C.panel("Wins · podiums · poles", C.graph("ch-wpp"), code="WPP")], className="grid g2"),
                C.panel("Season summary", C.loading(html.Div(id="ch-dtable")), code="SUM"),
            ]),
            _tab("Constructors", "constructors", [
                html.Div([C.panel("Constructors' standings", C.graph("ch-cst"), code="CST"),
                          C.panel("Constructors' points progression", C.graph("ch-cprog"), code="CPG")], className="grid g2"),
                C.panel("Constructor season summary", C.loading(html.Div(id="ch-ctable")), code="CSM"),
            ]),
            _tab("Teammates & form", "teammates", [
                C.filters(C.field("Driver", C.dropdown("ch-t-driver", drivers_all, drv or (drivers_all[0]["value"] if drivers_all else None),
                                                       searchable=True), "wide"),
                          C.field("Season (blank = career)", C.dropdown("ch-t-season", seasons, None, clearable=True), "narrow")),
                html.Div([C.panel("Head-to-head vs teammates", C.loading(html.Div(id="ch-t-table")), code="H2H",
                                  meta="Exact binomial sign test (H0: 50/50); races count only when both cars finished"),
                          C.panel("Head-to-head share", C.graph("ch-t-fig"), code="H2S")], className="grid g2"),
                C.panel("Performance trend (5-race rolling average)", C.graph("ch-trend"), code="TRD", meta=html.Span(id="ch-trend-meta")),
            ]),
            _tab("Qualifying", "qualifying", [
                C.panel("Gap to pole (%) per driver", C.graph("ch-qgaps"), code="QGP", meta="Best of Q1/Q2/Q3 relative to pole, per race"),
                C.panel("Qualifying summary", C.loading(html.Div(id="ch-qtable")), code="QSM"),
            ]),
            _tab("Pit stops & DNFs", "pits", [
                html.Div([C.panel("Pit-lane time by team", C.graph("ch-pteam"), code="PTM", meta="Stops > 60 s excluded (red flags, repairs)"),
                          C.panel("Stops per driver per race", C.graph("ch-prace"), code="PRC")], className="grid g2"),
                C.panel("Retirements by cause and season", C.graph("ch-pdnf"), code="DNF",
                        meta="Jolpica records most recent retirements as 'Retired' (cause = other)"),
            ]),
            _tab("Consistency", "consistency", [
                C.panel("Mean finishing position with 95% bootstrap CI", C.graph("ch-kci"), code="CI",
                        meta="Classified finishes only; narrower interval = more consistent"),
                C.panel("Race lap-time consistency (CV of representative laps)", C.graph("ch-kcv"), code="CV"),
            ]),
        ]),
    ], className="stack")


# ------------------------------------------------------------------ focus via chart clicks
@callback(Output(focus_id("driver", PAGE), "value"), Input("ch-prog", "clickData"), Input("ch-dst", "clickData"),
          Input("ch-bump", "clickData"), Input("ch-wpp", "clickData"), prevent_initial_call=True)
def click_driver(*clicks: Any) -> Any:
    i = ["ch-prog", "ch-dst", "ch-bump", "ch-wpp"].index(ctx.triggered_id) if ctx.triggered_id else 0
    d = clicked(clicks[i])
    return d if d else no_update


@callback(Output(focus_id("constructor", PAGE), "value"), Input("ch-cst", "clickData"), Input("ch-cprog", "clickData"),
          prevent_initial_call=True)
def click_constructor(a: Any, b: Any) -> Any:
    k = clicked(a if ctx.triggered_id == "ch-cst" else b)
    return k if k else no_update


# ------------------------------------------------------------------ drivers' title
@callback(Output("ch-kpis", "children"), Output("ch-prog", "figure"), Output("ch-dst", "figure"), Output("ch-dst-meta", "children"),
          Output("ch-bump", "figure"), Output("ch-wpp", "figure"), Output("ch-dtable", "children"),
          Input("g-season", "value"), Input(focus_id("driver", PAGE), "value"))
def drivers_title(season: int | None, drv: str | None) -> Any:
    c = D.cat()
    e = theme.empty_figure("Select a season")
    if not season:
        return None, e, e, "", e, e, None
    res = c.results()
    sp = c.sprint_results()
    st = H.driver_standings(res, sp, season)
    if st.empty:
        return C.empty_state("No results for this season", str(season)), e, e, "", e, e, None
    accent = accent_for(c, "driver", drv, season) if drv else theme.CYAN
    official = season_final_standings(c, season, "driver")
    done = c.completed_races(season)
    total = len(c.races()[c.races()["season"] == season])
    complete = len(done) == total and total > 0
    use_official = complete and not official.empty and "source" in official and (official["source"] == "official").all()
    if use_official:  # official totals (pre-1991 seasons applied dropped scores)
        nm = res.drop_duplicates("driver_id").set_index("driver_id")
        st = official.assign(driver_name=official["driver_id"].map(nm["full_name"]),
                             driver_code=official["driver_id"].map(nm["driver_code"])).sort_values("rank").reset_index(drop=True)
    src = "official final standings (Jolpica)" if use_official else "computed from awarded points"
    lead, second = st.iloc[0], st.iloc[1] if len(st) > 1 else None
    r = res[res["season"] == season]
    winners = r[r["position_order"] == 1]
    q = c.qualifying()
    q = q[(q["season"] == season) & (q["position"] == 1)] if not q.empty else q
    poles = q.groupby("full_name").size().sort_values(ascending=False) if not q.empty else pd.Series(dtype=int)
    wins = winners.groupby("full_name").size().sort_values(ascending=False)
    kpis = C.kpi_strip([
        C.kpi("Champion" if complete else "Leader", lead["driver_name"] if "driver_name" in lead else lead["driver_id"],
              f"{lead['points']:g} pts", accent=True),
        C.kpi("Margin", f"{lead['points'] - second['points']:g} pts" if second is not None else "—",
              f"over {second['driver_name']}" if second is not None and "driver_name" in second else None),
        C.kpi("Rounds", f"{len(done)}/{total}", "season complete" if complete else "in progress"),
        C.kpi("Most wins", f"{wins.index[0]} ({wins.iloc[0]})" if not wins.empty else "—", None),
        C.kpi("Most poles", f"{poles.index[0]} ({poles.iloc[0]})" if not poles.empty else "—", "qualifying P1"),
        C.kpi("Different winners", str(winners["driver_id"].nunique()), f"in {len(winners)} races"),
    ])
    prog = H.points_progression(res, sp, season)
    if not prog.empty and "driver_code" in prog:
        prog["driver_code"] = prog["driver_code"].fillna(prog.get("driver_name", prog["driver_id"]))
    top_ids = st["driver_id"].head(6).tolist()
    fprog = F.points_progression(prog, drv, accent, top_ids, height=380)
    lab = "driver_name" if "driver_name" in st else "driver_id"
    fst = F.standings_bars(st, lab, "points", "driver_id", drv, accent, height=380, top=20)
    # bump chart
    bump = go.Figure()
    if not prog.empty:
        pv = prog.pivot_table(index="round", columns="driver_id", values="cumulative_points", aggfunc="last").ffill().fillna(0)
        rank = pv.rank(axis=1, ascending=False, method="first")
        top10 = st["driver_id"].head(10).tolist()
        cmap = theme.color_map(top10[:8])
        names = prog.drop_duplicates("driver_id").set_index("driver_id")["driver_code"]
        for k in top10:
            if k not in rank:
                continue
            col = (accent if k == drv else theme.MUTED_MARK) if drv else cmap.get(k, theme.MUTED)
            bump.add_trace(go.Scatter(x=rank.index, y=rank[k], mode="lines+markers", line=dict(color=col, width=3 if k == drv else 1.6),
                                      marker=dict(size=5, color=col), customdata=np.full(len(rank), k), showlegend=False,
                                      hovertemplate=f"{names.get(k, k)} after R%{{x}}: P%{{y:.0f}}<extra></extra>"))
            bump.add_annotation(x=rank.index[-1], y=rank[k].iloc[-1], text=str(names.get(k, k)), showarrow=False, xanchor="left",
                                xshift=6, font=dict(size=9.5, family=theme.MONO, color=col if (k == drv or not drv) else theme.MUTED))
        bump.update_yaxes(autorange="reversed", dtick=1, title="Position", showgrid=False)
        bump.update_xaxes(title="Round", dtick=2)
        bump = theme.style(bump, height=340, margin=dict(l=46, r=50, t=10, b=34))
    else:
        bump = theme.empty_figure("No points data")
    # wins / podiums / poles
    g = r.groupby(["driver_id", "full_name"]).agg(wins=("position_order", lambda s: (s == 1).sum()),
                                                  podiums=("position_order", lambda s: (s <= 3).sum())).reset_index()
    pc = q.groupby("driver_id").size() if not q.empty else pd.Series(dtype=int)
    g["poles"] = g["driver_id"].map(pc).fillna(0).astype(int)
    g = g[(g["podiums"] + g["poles"]) > 0].sort_values(["wins", "podiums"], ascending=False).head(12)
    fw = go.Figure()
    for i, (k, col) in enumerate((("wins", theme.AMBER), ("podiums", theme.series_color(0)), ("poles", theme.series_color(2)))):
        fw.add_trace(go.Bar(x=g["full_name"], y=g[k], name=k.title(), marker=dict(color=col, opacity=[1 if (not drv or d == drv) else 0.35 for d in g["driver_id"]]),
                            customdata=g["driver_id"], hovertemplate=f"%{{x}}: %{{y}} {k}<extra></extra>", offsetgroup=i))
    fw = theme.style(fw, height=340, barmode="group", margin=dict(l=40, r=10, t=10, b=80))
    summ = H.driver_season_summary(r, c.qualifying()).sort_values("points", ascending=False)
    summ = summ.rename(columns={"points": "race_points"})  # Grand Prix points only; standings above include sprints
    cols = [k for k in ("driver_name", "constructor_name", "races", "race_points", "wins", "podiums", "poles", "avg_finish", "avg_grid",
                        "avg_positions_gained", "dnfs", "dnf_rate", "finish_std") if k in summ]
    tbl = C.table(summ, columns=cols, formats={"race_points": "g", "avg_finish": ".2f", "avg_grid": ".2f", "avg_positions_gained": "+.2f",
                                               "dnf_rate": ".0%", "finish_std": ".2f"}, page_size=10,
                  highlight=("driver_name", summ.loc[summ["driver_id"] == drv, "driver_name"].iloc[0]) if drv and (summ["driver_id"] == drv).any() else None)
    return kpis, fprog, fst, f"Standings {src}", bump, fw, tbl


# ------------------------------------------------------------------ constructors
@callback(Output("ch-cst", "figure"), Output("ch-cprog", "figure"), Output("ch-ctable", "children"), Input("g-season", "value"),
          Input(focus_id("constructor", PAGE), "value"))
def constructors_tab(season: int | None, con: str | None) -> Any:
    c = D.cat()
    if not season:
        e = theme.empty_figure("Select a season")
        return e, e, None
    res = c.results()
    st = H.constructor_standings(res, c.sprint_results(), season)
    if st.empty:
        e = theme.empty_figure("No results")
        return e, e, None
    accent = team_accent(con) if con else theme.CYAN
    d = st.iloc[::-1]
    cols = [team_accent(k) if (not con or k == con) else theme.MUTED_MARK for k in d["constructor_id"]]
    f1 = go.Figure(go.Bar(x=d["points"], y=d["constructor_name"], orientation="h", marker=dict(color=cols),
                          text=d["points"].map(lambda v: f"{v:g}"), textposition="outside", cliponaxis=False,
                          textfont=dict(color=theme.TEXT_2, size=10.5), customdata=d[["constructor_id"]].to_numpy(),
                          hovertemplate="%{y}: %{x:g} pts<br><i>click to focus</i><extra></extra>"))
    f1.update_yaxes(showgrid=False)
    f1 = theme.style(f1, height=380, margin=dict(l=130, r=40, t=10, b=34))
    prog = H.points_progression(res, c.sprint_results(), season, by="constructor_id")
    names = res.drop_duplicates("constructor_id").set_index("constructor_id")["constructor_name"]
    f2 = go.Figure()
    for k in st["constructor_id"]:
        g = prog[prog["constructor_id"] == k]
        if g.empty:
            continue
        on = not con or k == con
        col = team_accent(k) if on else theme.MUTED_MARK
        f2.add_trace(go.Scatter(x=g["round"], y=g["cumulative_points"], mode="lines", line=dict(color=col, width=3 if k == con else 1.6),
                                customdata=np.full(len(g), k), showlegend=False,
                                hovertemplate=f"{names.get(k, k)}: %{{y:g}} pts<extra></extra>"))
        last = g.iloc[-1]
        f2.add_annotation(x=last["round"], y=last["cumulative_points"], text=str(names.get(k, k)), showarrow=False, xanchor="left", xshift=5,
                          font=dict(size=9.5, color=accent if k == con else theme.TEXT_2))
    f2.update_xaxes(title="Round")
    f2.update_yaxes(title="Points")
    f2 = theme.style(f2, height=380, margin=dict(l=50, r=100, t=10, b=34))
    summ = H.constructor_season_summary(res[res["season"] == season]).sort_values("points", ascending=False)
    tbl = C.table(summ, columns=["constructor_name", "entries", "points", "wins", "podiums", "avg_finish", "dnf_rate", "mechanical_dnf_rate"],
                  formats={"points": "g", "avg_finish": ".2f", "dnf_rate": ".0%", "mechanical_dnf_rate": ".0%"},
                  highlight=("constructor_name", names.get(con)) if con else None)
    return f1, f2, tbl


# ------------------------------------------------------------------ teammates & form
@callback(Output("ch-t-driver", "value"), Input(focus_id("driver", PAGE), "value"), prevent_initial_call=True)
def sync_teammate_driver(drv: str | None) -> Any:
    return drv if drv else no_update


@callback(Output("ch-t-table", "children"), Output("ch-t-fig", "figure"), Input("ch-t-driver", "value"), Input("ch-t-season", "value"))
def teammates_tab(driver: str | None, season: int | None) -> Any:
    c = D.cat()
    if not driver:
        return None, theme.empty_figure("Select a driver")
    h = H.teammate_head_to_head(c.results(), c.qualifying(), driver, season)
    if h.empty:
        return C.empty_state("No teammate data", "No shared races found."), theme.empty_figure("No data")
    tbl = C.table(h, columns=["teammate_name", "seasons", "races_together", "race_wins", "race_comparisons", "race_p_value",
                              "quali_wins", "quali_comparisons", "quali_p_value"], formats={"race_p_value": ".3f", "quali_p_value": ".3f"})
    h = h.sort_values("races_together", ascending=True).tail(10)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=h["teammate_name"], x=h["race_wins"] / h["race_comparisons"].replace(0, np.nan), orientation="h", name="Race",
                         marker=dict(color=theme.series_color(0)), hovertemplate="%{y}: ahead in %{x:.0%} of races<extra></extra>"))
    fig.add_trace(go.Bar(y=h["teammate_name"], x=h["quali_wins"] / h["quali_comparisons"].replace(0, np.nan), orientation="h",
                         name="Qualifying", marker=dict(color=theme.series_color(1)),
                         hovertemplate="%{y}: ahead in %{x:.0%} of qualifyings<extra></extra>"))
    fig.add_vline(x=0.5, line=dict(color=theme.MUTED, width=1))
    fig.update_xaxes(range=[0, 1], tickformat=".0%", title="Share of head-to-heads won by selected driver")
    fig.update_yaxes(showgrid=False)
    return tbl, theme.style(fig, height=max(240, 60 + 50 * len(h)), barmode="group", bargap=0.3, margin=dict(l=140, r=16, t=30, b=44))


@callback(Output("ch-trend", "figure"), Output("ch-trend-meta", "children"), Input("ch-t-driver", "value"))
def driver_trend(driver: str | None) -> Any:
    c = D.cat()
    if not driver:
        return theme.empty_figure("Select a driver"), ""
    tr = H.performance_trend(c.results(), driver)
    d = tr["data"]
    if d.empty:
        return theme.empty_figure("No results"), ""
    accent = accent_for(c, "driver", driver)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["race_index"], y=d["position_order"], mode="markers", name="Race result",
                             marker=dict(color=theme.OTHER, size=6, line=dict(width=0)), customdata=d[["season", "race_name", "status"]].to_numpy(),
                             hovertemplate="%{customdata[0]} %{customdata[1]}: P%{y} (%{customdata[2]})<extra></extra>"))
    fig.add_trace(go.Scatter(x=d["race_index"], y=d["rolling_finish"], mode="lines", name="5-race average",
                             line=dict(color=accent, width=2), hovertemplate="avg P%{y:.1f}<extra></extra>"))
    starts = d.groupby("season")["race_index"].min()
    step = max(1, len(starts) // 14)
    for i, (s, x) in enumerate(starts.items()):
        fig.add_vline(x=x - 0.5, line=dict(color=theme.GRID, width=1))
        if i % step == 0:
            fig.add_annotation(x=x, y=1.04, yref="paper", text=str(s), showarrow=False, xanchor="left", font=dict(color=theme.MUTED, size=10))
    fig.update_yaxes(autorange="reversed", title="Classified position")
    fig.update_xaxes(title="Career race #")
    meta = (f"Last 20 races trend: {tr['slope_per_race']:+.3f} positions/race (p = {tr['p_value']:.3f}; negative = improving)"
            if tr["slope_per_race"] == tr["slope_per_race"] else "")
    return theme.style(fig, height=320), meta


# ------------------------------------------------------------------ qualifying
@callback(Output("ch-qgaps", "figure"), Output("ch-qtable", "children"), Input("g-season", "value"), Input(focus_id("driver", PAGE), "value"))
def quali_tab(season: int | None, drv: str | None) -> Any:
    c = D.cat()
    q = c.qualifying()
    if not season or q.empty or not (q["season"] == season).any():
        return theme.empty_figure("No qualifying data for this season (Jolpica: 1994+)"), None
    gaps = H.qualifying_gaps(q, season)
    summ = H.qualifying_summary(q, season)
    accent = accent_for(c, "driver", drv, season) if drv else theme.CYAN_2
    fig = go.Figure()
    for did in summ["driver_id"]:
        g = gaps[gaps["driver_id"] == did]
        col = accent if did == drv else (theme.MUTED_MARK if drv else theme.series_color(0))
        fig.add_trace(go.Box(y=g["gap_to_pole_pct"], name=str(g["code"].iloc[0]) if not g.empty else did, marker=dict(color=col, size=4),
                             line=dict(color=col, width=1.5), fillcolor="rgba(0,0,0,0)", boxpoints="outliers", showlegend=False,
                             hovertemplate="%{y:.2f}%<extra></extra>"))
    fig.update_yaxes(title="Gap to pole (%)", rangemode="tozero")
    tbl = C.table(summ, columns=["driver_name", "sessions", "avg_position", "poles", "q3_appearances", "median_gap_to_pole_pct"],
                  formats={"avg_position": ".2f", "median_gap_to_pole_pct": ".3f"})
    return theme.style(fig, height=360), tbl


# ------------------------------------------------------------------ pit stops & DNFs
@callback(Output("ch-pteam", "figure"), Output("ch-prace", "figure"), Output("ch-pdnf", "figure"), Input("g-season", "value"))
def pits_tab(season: int | None) -> Any:
    c = D.cat()
    res = c.results()
    ps = H.pitstop_summary(c.pit_stops(), res, season)
    if ps["stops"].empty:
        f1 = f2 = theme.empty_figure("No pit-stop data for this season (Jolpica pit data: 2014+ ingested)")
    else:
        stops = ps["stops"]
        f1 = go.Figure()
        for team in ps["by_team"]["constructor_name"]:
            g = stops[stops["constructor_name"] == team]
            col = team_accent(g["constructor_id"].iloc[0]) if not g.empty else theme.series_color(0)
            f1.add_trace(go.Box(x=g["duration_s"], name=team, orientation="h", marker=dict(color=col, size=3), line=dict(color=col, width=1.5),
                                fillcolor="rgba(0,0,0,0)", showlegend=False, boxpoints="outliers", hovertemplate="%{x:.2f} s<extra></extra>"))
        f1.update_xaxes(title="Pit-lane duration (s)")
        f1.update_yaxes(autorange="reversed", showgrid=False)
        f1 = theme.style(f1, height=400, margin=dict(l=130, r=16, t=16, b=44))
        pr = ps["per_race"]
        f2 = go.Figure(go.Bar(x=pr["round"], y=pr["stops_per_driver"], marker=dict(color=theme.series_color(0)),
                              customdata=pr[["race_name", "stops"]].to_numpy(),
                              hovertemplate="R%{x} %{customdata[0]}: %{y:.2f} stops/driver (%{customdata[1]} total)<extra></extra>"))
        f2.update_xaxes(title="Round", dtick=2)
        f2.update_yaxes(title="Stops per driver")
        f2 = theme.style(f2, height=400)
    br = H.dnf_breakdown(res)
    if season:
        br = br[br["season"].between(season - 15, season)]
    cats = [k for k in ("mechanical", "accident", "collision", "other", "disqualified") if k in br.columns]
    f3 = go.Figure()
    for i, k in enumerate(cats):
        f3.add_trace(go.Bar(x=br["season"], y=br[k], name=k, marker=dict(color=theme.series_color(i)), hovertemplate=f"{k}: %{{y}}<extra></extra>"))
    f3.update_xaxes(title="Season (selected and previous 15)", dtick=1)
    f3.update_yaxes(title="Results")
    return f1, f2, theme.style(f3, height=340, barmode="stack", bargap=0.3)


# ------------------------------------------------------------------ consistency
@callback(Output("ch-kci", "figure"), Output("ch-kcv", "figure"), Input("g-season", "value"), Input(focus_id("driver", PAGE), "value"))
def consistency_tab(season: int | None, drv: str | None) -> Any:
    c = D.cat()
    if not season:
        e = theme.empty_figure("Select a season")
        return e, e
    cons = H.driver_consistency(c.results(), season)
    if cons.empty:
        e = theme.empty_figure("No classified finishes")
        return e, e
    cons = cons[cons["finishes"] >= 3].head(24)
    accent = accent_for(c, "driver", drv, season) if drv else theme.series_color(0)
    cols = [accent if (not drv or d == drv) else theme.MUTED_MARK for d in cons["driver_id"]]
    fig = go.Figure(go.Scatter(
        x=cons["mean_finish"], y=cons["driver_code"].fillna(cons["driver_name"]), mode="markers", marker=dict(color=cols, size=9),
        error_x=dict(type="data", symmetric=False, array=cons["ci_high"] - cons["mean_finish"], arrayminus=cons["mean_finish"] - cons["ci_low"],
                     color=theme.AXIS, thickness=1.5, width=0),
        customdata=cons[["driver_name", "finishes", "std_finish", "ci_low", "ci_high"]].to_numpy(),
        hovertemplate="%{customdata[0]}: mean P%{x:.2f} (95% CI %{customdata[3]:.1f}-%{customdata[4]:.1f}), "
                      "%{customdata[1]} finishes, sd %{customdata[2]:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title="Mean classified position")
    fig = theme.style(fig, height=520, margin=dict(l=56, r=16, t=16, b=44))
    laps = c.laps()
    lr = laps[laps["race_id"].str.startswith(str(season))] if not laps.empty else laps
    cv = H.lap_time_consistency(lr) if not lr.empty else pd.DataFrame()
    if cv.empty:
        f2 = theme.empty_figure("No lap timing for this season (OpenF1: 2023+)")
    else:
        agg = cv.groupby("driver_code").agg(cv=("cv_pct", "median"), races=("race_id", "nunique")).reset_index()
        agg = agg[agg["races"] >= 2].sort_values("cv")
        f2 = go.Figure(go.Bar(x=agg["driver_code"], y=agg["cv"], marker=dict(color=theme.series_color(0)), customdata=agg[["races"]].to_numpy(),
                              hovertemplate="%{x}: median CV %{y:.2f}% over %{customdata[0]} races<extra></extra>"))
        f2.update_yaxes(title="Lap-time CV (%)")
        f2 = theme.style(f2, height=320)
    return fig, f2


@callback(Output("ch-export-dl", "data"), Input("ch-export", "n_clicks"), State("g-season", "value"), prevent_initial_call=True)
def export(_: int, season: int | None) -> Any:
    if not season:
        return no_update
    c = D.cat()
    st = H.driver_standings(c.results(), c.sprint_results(), season)
    return dcc.send_data_frame(st.to_csv, f"apex_{season}_driver_standings.csv", index=False)
