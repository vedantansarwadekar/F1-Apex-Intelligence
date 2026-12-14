"""CON-04 Constructor Profiles - team intelligence: identity, history, drivers, dominance and driver movement."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import ALL, Input, Output, callback, ctx, html, no_update

from apex.analytics import historical as H
from apex.analytics.profiles import constructor_history, driver_movement
from apex.dashboard import components as C
from apex.dashboard import data as D
from apex.dashboard import theme
from apex.dashboard.pages._common import focus_dd, focus_id
from apex.dashboard.themes import rgba, team_accent, team_colors

PAGE = "cp"


def layout(state: dict[str, Any]) -> Any:
    c = D.cat()
    if not c.available():
        return C.empty_state("No data", "Load a dataset first (Settings).")
    opts = D.constructor_options(c)
    con = state.get("constructor_id")
    if not con:
        season = state.get("season") or D.latest_season(c)
        cs = H.constructor_standings(c.results(), c.sprint_results(), season) if season else pd.DataFrame()
        con = str(cs.iloc[0]["constructor_id"]) if not cs.empty else (opts[0]["value"] if opts else None)
    return html.Div([
        C.filters(C.field("Constructor", focus_dd("constructor", PAGE, opts, con, clearable=False), "wide"),
                  C.field("Season context", C.dropdown("cp-season", [], None), "narrow")),
        html.Div(id="cp-hero"),
        C.panel("Drivers · selected season · click to open the driver profile", html.Div(id="cp-drivers"), code="DRV"),
        C.panel("Team timeline · click a season", html.Div(id="cp-timeline"), code="TLN"),
        html.Div([C.panel("Championship position", C.graph("cp-champ"), code="CHP", meta="Official constructors' standings (1958+)"),
                  C.panel("Wins & podiums by season", C.graph("cp-wins"), code="WIN")], className="grid g2"),
        html.Div([C.panel("Driver contribution · all-time points with the team", C.graph("cp-tree"), code="CTB"),
                  C.panel("Season points battle", C.graph("cp-battle"), code="BTL", meta="vs the top rivals of the selected season")],
                 className="grid g2"),
        html.Div([C.panel("Team performance heatmap", C.graph("cp-heat"), code="HMP", meta="Best classified finish per round"),
                  C.panel("Dominance · share of season wins", C.graph("cp-dom"), code="DOM", meta="This team vs the season's best rival")],
                 className="grid g-3-2"),
        html.Div([C.panel("Driver movement", C.graph("cp-sankey"), code="MOV", meta="Previous team → this team → next team"),
                  C.panel("Team-driver network", C.graph("cp-net"), code="NET", meta="Drivers and the other teams they raced for")],
                 className="grid g2"),
    ], className="stack")


@callback(Output("cp-season", "options"), Output("cp-season", "value"), Input(focus_id("constructor", PAGE), "value"),
          Input("g-season", "value"))
def seasons(con: str | None, gseason: int | None) -> Any:
    if not con:
        return [], None
    res = D.cat().results()
    ss = sorted(res.loc[res["constructor_id"] == con, "season"].unique(), reverse=True)
    return [{"label": str(int(s)), "value": int(s)} for s in ss], (gseason if gseason in ss else (int(ss[0]) if ss else None))


@callback(Output("cp-season", "value", allow_duplicate=True), Input({"type": "cp-tl", "season": ALL}, "n_clicks"),
          prevent_initial_call=True)
def season_click(_: list[Any]) -> Any:
    t = ctx.triggered_id
    if not t or not ctx.triggered or not ctx.triggered[0]["value"]:
        return no_update
    return int(t["season"])


@callback(Output("cp-hero", "children"), Output("cp-drivers", "children"), Output("cp-timeline", "children"),
          Output("cp-champ", "figure"), Output("cp-wins", "figure"), Output("cp-tree", "figure"), Output("cp-battle", "figure"),
          Output("cp-heat", "figure"), Output("cp-dom", "figure"), Output("cp-sankey", "figure"), Output("cp-net", "figure"),
          Input(focus_id("constructor", PAGE), "value"), Input("cp-season", "value"))
def render(con: str | None, season: int | None) -> Any:
    c = D.cat()
    e = theme.empty_figure("Select a constructor")
    if not con:
        return None, None, None, e, e, e, e, e, e, e, e
    h = constructor_history(c, con)
    if not h:
        return C.empty_state("No results", con), None, None, e, e, e, e, e, e, e, e
    ss, races, drivers, tot, info = h["seasons"], h["races"], h["drivers"], h["totals"], h["info"]
    season = season if season in set(ss["season"]) else int(ss["season"].max())
    accent, cols = team_accent(con), team_colors(con)
    srow = ss[ss["season"] == season].iloc[0]
    hero = html.Div([
        html.Div(html.Div(cols.get("monogram", "?"), className="mono"), className="portrait",
                 style={"background": f"linear-gradient(160deg, {rgba(accent, 0.35)}, #0B111B)"}),
        html.Div([html.H2([html.Span(info.get("nationality") or "", className="first"), info.get("name", con)], className="hero-name"),
                  html.Div([html.Span(["Era ", html.B(f"{tot['first_season']}–{tot['last_season']}")]),
                            html.Span(["Seasons ", html.B(str(tot["seasons"]))]), html.Span(["Starts ", html.B(str(tot["starts"]))]),
                            html.Span(["Selected ", html.B(str(season))])], className="hero-meta"),
                  html.Div([C.team_mark(cols.get("monogram", "?"), accent),
                            html.Span(f"{season}: P{int(srow['champ_pos'])} in the championship ({srow['champ_source']})"
                                      if pd.notna(srow["champ_pos"]) else f"{season}: championship position unavailable",
                                      style={"marginLeft": "8px"})],
                           className="row", style={"marginTop": "12px"}),
                  html.Div("Team colours approximate public livery identity (configs/themes.yaml); no official logos are used.",
                           className="credit")]),
        html.Div([_stat(tot["titles"], "Constructors' titles"), _stat(tot["wins"], "Wins"), _stat(tot["podiums"], "Podiums"),
                  _stat(tot["poles"], "Pole positions"), _stat(f"{tot['points']:,.0f}", "Points"), _stat(int(srow["wins"]), f"Wins {season}")],
                 className="hero-stats"),
    ], className="hero")

    sd = races[races["season"] == season].groupby(["driver_id", "full_name", "driver_code"], dropna=False).agg(
        points=("points", "sum"), starts=("race_id", "nunique"), wins=("win", "sum"), best=("position", "min")).reset_index()
    sd = sd.sort_values("points", ascending=False)
    cards = [C.driver_card({"type": "drill", "kind": "driver", "id": x.driver_id}, x.full_name,
                           f"{x.points:g} pts · {int(x.starts)} starts · {int(x.wins)} wins · best P{C.fmt(x.best, '.0f')}",
                           D.driver_image(c, x.driver_id)[0], accent) for x in sd.itertuples()]
    tl = [html.Button([html.Div(str(int(r.season)), className="tl-year"),
                       html.Div((f"P{int(r.champ_pos)}" + ("" if r.season_complete else " (live)")) if pd.notna(r.champ_pos) else "—",
                                className="tl-pos champ" if r.champion else "tl-pos"),
                       html.Div(f"{r.points:g} pts · {int(r.wins)}W", className="tl-pos"),
                       html.Div(r.drivers, className="tl-team")], id={"type": "cp-tl", "season": int(r.season)}, n_clicks=0,
                      className="tl-season sel" if r.season == season else "tl-season",
                      style={"--team": accent, "minWidth": "120px"}) for r in ss.itertuples()]

    yrs = ss["season"].astype(int)
    full = ss.set_index("season").reindex(range(int(yrs.min()), int(yrs.max()) + 1))  # NaN rows break lines at gaps
    fch = go.Figure(go.Scatter(x=full.index, y=full["champ_pos"], mode="lines", line=dict(color=accent, width=1.5),
                               connectgaps=False, hoverinfo="skip", showlegend=False))
    fch.add_trace(go.Scatter(x=yrs, y=ss["champ_pos"], mode="markers", showlegend=False,
                               marker=dict(size=8, color=[theme.AMBER if ch else accent for ch in ss["champion"]],
                                           symbol=["circle" if d else "circle-open" for d in ss["season_complete"]],
                                           line=dict(width=2, color=accent)),
                               customdata=ss[["champ_source"]].to_numpy(),
                               hovertemplate="%{x}: P%{y} (%{customdata[0]})<extra></extra>"))
    fch.update_yaxes(autorange="reversed", title="Final position (hollow = in progress)")
    fw = go.Figure([go.Bar(x=yrs, y=ss["podiums"] - ss["wins"], name="Other podiums", marker=dict(color=theme.series_color(0))),
                    go.Bar(x=yrs, y=ss["wins"], name="Wins", marker=dict(color=theme.AMBER))])
    fw.update_yaxes(title="Results")
    dtop = drivers.sort_values("points", ascending=False).head(24)
    ftree = go.Figure(go.Treemap(labels=dtop["full_name"], parents=[""] * len(dtop), values=dtop["points"].clip(lower=0.1),
                                 customdata=dtop[["seasons", "wins", "starts"]].to_numpy(),
                                 marker=dict(colors=[rgba(accent, 0.25 + 0.6 * v / max(dtop["points"].max(), 1)) for v in dtop["points"]],
                                             line=dict(color=theme.SURFACE, width=2)),
                                 textfont=dict(family=theme.DISPLAY, color=theme.TEXT),
                                 hovertemplate="%{label}<br>%{value:,.0f} pts · %{customdata[1]} wins · %{customdata[2]} starts"
                                               "<br>%{customdata[0]}<extra></extra>"))
    res = c.results()
    prog = H.points_progression(res, c.sprint_results(), season, by="constructor_id")
    st = H.constructor_standings(res, c.sprint_results(), season)
    rivals = [x for x in st["constructor_id"].head(4).tolist() if x != con][:3]
    fb = go.Figure()
    names = res.drop_duplicates("constructor_id").set_index("constructor_id")["constructor_name"]
    for k in [con] + rivals:
        g = prog[prog["constructor_id"] == k]
        if g.empty:
            continue
        col = accent if k == con else theme.MUTED_MARK
        fb.add_trace(go.Scatter(x=g["round"], y=g["cumulative_points"], mode="lines", name=names.get(k, k),
                                line=dict(color=col, width=3 if k == con else 1.5), hovertemplate=f"{names.get(k, k)}: %{{y:g}}<extra></extra>"))
        last = g.iloc[-1]
        fb.add_annotation(x=last["round"], y=last["cumulative_points"], text=names.get(k, k), showarrow=False, xanchor="left", xshift=4,
                          font=dict(size=9.5, color=col if k == con else theme.TEXT_2))
    fb.update_xaxes(title="Round")
    mat = races.pivot_table(index="season", columns="round", values="position", aggfunc="min")
    fh = go.Figure(go.Heatmap(z=mat.to_numpy(), x=[f"R{int(r)}" for r in mat.columns], y=[f"’{int(s) % 100:02d}" if len(mat) > 30 else str(int(s))
                                                                                          for s in mat.index],
                              colorscale=theme.SEQ_SCALE, reversescale=True, zmin=1, zmax=20, xgap=1, ygap=1,
                              colorbar=dict(thickness=8, outlinewidth=0, tickfont=dict(color=theme.MUTED, size=9)),
                              hovertemplate="%{y} %{x}: best P%{z}<extra></extra>"))
    fh.update_yaxes(autorange="reversed", tickfont=dict(family=theme.MONO, size=9.5), type="category")
    wins_by = res[res["position_order"] == 1].groupby(["season", "constructor_id"]).size().unstack(fill_value=0)
    share = wins_by.div(wins_by.sum(axis=1), axis=0)
    seasons_c = list(range(int(yrs.min()), int(yrs.max()) + 1))
    raced = set(ss["season"])
    sh = share.reindex(seasons_c)
    mine = (sh[con] if con in sh else pd.Series(np.nan, index=seasons_c)).where(sh.index.isin(raced))
    mine = mine.where(~(mine.isna() & sh.index.isin(raced)), 0.0)  # raced but never won -> 0, not missing
    best_other = sh.drop(columns=[con], errors="ignore").max(axis=1).where(sh.index.isin(raced))
    fdm = go.Figure([go.Scatter(x=seasons_c, y=mine, mode="lines+markers", name=info.get("name", con), line=dict(color=accent, width=2.5),
                                hovertemplate="%{x}: %{y:.0%} of wins<extra></extra>"),
                     go.Scatter(x=seasons_c, y=best_other, mode="lines", name="Best rival", line=dict(color=theme.MUTED, width=1.5),
                                hovertemplate="%{x}: best rival %{y:.0%}<extra></extra>")])
    fdm.update_yaxes(tickformat=".0%", range=[0, 1], title="Share of season wins")
    mv = driver_movement(c, con)
    fs = _sankey(mv, con, info.get("name", con), names, accent)
    fn = _network(c, con, info.get("name", con), drivers, names, accent)
    for f, hgt in ((fch, 250), (fw, 250), (fb, 300), (fdm, 300)):
        theme.style(f, height=hgt, margin=dict(l=46, r=70, t=24, b=34), barmode="stack")
    theme.style(ftree, height=300, margin=dict(l=4, r=4, t=4, b=4))
    theme.style(fh, height=max(260, 16 * len(mat) + 60), margin=dict(l=50, r=10, t=10, b=34))
    return hero, html.Div(cards, className="cards"), html.Div(tl, className="timeline"), fch, fw, ftree, fb, fh, fdm, fs, fn


def _stat(v: Any, label: str) -> html.Div:
    return html.Div([html.Div(f"{v:,}" if isinstance(v, (int, np.integer)) else str(v), className="v"),
                     html.Div(label, className="l")], className="hero-stat")


def _sankey(mv: pd.DataFrame, con: str, con_name: str, names: pd.Series, accent: str) -> go.Figure:
    if mv.empty:
        return theme.empty_figure("No driver movement data", 320)
    prev = mv["prev"].map(lambda k: names.get(k, k))
    nxt = mv["next"].map(lambda k: names.get(k, k))
    left = [f"← {p}" for p in prev.value_counts().index]
    right = [f"{n} →" for n in nxt.value_counts().index]
    labels = left + [con_name] + right
    idx = {lab: i for i, lab in enumerate(labels)}
    mid = idx[con_name]
    src, tgt, val = [], [], []
    for p, n in prev.value_counts().items():
        src.append(idx[f"← {p}"]), tgt.append(mid), val.append(n)
    for n, v in nxt.value_counts().items():
        src.append(mid), tgt.append(idx[f"{n} →"]), val.append(v)
    colors = [theme.MUTED_MARK] * len(left) + [accent] + [theme.CYAN_2] * len(right)
    fig = go.Figure(go.Sankey(node=dict(label=labels, color=colors, pad=10, thickness=12, line=dict(width=0)),
                              link=dict(source=src, target=tgt, value=val, color=rgba(accent, 0.25)),
                              textfont=dict(color=theme.TEXT_2, size=10)))
    return theme.style(fig, height=max(320, 14 * max(len(left), len(right))), margin=dict(l=8, r=8, t=8, b=8))


def _network(c: Any, con: str, con_name: str, drivers: pd.DataFrame, names: pd.Series, accent: str) -> go.Figure:
    res = c.results()
    drv = drivers.sort_values("points", ascending=False).head(18)
    if drv.empty:
        return theme.empty_figure("No drivers", 320)
    other = res[res["driver_id"].isin(drv["driver_id"]) & (res["constructor_id"] != con)].groupby(["driver_id", "constructor_id"]).size()
    teams = sorted({t for _, t in other.index})[:20]
    n_d, n_t = len(drv), len(teams)
    ang_d = np.linspace(0, 2 * np.pi, n_d, endpoint=False)
    ang_t = np.linspace(0, 2 * np.pi, max(n_t, 1), endpoint=False) + 0.1
    pos = {"__c": (0.0, 0.0)}
    for a, d in zip(ang_d, drv["driver_id"], strict=False):
        pos[d] = (np.cos(a), np.sin(a))
    for a, t in zip(ang_t, teams, strict=False):
        pos[f"t:{t}"] = (2.0 * np.cos(a), 2.0 * np.sin(a))
    ex, ey = [], []
    for d in drv["driver_id"]:
        ex += [0, pos[d][0], None]
        ey += [0, pos[d][1], None]
    ox, oy = [], []
    for (d, t), _n in other.items():
        if t in teams:
            ox += [pos[d][0], pos[f"t:{t}"][0], None]
            oy += [pos[d][1], pos[f"t:{t}"][1], None]
    fig = go.Figure([
        go.Scatter(x=ex, y=ey, mode="lines", line=dict(color=rgba(accent, 0.5), width=1.5), hoverinfo="skip", showlegend=False),
        go.Scatter(x=ox, y=oy, mode="lines", line=dict(color="rgba(130,148,168,0.25)", width=1), hoverinfo="skip", showlegend=False),
        go.Scatter(x=[0], y=[0], mode="markers+text", text=[con_name], textposition="bottom center",
                   marker=dict(size=26, color=accent, symbol="hexagon"), textfont=dict(color=theme.TEXT, family=theme.DISPLAY),
                   hoverinfo="skip", showlegend=False),
        go.Scatter(x=[pos[d][0] for d in drv["driver_id"]], y=[pos[d][1] for d in drv["driver_id"]], mode="markers+text",
                   text=drv["driver_code"].fillna(drv["full_name"]), textposition="top center",
                   marker=dict(size=10, color=theme.TEXT_2), textfont=dict(color=theme.TEXT_2, size=9, family=theme.MONO),
                   customdata=drv[["full_name", "seasons", "points"]].to_numpy(),
                   hovertemplate="%{customdata[0]} (%{customdata[1]}): %{customdata[2]:,.0f} pts<extra></extra>", showlegend=False),
        go.Scatter(x=[pos[f"t:{t}"][0] for t in teams], y=[pos[f"t:{t}"][1] for t in teams], mode="markers+text",
                   text=[names.get(t, t) for t in teams], textposition="top center",
                   marker=dict(size=9, color=[team_accent(t) for t in teams], symbol="diamond"),
                   textfont=dict(color=theme.MUTED, size=9), hoverinfo="skip", showlegend=False),
    ])
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    return theme.style(fig, height=360, margin=dict(l=4, r=4, t=4, b=4))
