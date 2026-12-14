"""CIR-05 Circuit Intelligence - real geometry (MultiViewer), history, predictability, neutralisations and records.

Definitions shown in the UI:
* Track length: length of the MultiViewer circuit polyline (approximate; DERIVED).
* Turns: number of numbered corners in the MultiViewer corner list.
* Lap record: fastest race lap present in the dataset (Jolpica, published 2004+) - not the official FIA lap record.
* Unpredictability: 1 - Spearman correlation between grid and classified order of a race.
* Overtaking: mean absolute position change per car per clean green-flag lap (OpenF1 lap data, 2023+).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, dcc, html, no_update
from scipy import stats

from apex.analytics.profiles import circuit_profile
from apex.dashboard import components as C
from apex.dashboard import data as D
from apex.dashboard import figures as F
from apex.dashboard import theme
from apex.dashboard.pages._common import clicked, drill_btn, focus_dd, focus_id
from apex.dashboard.themes import circuit_xy, team_accent, track_length_m
from apex.utils.paths import get_paths

PAGE = "ci"
LAYERS = [{"label": "Turns", "value": "turns"}, {"label": "Marshal sectors", "value": "sectors"},
          {"label": "Speed (measured)", "value": "speed"}]


def layout(state: dict[str, Any]) -> Any:
    c = D.cat()
    if not c.available():
        return C.empty_state("No data", "Load a dataset first (Settings).")
    opts = D.circuit_options(c)
    cid = state.get("circuit_id") if state.get("focus") == "circuit" else None
    if not cid:
        row = D.race_row(c, state.get("race_id"))
        cid = str(row["circuit_id"]) if row is not None else (opts[0]["value"] if opts else None)
    return html.Div([
        dcc.Store(id="cir-hl"),
        C.filters(C.field("Circuit", focus_dd("circuit", PAGE, opts, cid, clearable=False), "wide"),
                  C.field("Map layer", C.radio("cir-layer", LAYERS, "turns", seg=True))),
        html.Div(id="cir-hero"),
        html.Div(id="cir-kpis"),
        html.Div([C.panel("Circuit map · MultiViewer geometry · click a turn", C.graph("cir-map"), code="MAP", meta=html.Span(id="cir-map-meta")),
                  html.Div([C.panel("Corner detail", html.Div(id="cir-corner", children=C.note("Click a turn on the map.")), code="CRN"),
                            C.panel("Fastest race lap by season", C.graph("cir-laprec"), code="LAP",
                                    meta="Dataset fastest laps; layouts change over time")], className="stack")],
                 className="grid g-3-2"),
        html.Div([C.panel("Most successful drivers · click to compare", C.graph("cir-drivers"), code="DRV"),
                  C.panel("Constructor performance · click to highlight", C.graph("cir-cons"), code="CON")], className="grid g2"),
        html.Div([C.panel("Winning grid position by season", C.graph("cir-wgrid"), code="P2W", meta="Grid 1 = won from pole"),
                  C.panel("Race unpredictability", C.graph("cir-unpred"), code="UNP", meta="1 − Spearman(grid, finish)")],
                 className="grid g2"),
        html.Div([C.panel("Safety Car history", C.graph("cir-sc"), code="SCH", meta="Races with OpenF1 lap data"),
                  C.panel("Overtaking", C.graph("cir-ovt"), code="OVT", meta="Clean position changes / car / lap"),
                  C.panel("Pit lane", C.graph("cir-pit"), code="PIT", meta="Median pit-lane time (Jolpica, 5–60 s)")],
                 className="grid g3"),
        C.panel("Driver comparison at this circuit", html.Div([
            C.filters(C.field("Driver A", C.dropdown("cir-da", [], None, searchable=True), "wide"),
                      C.field("Driver B", C.dropdown("cir-db", [], None, searchable=True), "wide")),
            html.Div([html.Div(id="cir-cmp"), C.graph("cir-cmp-fig")], className="grid g-1-2")]), code="CMP"),
        html.Div([C.panel("Winners", html.Div(id="cir-winners"), code="WIN", meta=C.export_button("cir-export")),
                  C.panel("About the venue", html.Div(id="cir-about"), code="WIKI")], className="grid g-3-2"),
    ], className="stack")


# ------------------------------------------------------------------ data helpers
@lru_cache(maxsize=32)
def _speed_lap(dataset: str, circuit_id: str) -> tuple[pd.DataFrame, str] | None:
    """Measured speed trace (x/y/speed) of the fastest stored telemetry lap at this circuit, if any."""
    c = D.cat()
    races = c.races()
    ids = set(races.loc[races["circuit_id"] == circuit_id, "race_id"])
    sessions = sorted(((r, s) for r, s in c.telemetry_sessions() if r in ids), key=lambda t: (t[0], t[1] == "Q"))
    if not sessions:
        return None
    rid, ses = sessions[-1]
    tel = c.telemetry(rid, ses)
    if tel.empty or not {"x", "y", "speed"} <= set(tel.columns):
        return None
    laps = c.laps(rid, ses)
    have = tel[["driver_code", "lap_number"]].drop_duplicates()
    if not laps.empty:
        cand = laps.merge(have, on=["driver_code", "lap_number"]).dropna(subset=["lap_time_s"])
        if "deleted" in cand:
            cand = cand[~cand["deleted"].eq(True)]
        if not cand.empty:
            best = cand.loc[cand["lap_time_s"].idxmin()]
            lap = tel[(tel["driver_code"] == best["driver_code"]) & (tel["lap_number"] == best["lap_number"])]
            label = f"{best['driver_code']} lap {int(best['lap_number'])} · {C.laptime(best['lap_time_s'])} · {ses} · {c.race_label(rid)}"
            return lap.sort_values("distance").reset_index(drop=True), label
    first = have.iloc[0]
    lap = tel[(tel["driver_code"] == first["driver_code"]) & (tel["lap_number"] == first["lap_number"])]
    return lap.sort_values("distance").reset_index(drop=True), f"{first['driver_code']} lap {int(first['lap_number'])} · {ses} · {c.race_label(rid)}"


def _about(circuit_id: str) -> Any:
    p = get_paths().external / "documents" / "wikipedia" / f"{circuit_id}.md"
    if not p.exists():
        return C.note("No venue summary cached. Run `python -m apex ingest wiki` to fetch Wikipedia summaries (CC BY-SA 4.0).")
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    body = [ln for ln in lines if not ln.startswith(("#", "Location:", "Source:"))]
    src = next((ln for ln in lines if ln.startswith("Source:")), "")
    return html.Div([html.P(" ".join(body), className="small", style={"lineHeight": "1.55"}), html.Div(src, className="credit")])


def _spearman_by_race(r: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rid, g in r[r["grid"] > 0].groupby("race_id"):
        if len(g) > 5:
            rho = stats.spearmanr(g["grid"], g["position_order"]).statistic
            if not np.isnan(rho):
                rows.append({"race_id": rid, "season": int(g["season"].iloc[0]), "unpred": 1 - rho})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ callbacks
@callback(Output("cir-da", "options"), Output("cir-da", "value"), Output("cir-db", "options"), Output("cir-db", "value"),
          Input(focus_id("circuit", PAGE), "value"))
def compare_options(cid: str | None) -> Any:
    if not cid:
        return [], None, [], None
    res = D.cat().results()
    r = res[res["circuit_id"] == cid]
    g = r.groupby(["driver_id", "full_name"]).agg(starts=("race_id", "nunique"), wins=("position_order", lambda s: (s == 1).sum()),
                                                  last=("season", "max")).reset_index()
    g = g.sort_values(["wins", "starts"], ascending=False)
    opts = [{"label": f"{x.full_name} · {x.starts} starts · {x.wins} wins", "value": x.driver_id} for x in g.itertuples()]
    a = opts[0]["value"] if opts else None
    b = opts[1]["value"] if len(opts) > 1 else None
    return opts, a, opts, b


@callback(Output("cir-da", "value", allow_duplicate=True), Output("cir-hl", "data"),
          Input("cir-drivers", "clickData"), Input("cir-cons", "clickData"), State("cir-hl", "data"), prevent_initial_call=True)
def chart_clicks(dclick: Any, cclick: Any, hl: Any) -> Any:
    from dash import ctx

    if ctx.triggered_id == "cir-drivers":
        d = clicked(dclick)
        return (d, {"kind": "driver", "id": d}) if d else (no_update, no_update)
    k = clicked(cclick)
    if not k:
        return no_update, no_update
    if hl and hl.get("id") == k:  # second click clears the highlight
        return no_update, None
    return no_update, {"kind": "constructor", "id": k}


@callback(Output("cir-hero", "children"), Output("cir-kpis", "children"), Output("cir-laprec", "figure"),
          Output("cir-drivers", "figure"), Output("cir-unpred", "figure"), Output("cir-sc", "figure"), Output("cir-ovt", "figure"),
          Output("cir-pit", "figure"), Output("cir-winners", "children"), Output("cir-about", "children"),
          Input(focus_id("circuit", PAGE), "value"))
def render(cid: str | None) -> Any:
    c = D.cat()
    e = theme.empty_figure("Select a circuit")
    if not cid:
        return None, None, e, e, e, e, e, e, None, None
    prof = circuit_profile(c, cid)
    if not prof:
        return C.empty_state("No results at this circuit", cid), None, e, e, e, e, e, e, None, None
    info, hist = prof["info"], prof["history"]
    res = c.results()
    r = res[res["circuit_id"] == cid]
    xy = circuit_xy(c, cid)
    tl = track_length_m(xy, decimetres=not c.is_synthetic)
    length_km = tl / 1000 if tl else np.nan
    corners = c.circuit_corners(cid, "corner")
    n_turns = int(corners["number"].nunique()) if not corners.empty else None
    fl = prof["fastest_lap"]
    avg_speed = (length_km / fl["fastest_lap_time_s"] * 3600) if fl and length_km == length_km else np.nan
    gp = prof["races"]["race_name"].iloc[-1] if not prof["races"].empty else "—"
    first = hist.get("first_season") or (prof["seasons"][0] if prof["seasons"] else None)
    hero = html.Div([
        html.Div([html.H2([html.Span(f"{info.get('locality', '')} · {info.get('country', '')}", className="first"),
                           info.get("circuit_name", cid)], className="hero-name"),
                  html.Div([html.Span(["Grand Prix ", html.B(gp)]), html.Span(["First F1 race ", html.B(str(first or "—"))]),
                            html.Span(["Seasons in dataset ", html.B(f"{prof['seasons'][0]}–{prof['seasons'][-1]}")])],
                           className="hero-meta"),
                  html.Div("Geometry: MultiViewer circuit API · history: Jolpica-F1. Length is derived from the map polyline (approx.).",
                           className="credit")]),
        html.Div([_stat(int(hist["gp_count_all_time"]) if hist.get("gp_count_all_time") else prof["race_count_dataset"],
                        "World Championship races" if hist.get("gp_count_all_time") else "Races in dataset"),
                  _stat(f"{length_km:.2f} km" if length_km == length_km else "—", "Track length (approx.)"),
                  _stat(n_turns if n_turns else "—", "Turns"),
                  _stat(C.laptime(fl["fastest_lap_time_s"]) if fl else "—",
                        f"Fastest race lap in dataset · {fl['full_name']} {int(fl['season'])}" if fl else "Fastest race lap"),
                  _stat(f"{avg_speed:.0f} km/h" if avg_speed == avg_speed else "—", "Avg speed of that lap (derived)")],
                 className="hero-stats"),
    ], className="hero wide")

    sp = _spearman_by_race(r)
    lap_ids = set(c.lap_race_ids())
    rids = sorted(set(r["race_id"]) & lap_ids)
    ev = c.race_events()
    ev = ev[ev["race_id"].isin(rids)] if not ev.empty else ev
    from apex.simulation.builder import clean_position_change_rate

    ovt = pd.DataFrame([{"race_id": rid, "rate": clean_position_change_rate(c.laps(rid))} for rid in rids])
    sc_per_race = (ev["event_type"] == "SC").sum() / len(rids) if rids else np.nan
    kpis = C.kpi_strip([
        C.kpi("Pole → win", C.fmt(prof["pole_to_win_rate"], ".0%"), f"{prof['pole_to_win_races']} races with qualifying data"),
        C.kpi("Won from grid 1", C.fmt(prof["grid1_win_rate"], ".0%"), f"{prof['race_count_dataset']} races in dataset"),
        C.kpi("Unpredictability", C.fmt(prof["unpredictability"], ".2f"), "0 = grid order kept · 1 = no relation"),
        C.kpi("Overtaking", C.fmt(ovt["rate"].mean() if not ovt.empty else np.nan, ".3f"), f"{len(ovt)} race(s) with lap data"),
        C.kpi("Safety Cars / race", C.fmt(sc_per_race, ".2f"), f"{len(rids)} race(s) with lap data (2023+)"),
        C.kpi("Different winners", str(prof["winners"]["driver_id"].nunique()), f"in {len(prof['winners'])} races"),
    ])

    w = r[r["fastest_lap_rank"] == 1].sort_values("season")
    flr = go.Figure(go.Scatter(x=w["season"], y=w["fastest_lap_time_s"], mode="lines+markers", line=dict(color=theme.CYAN),
                               customdata=np.column_stack([w["full_name"], w["fastest_lap_time_s"].map(C.laptime)]),
                               hovertemplate="%{x}: %{customdata[1]} · %{customdata[0]}<extra></extra>"))
    flr.update_yaxes(title="Seconds")
    flr = theme.style(flr, height=210, margin=dict(l=46, r=10, t=10, b=30)) if not w.empty else \
        theme.empty_figure("No fastest-lap data (published 2004+)", 210)

    perf = r.groupby(["driver_id", "full_name", "driver_code"], dropna=False).agg(
        wins=("position_order", lambda s: (s == 1).sum()), podiums=("position_order", lambda s: (s <= 3).sum()),
        starts=("race_id", "nunique")).reset_index()
    perf = perf[perf["podiums"] > 0].sort_values(["wins", "podiums"], ascending=False).head(12).iloc[::-1]
    fd = go.Figure([go.Bar(y=perf["full_name"], x=perf["podiums"] - perf["wins"], orientation="h", name="Other podiums",
                           marker=dict(color=theme.series_color(0)), customdata=perf[["driver_id", "starts"]].to_numpy(),
                           hovertemplate="%{y}: %{x} other podiums<extra></extra>"),
                    go.Bar(y=perf["full_name"], x=perf["wins"], orientation="h", name="Wins", marker=dict(color=theme.AMBER),
                           customdata=perf[["driver_id", "starts"]].to_numpy(),
                           hovertemplate="%{y}: %{x} wins · %{customdata[1]} starts<br><i>click to compare</i><extra></extra>")])
    fd = theme.style(fd, height=340, barmode="stack", margin=dict(l=130, r=10, t=10, b=30))

    fu = go.Figure(go.Bar(x=sp["season"], y=sp["unpred"], marker=dict(color=theme.CYAN_2),
                          hovertemplate="%{x}: %{y:.2f}<extra></extra>")) if not sp.empty else theme.empty_figure("Too few classified cars", 260)
    if not sp.empty:
        fu.add_hline(y=float(sp["unpred"].mean()), line=dict(color=theme.AMBER, dash="dot", width=1),
                     annotation_text=f"mean {sp['unpred'].mean():.2f}", annotation_font=dict(color=theme.AMBER, size=10))
        fu = theme.style(fu, height=260, margin=dict(l=40, r=10, t=10, b=30))

    races = c.races().set_index("race_id")
    if rids:
        cnt = pd.DataFrame({"race_id": rids})
        for k in ("SC", "VSC", "RED"):
            cnt[k] = [int(((ev["race_id"] == x) & (ev["event_type"] == k)).sum()) for x in rids]
        cnt["season"] = cnt["race_id"].map(races["season"]).astype(int).astype(str)
        fs = go.Figure([go.Bar(x=cnt["season"], y=cnt[k], name=k, marker=dict(color=col)) for k, col in
                        (("SC", theme.AMBER), ("VSC", theme.series_color(0)), ("RED", theme.RED))])
        fs.update_yaxes(title="Events", dtick=1)
        fs = theme.style(fs, height=250, barmode="stack", margin=dict(l=40, r=10, t=10, b=30))
        ovt["season"] = ovt["race_id"].map(races["season"]).astype(int).astype(str)
        fo = go.Figure(go.Bar(x=ovt["season"], y=ovt["rate"], marker=dict(color=theme.CYAN_2),
                              hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
        fo = theme.style(fo, height=250, margin=dict(l=46, r=10, t=10, b=30))
    else:
        fs = theme.empty_figure("No OpenF1 lap data at this circuit (2023+ only)", 250)
        fo = theme.empty_figure("No OpenF1 lap data at this circuit (2023+ only)", 250)

    ps = c.pit_stops()
    fp = theme.empty_figure("No pit-stop data (Jolpica, 2012+)", 250)
    if not ps.empty:
        p = ps[ps["race_id"].isin(set(r["race_id"])) & ps["duration_s"].between(5, 60)].copy()
        if not p.empty:
            p["season"] = p["race_id"].map(races["season"]).astype(int)
            agg = p.groupby("season").agg(median=("duration_s", "median"), stops=("stop", "size"),
                                          cars=("driver_id", "nunique")).reset_index()
            fp = go.Figure(go.Bar(x=agg["season"].astype(str), y=agg["median"], marker=dict(color=theme.series_color(0)),
                                  customdata=(agg["stops"] / agg["cars"]).to_numpy(),
                                  hovertemplate="%{x}: median %{y:.1f} s · %{customdata:.2f} stops/car<extra></extra>"))
            fp.update_yaxes(title="Seconds")
            fp = theme.style(fp, height=250, margin=dict(l=46, r=10, t=10, b=30))

    wt = prof["winners"][["season", "race_name", "full_name", "constructor_name", "grid"]]
    return hero, kpis, flr, fd, fu, fs, fo, fp, C.table(wt, page_size=10), _about(cid)


@callback(Output("cir-cons", "figure"), Output("cir-wgrid", "figure"), Input(focus_id("circuit", PAGE), "value"),
          Input("cir-hl", "data"))
def cross_highlight(cid: str | None, hl: dict[str, Any] | None) -> Any:
    e = theme.empty_figure("Select a circuit")
    if not cid:
        return e, e
    res = D.cat().results()
    r = res[res["circuit_id"] == cid]
    win = r[r["position_order"] == 1].sort_values("season")
    cons = win.groupby(["constructor_id", "constructor_name"]).size().rename("wins").reset_index().sort_values("wins").tail(12)
    sel = hl.get("id") if hl and hl.get("kind") == "constructor" else None
    cols = [team_accent(k) if (sel is None or k == sel) else theme.MUTED_MARK for k in cons["constructor_id"]]
    fc = go.Figure(go.Bar(y=cons["constructor_name"], x=cons["wins"], orientation="h", marker=dict(color=cols),
                          text=cons["wins"], textposition="outside", cliponaxis=False, textfont=dict(color=theme.TEXT_2, size=10),
                          customdata=cons[["constructor_id"]].to_numpy(),
                          hovertemplate="%{y}: %{x} wins<br><i>click to highlight</i><extra></extra>"))
    fc = theme.style(fc, height=340, margin=dict(l=120, r=30, t=10, b=30))
    if hl and hl.get("kind") == "driver":
        on = win["driver_id"] == hl.get("id")
    elif sel:
        on = win["constructor_id"] == sel
    else:
        on = pd.Series(True, index=win.index)
    fg = go.Figure(go.Scatter(x=win["season"], y=win["grid"], mode="markers",
                              marker=dict(size=10, color=[theme.AMBER if g == 1 else theme.CYAN for g in win["grid"]],
                                          opacity=[1 if o else 0.18 for o in on], line=dict(width=0)),
                              customdata=np.column_stack([win["full_name"], win["constructor_name"]]),
                              hovertemplate="%{x}: %{customdata[0]} (%{customdata[1]}) from grid %{y}<extra></extra>"))
    fg.update_yaxes(autorange="reversed", title="Winner's grid slot", dtick=2)
    return fc, theme.style(fg, height=260, margin=dict(l=46, r=10, t=10, b=30))


@callback(Output("cir-map", "figure"), Output("cir-map-meta", "children"), Input(focus_id("circuit", PAGE), "value"),
          Input("cir-layer", "value"), Input("apex-state", "data"))
def map_figure(cid: str | None, layer: str, state: dict[str, Any] | None) -> Any:
    c = D.cat()
    if not cid:
        return theme.empty_figure("Select a circuit", 460), ""
    fig = F.circuit_map(c, cid, height=460, turns=True)
    meta: Any = "Turn numbers from MultiViewer"
    if len(circuit_xy(c, cid)) < 8:
        return fig, "No geometry"
    rot = F.circuit_rotation(c, cid)
    if layer == "sectors":
        ms = c.circuit_corners(cid, "marshal_sector")
        if not ms.empty:
            x, y = F._rotate(ms["x"].to_numpy(float), ms["y"].to_numpy(float), rot)
            fig.add_trace(go.Scatter(x=x, y=y, mode="markers+text", text=[f"MS{int(n)}" for n in ms["number"]], textposition="bottom center",
                                     textfont=dict(size=8, color=theme.AMBER, family=theme.MONO),
                                     marker=dict(symbol="diamond", size=7, color=theme.AMBER),
                                     hovertemplate="Marshal sector %{text}<extra></extra>", showlegend=False))
            meta = f"{len(ms)} marshal sectors (MultiViewer)"
        else:
            meta = "No marshal-sector data"
    elif layer == "speed":
        sl = _speed_lap(c.dataset, cid)
        if sl is None:
            meta = "No stored telemetry at this circuit (run telemetry ingestion for a session here)"
        else:
            lap, label = sl
            x, y = F._rotate(lap["x"].to_numpy(float), lap["y"].to_numpy(float), rot)
            fig.add_trace(go.Scatter(x=x, y=y, mode="markers", marker=dict(size=5, color=lap["speed"], colorscale=theme.SEQ_SCALE,
                                     line=dict(width=0),
                                     showscale=True, colorbar=dict(thickness=8, outlinewidth=0, title=dict(text="km/h", font=dict(size=10, color=theme.MUTED)),
                                                                   tickfont=dict(size=9, color=theme.MUTED))),
                                     customdata=lap[["speed", "distance"]].to_numpy(),
                                     hovertemplate="%{customdata[0]:.0f} km/h at %{customdata[1]:.0f} m<extra></extra>", showlegend=False))
            meta = f"MEASURED speed · {label}"
    return fig, meta


@callback(Output("cir-corner", "children"), Input("cir-map", "clickData"), State(focus_id("circuit", PAGE), "value"),
          prevent_initial_call=True)
def corner_detail(click: Any, cid: str | None) -> Any:
    if not click or not click.get("points") or not cid:
        return no_update
    cd = click["points"][0].get("customdata")
    if not isinstance(cd, list) or len(cd) < 2 or cd[0] != "turn":
        return no_update
    c = D.cat()
    label = str(cd[1])
    corners = c.circuit_corners(cid, "corner")
    num = int("".join(ch for ch in label if ch.isdigit()) or 0)
    row = corners[corners["number"] == num]
    rows: list[tuple[Any, ...]] = [("Turn", label)]
    if not row.empty and pd.notna(row["angle"].iloc[0]):
        rows.append(("Marker angle (MultiViewer)", f"{row['angle'].iloc[0]:.0f}°"))
    sl = _speed_lap(c.dataset, cid)
    if sl is not None and not row.empty:
        lap, lab = sl
        d2 = (lap["x"] - row["x"].iloc[0]) ** 2 + (lap["y"] - row["y"].iloc[0]) ** 2
        i = int(d2.idxmin())
        win = lap.iloc[max(i - 12, 0): i + 13]
        j = win["speed"].idxmin()
        rows += [("Distance from lap start", f"{lap.loc[i, 'distance']:.0f} m"),
                 ("Minimum speed (measured)", f"{lap.loc[j, 'speed']:.0f} km/h"),
                 ("Gear at minimum (measured)", str(int(lap.loc[j, "gear"])) if "gear" in lap and pd.notna(lap.loc[j, "gear"]) else "—")]
        src = f"Telemetry: {lab}"
    else:
        src = "No stored telemetry at this circuit - only geometry is shown."
    return html.Div([C.mini_table(rows), html.Div(src, className="credit")])


@callback(Output("cir-cmp", "children"), Output("cir-cmp-fig", "figure"), Input("cir-da", "value"), Input("cir-db", "value"),
          State(focus_id("circuit", PAGE), "value"))
def compare(a: str | None, b: str | None, cid: str | None) -> Any:
    if not cid or not (a or b):
        return C.note("Select drivers."), theme.empty_figure("Select drivers", 260)
    c = D.cat()
    res = c.results()
    r = res[res["circuit_id"] == cid]
    rows, fig = [], go.Figure()
    stats_rows = []
    for k, (d, col) in enumerate(((a, theme.series_color(0)), (b, theme.series_color(1)))):
        if not d:
            continue
        g = r[r["driver_id"] == d].sort_values("season")
        if g.empty:
            continue
        name = g["full_name"].iloc[0]
        stats_rows.append((name, int(g["race_id"].nunique()), int((g["position_order"] == 1).sum()),
                           int((g["position_order"] <= 3).sum()), int((g["grid"] == 1).sum()), C.fmt(g["position"].mean(), ".1f"),
                           C.fmt(g["position"].min(), ".0f"), int(g["is_dnf"].sum())))
        fig.add_trace(go.Scatter(x=g["season"], y=g["position_order"], mode="lines+markers", name=name, line=dict(color=col, width=2),
                                 marker=dict(symbol=["x" if x else "circle" for x in g["is_dnf"].astype(bool)], size=8),
                                 hovertemplate=f"{name} %{{x}}: P%{{y}}<extra></extra>"))
        rows.append(drill_btn("driver", f"{d}|cir{k}", f"Open {name} →"))
    fig.update_yaxes(autorange="reversed", title="Classified order (× = DNF)")
    tbl = C.mini_table([tuple(s) for s in stats_rows], header=("Driver", "Starts", "Wins", "Podiums", "From grid 1", "Avg finish", "Best", "DNF"),
                       num_cols=(1, 2, 3, 4, 5, 6, 7))
    return html.Div([tbl, html.Div(rows, className="row", style={"marginTop": "10px", "gap": "8px"})]), \
        theme.style(fig, height=260, margin=dict(l=46, r=10, t=10, b=30))


@callback(Output("cir-export-dl", "data"), Input("cir-export", "n_clicks"), State(focus_id("circuit", PAGE), "value"),
          prevent_initial_call=True)
def export(_: int, cid: str | None) -> Any:
    if not cid:
        return no_update
    prof = circuit_profile(D.cat(), cid)
    if not prof:
        return no_update
    df = prof["winners"][["season", "round", "race_name", "full_name", "constructor_name", "grid"]]
    return dcc.send_data_frame(df.to_csv, f"apex_{cid}_winners.csv", index=False)


def _stat(v: Any, label: str) -> html.Div:
    return html.Div([html.Div(str(v), className="v"), html.Div(label, className="l")], className="hero-stat")
