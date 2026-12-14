"""TEL-07 Telemetry Lab - two-lap comparison around a central track map with section selection.

Select a section (full lap, sector, corner, a click on the map or a drag on the channel chart): the map highlights it,
the synchronized channel stack zooms to it and the section panel shows the time difference and inputs inside it.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, ctx, dcc, html, no_update
from plotly.subplots import make_subplots

from apex.analytics import telemetry as T
from apex.dashboard import components as C
from apex.dashboard import data as D
from apex.dashboard import figures as F
from apex.dashboard import theme
from apex.dashboard.themes import rgba

A_COLOR, B_COLOR = theme.SERIES[0], theme.SERIES[1]
MAP_MODES = [{"label": "Dominance", "value": "dom"}, {"label": "Speed A", "value": "speed"}, {"label": "Speed Δ (B−A)", "value": "dspeed"}]
CORNER_HALF_M = 150.0


def _session_options(c: Any) -> list[dict[str, str]]:
    out = []
    for rid, s in sorted(c.telemetry_sessions(), reverse=True):
        out.append({"label": f"{c.race_label(rid)} · {'Qualifying' if s == 'Q' else 'Race' if s == 'R' else s}",
                    "value": f"{rid}|{s}"})
    return out


def layout(state: dict[str, Any] | None = None) -> Any:
    state = state or {}
    c = D.cat()
    opts = _session_options(c)
    if not opts:
        return C.empty_state("No telemetry stored",
                             "Telemetry (car data + position) is downloaded per session from OpenF1. Configure sessions "
                             "under data.openf1.telemetry_sessions and run the ingestion, or use the demo dataset.",
                             "python -m apex ingest openf1")
    want = f"{state.get('race_id')}|{state.get('session') or 'R'}"
    vals = [o["value"] for o in opts]
    same_race = [v for v in vals if v.startswith(f"{state.get('race_id')}|")]
    value = want if want in vals else (same_race[0] if same_race else vals[0])
    return html.Div([
        dcc.Store(id="tl-range"),
        C.filters(
            C.field("Session with stored telemetry", C.dropdown("tl-session", opts, value, searchable=True), "wide"),
            C.field("Driver A", C.dropdown("tl-a", [], None, searchable=True), "narrow"),
            C.field("Lap A", C.dropdown("tl-lap-a", [], None), "narrow"),
            C.field("Driver B", C.dropdown("tl-b", [], None, searchable=True), "narrow"),
            C.field("Lap B", C.dropdown("tl-lap-b", [], None), "narrow"),
            html.Div([html.Button("Fetch missing lap telemetry (OpenF1)", id="tl-fetch", className="btn sm"),
                      html.Div(id="tl-fetch-status", className="muted small")], className="field"),
        ),
        html.Div([html.Span("MEASURED", className="tag measured"), " speed · throttle · brake (on/off) · gear · RPM · DRS · X/Y   ",
                  html.Span("DERIVED", className="tag derived"), " distance · delta time · sector boundaries · acceleration · "
                  "braking points · apex/exit speeds. No tyre-force, suspension or aero channels exist in public data."], className="note"),
        html.Div(id="tl-kpis", className="kpi-strip"),
        C.filters(C.field("Section", C.dropdown("tl-section", [{"label": "Full lap", "value": "full"}], "full"), "wide"),
                  C.field("Map colour", C.radio("tl-mapmode", MAP_MODES, "dom", seg=True)),
                  html.Div("Or click the map (±150 m) / drag across the channel chart. Double-click the chart to reset.",
                           className="muted small field")),
        html.Div([C.panel("Track map · position trace of lap A", C.graph("tl-map"), code="MAP", meta=html.Span(id="tl-map-meta")),
                  html.Div([C.panel("Section analysis", C.loading(html.Div(id="tl-secinfo")), code="SEC"),
                            C.panel("Sectors (official timing)", C.loading(html.Div(id="tl-sectors")), code="S1-3")],
                           className="stack")], className="grid g-3-2"),
        C.panel("Synchronized channels", C.graph("tl-channels"), code="CHN",
                meta="Shared distance axis: zoom or pan any row and all rows follow"),
        html.Div([C.panel("Corner analysis", C.loading(html.Div(id="tl-corners")), code="CRN",
                          meta="Window −200 m / +120 m around each corner; braking point = first brake-on sample"),
                  C.panel("Session lap times (consistency)", C.graph("tl-laps"), code="LAP")], className="grid g2"),
    ], className="stack")


def _parse(sess: str | None) -> tuple[str | None, str | None]:
    if not sess or "|" not in sess:
        return None, None
    rid, s = sess.split("|", 1)
    return rid, s


@callback(Output("tl-a", "options"), Output("tl-a", "value"), Output("tl-b", "options"), Output("tl-b", "value"),
          Input("tl-session", "value"))
def session_changed(sess: str | None) -> Any:
    c = D.cat()
    rid, s = _parse(sess)
    if not rid:
        return [], None, [], None
    tel_drivers = set(c.telemetry(rid, s)["driver_code"].unique()) if rid else set()
    laps = c.laps(rid, s)
    ranked = laps[laps["driver_code"].isin(tel_drivers)].groupby("driver_code")["lap_time_s"].min().sort_values()
    opts = [{"label": d, "value": d} for d in ranked.index] or [{"label": d, "value": d} for d in sorted(tel_drivers)]
    a = opts[0]["value"] if opts else None
    b = opts[1]["value"] if len(opts) > 1 else a
    return opts, a, opts, b


def _lap_opts(c: Any, rid: str, s: str, drv: str | None) -> tuple[list[dict[str, Any]], int | None]:
    if not drv:
        return [], None
    laps = c.laps(rid, s)
    d = laps[(laps["driver_code"] == drv) & laps["lap_time_s"].notna()].sort_values("lap_number")
    have = set(c.telemetry(rid, s, [drv])["lap_number"].unique())
    fl = T.fastest_lap(laps, drv)
    opts = [{"label": f"L{int(r.lap_number)} · {C.laptime(r.lap_time_s)}{' · fastest' if r.lap_number == fl else ''}"
                      f"{'' if r.lap_number in have else ' · (not downloaded)'}", "value": int(r.lap_number)}
            for r in d.itertuples()]
    default = fl if fl in have else (min(have) if have else fl)
    return opts, default


@callback(Output("tl-lap-a", "options"), Output("tl-lap-a", "value"), Input("tl-a", "value"), State("tl-session", "value"))
def laps_a(drv: str | None, sess: str | None) -> Any:
    rid, s = _parse(sess)
    return _lap_opts(D.cat(), rid, s, drv) if rid else ([], None)


@callback(Output("tl-lap-b", "options"), Output("tl-lap-b", "value"), Input("tl-b", "value"), State("tl-session", "value"))
def laps_b(drv: str | None, sess: str | None) -> Any:
    rid, s = _parse(sess)
    return _lap_opts(D.cat(), rid, s, drv) if rid else ([], None)


@callback(Output("tl-fetch-status", "children"), Input("tl-fetch", "n_clicks"), State("tl-session", "value"),
          State("tl-a", "value"), State("tl-lap-a", "value"), State("tl-b", "value"), State("tl-lap-b", "value"),
          prevent_initial_call=True)
def fetch(_: int, sess: str, a: str, la: int, b: str, lb: int) -> Any:
    c = D.cat()
    rid, s = _parse(sess)
    if c.is_synthetic:
        return "Synthetic dataset: all demo telemetry is already generated."
    from apex.data.ingestion.openf1_loader import ingest_session_telemetry

    laps = c.laps(rid, s)
    if "session_key" not in laps or laps["session_key"].isna().all():
        return "No OpenF1 session key stored for this session."
    key = int(laps["session_key"].dropna().iloc[0])
    want: dict[str, list[int]] = {}
    for drv, lap in ((a, la), (b, lb)):
        if drv and lap:
            have = set(c.telemetry(rid, s, [drv])["lap_number"].unique())
            if lap not in have:
                want.setdefault(drv, []).append(int(lap))
    if not want:
        return "Both laps are already downloaded."
    n = ingest_session_telemetry(key, rid, s, c.wh, drivers=list(want), laps_filter=want)
    _pair.cache_clear()
    return f"Downloaded telemetry for {want} ({n:,} samples in session). Re-select the lap to view."


# ------------------------------------------------------------------ data
@lru_cache(maxsize=8)
def _pair(dataset: str, rid: str, s: str, a: str, la: int, b: str, lb: int) -> dict[str, Any] | None:
    c = D.cat()
    ta, tb = c.telemetry(rid, s, [a], [la]), c.telemetry(rid, s, [b], [lb])
    if ta.empty or tb.empty:
        return None
    cmp = T.compare_laps(ta, tb)
    cid = c.races().set_index("race_id").loc[rid, "circuit_id"]
    corners = T.corners_on_lap(c.circuit_corners(cid), ta)
    laps = c.laps(rid, s)
    ra = laps[(laps["driver_code"] == a) & (laps["lap_number"] == la)]
    secs = T.sector_distances(ta, ra["sector1_s"].iloc[0], ra["sector2_s"].iloc[0]) if not ra.empty else []
    return {"ta": ta, "tb": tb, "cmp": cmp, "corners": corners, "circuit_id": cid, "sectors": secs,
            "length": float(cmp["distance"].max())}


def _get(sess: str | None, a: str | None, la: int | None, b: str | None, lb: int | None) -> dict[str, Any] | None:
    rid, s = _parse(sess)
    if not (rid and a and b and la and lb):
        return None
    return _pair(D.cat().dataset, rid, s, a, int(la), b, int(lb))


def _sections(p: dict[str, Any]) -> list[dict[str, Any]]:
    out = [{"label": "Full lap", "value": "full"}]
    edges = [0.0, *p["sectors"], p["length"]]
    if p["sectors"]:
        out += [{"label": f"Sector {k + 1} · {edges[k]:.0f}–{edges[k + 1]:.0f} m (derived)", "value": f"{edges[k]:.0f}:{edges[k + 1]:.0f}:Sector {k + 1}"}
                for k in range(3)]
    for cn in p["corners"].itertuples():
        if pd.notna(getattr(cn, "distance", np.nan)):
            lo, hi = max(cn.distance - CORNER_HALF_M, 0), min(cn.distance + CORNER_HALF_M, p["length"])
            lab = f"T{int(cn.number)}{getattr(cn, 'letter', '') or ''}"
            out.append({"label": f"{lab} · {lo:.0f}–{hi:.0f} m", "value": f"{lo:.0f}:{hi:.0f}:{lab}"})
    return out


# ------------------------------------------------------------------ section selection
@callback(Output("tl-section", "options"), Output("tl-section", "value"), Input("tl-lap-a", "value"), Input("tl-lap-b", "value"),
          State("tl-session", "value"), State("tl-a", "value"), State("tl-b", "value"))
def section_options(la: int | None, lb: int | None, sess: str | None, a: str | None, b: str | None) -> Any:
    p = _get(sess, a, la, b, lb)
    return (_sections(p) if p else [{"label": "Full lap", "value": "full"}]), "full"


@callback(Output("tl-range", "data"), Input("tl-section", "value"), Input("tl-channels", "relayoutData"), Input("tl-map", "clickData"),
          State("tl-session", "value"), State("tl-a", "value"), State("tl-lap-a", "value"), State("tl-b", "value"),
          State("tl-lap-b", "value"))
def select_range(section: str | None, relayout: dict[str, Any] | None, click: dict[str, Any] | None, sess: str | None,
                 a: str | None, la: int | None, b: str | None, lb: int | None) -> Any:
    trig = ctx.triggered_id
    if trig == "tl-channels":
        r = relayout or {}
        if any(k.endswith(".autorange") for k in r):
            return None
        lo = next((v for k, v in r.items() if k.startswith("xaxis") and k.endswith(".range[0]")), None)
        hi = next((v for k, v in r.items() if k.startswith("xaxis") and k.endswith(".range[1]")), None)
        if lo is None or hi is None:
            return no_update
        return {"start": float(lo), "end": float(hi), "label": "Selected range"}
    if trig == "tl-map":
        pts = (click or {}).get("points") or []
        cd = pts[0].get("customdata") if pts else None
        p = _get(sess, a, la, b, lb)
        if not isinstance(cd, list) or not cd or p is None:
            return no_update
        d = float(cd[0])
        return {"start": max(d - CORNER_HALF_M, 0), "end": min(d + CORNER_HALF_M, p["length"]), "label": f"Map click @ {d:.0f} m"}
    if not section or section == "full":
        return None
    lo, hi, lab = section.split(":", 2)
    return {"start": float(lo), "end": float(hi), "label": lab}


# ------------------------------------------------------------------ static (per lap pair)
@callback(Output("tl-kpis", "children"), Output("tl-corners", "children"), Output("tl-sectors", "children"), Output("tl-laps", "figure"),
          Input("tl-lap-a", "value"), Input("tl-lap-b", "value"), State("tl-session", "value"), State("tl-a", "value"),
          State("tl-b", "value"))
def render(la: int | None, lb: int | None, sess: str | None, a: str | None, b: str | None) -> Any:
    c = D.cat()
    rid, s = _parse(sess)
    e = theme.empty_figure("Select two downloaded laps")
    if not (rid and a and b and la and lb):
        return [], None, None, e
    p = _get(sess, a, la, b, lb)
    if p is None:
        return [C.note("Lap telemetry not downloaded - use 'Fetch missing lap telemetry'.", kind="note warn")], None, None, \
            _laps_fig(c, rid, s, a, b)
    sa, sb = T.lap_summary(p["ta"]), T.lap_summary(p["tb"])
    total = float(p["cmp"]["delta_time"].iloc[-1])
    kpis = [
        C.kpi(f"{a} lap {la}", C.laptime(sa["lap_time_from_telemetry_s"]), "from telemetry samples"),
        C.kpi(f"{b} lap {lb}", C.laptime(sb["lap_time_from_telemetry_s"]), f"{total:+.3f} s vs {a} at end of trace"),
        C.kpi("Top speed", f"{sa['top_speed']:.0f} / {sb['top_speed']:.0f}", f"km/h · {a} / {b}"),
        C.kpi("Full throttle", f"{sa['full_throttle_pct']:.0f}% / {sb['full_throttle_pct']:.0f}%", "share of lap time"),
        C.kpi("Braking", f"{sa['braking_pct']:.0f}% / {sb['braking_pct']:.0f}%", "share of lap time (brake flag)"),
        C.kpi("DRS open", f"{C.fmt(sa['drs_open_pct'], '.0f')}% / {C.fmt(sb['drs_open_pct'], '.0f')}%", "share of lap time"),
    ]
    return kpis, _corner_table(p["ta"], p["tb"], p["corners"], a, b), _sectors(c, rid, s, a, la, b, lb), _laps_fig(c, rid, s, a, b)


# ------------------------------------------------------------------ section-dependent
@callback(Output("tl-map", "figure"), Output("tl-map-meta", "children"), Output("tl-channels", "figure"), Output("tl-secinfo", "children"),
          Input("tl-lap-a", "value"), Input("tl-lap-b", "value"), Input("tl-range", "data"), Input("tl-mapmode", "value"),
          State("tl-session", "value"), State("tl-a", "value"), State("tl-b", "value"))
def render_section(la: int | None, lb: int | None, rng: dict[str, Any] | None, mode: str, sess: str | None, a: str | None,
                   b: str | None) -> Any:
    e = theme.empty_figure("Select two downloaded laps")
    p = _get(sess, a, la, b, lb)
    if p is None:
        return e, "", e, C.note("Select two laps with stored telemetry.")
    cmp = p["cmp"]
    lo, hi = (rng["start"], rng["end"]) if rng else (0.0, p["length"])
    label = rng["label"] if rng else "Full lap"
    sec = T.section_comparison(cmp, lo, hi)
    return (_map_fig(D.cat(), p, a, b, mode, lo, hi, rng is not None), f"{label} · {lo:.0f}–{hi:.0f} m",
            _channels(cmp, p, a, la, b, lb, lo, hi, rng is not None), _section_panel(sec, a, b, label))


def _map_fig(c: Any, p: dict[str, Any], a: str, b: str, mode: str, lo: float, hi: float, zoomed: bool) -> go.Figure:
    cmp = p["cmp"].dropna(subset=["x_a", "y_a"])
    if cmp.empty:
        return theme.empty_figure("No position data", 460)
    rot = F.circuit_rotation(c, p["circuit_id"])
    x, y = F._rotate(cmp["x_a"].to_numpy(float), cmp["y_a"].to_numpy(float), rot)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=rgba(theme.CYAN, 0.12), width=14), hoverinfo="skip", showlegend=False))
    if mode == "dom":
        dom = T.minisector_dominance(cmp)
        shown: set[str] = set()
        for r in dom.itertuples():
            m = ((cmp["distance"] >= r.start_m) & (cmp["distance"] <= r.end_m)).to_numpy()
            who = a if r.faster == "A" else b
            fig.add_trace(go.Scatter(x=x[m], y=y[m], mode="lines", name=who, line=dict(color=A_COLOR if r.faster == "A" else B_COLOR, width=5),
                                     showlegend=who not in shown, legendgroup=who, hoverinfo="skip"))
            shown.add(who)
        wins = dom["faster"].value_counts()
        fig.add_annotation(x=0, y=0, xref="paper", yref="paper", xanchor="left", yanchor="bottom", showarrow=False,
                           text=f"{a}: {wins.get('A', 0)} · {b}: {wins.get('B', 0)} of {len(dom)} mini-sectors",
                           font=dict(color=theme.TEXT_2, size=11, family=theme.MONO))
    color = cmp["speed_a"] if mode != "dspeed" else cmp["speed_b"] - cmp["speed_a"]
    scale = theme.SEQ_SCALE if mode != "dspeed" else [[0, theme.DIVERGING[0][1]], [0.5, theme.SURFACE], [1, theme.DIVERGING[-1][1]]]
    lim = float(np.nanmax(np.abs(color))) if mode == "dspeed" else None
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="markers", showlegend=False,
        marker=dict(size=6 if mode != "dom" else 9, color=color if mode != "dom" else "rgba(0,0,0,0)", colorscale=scale,
                    line=dict(width=0),  # the template outlines markers; dense traces must not
                    cmin=-lim if lim else None, cmax=lim if lim else None, showscale=mode != "dom",
                    colorbar=dict(thickness=8, outlinewidth=0, tickfont=dict(color=theme.MUTED, size=9),
                                  title=dict(text="km/h" if mode == "speed" else "Δ km/h", font=dict(color=theme.MUTED, size=10)))),
        # plain lists, not a numpy array: Plotly 7 binary-encodes numeric arrays and Dash's clickData then loses them
        customdata=np.column_stack([cmp["distance"], cmp["speed_a"], cmp["speed_b"], cmp["delta_time"]]).round(3).tolist(),
        hovertemplate=f"%{{customdata[0]:.0f}} m · {a} %{{customdata[1]:.0f}} / {b} %{{customdata[2]:.0f}} km/h"
                      "<br>Δt %{customdata[3]:+.3f} s<br><i>click to analyse ±150 m</i><extra></extra>"))
    if zoomed:
        m = ((cmp["distance"] >= lo) & (cmp["distance"] <= hi)).to_numpy()
        fig.add_trace(go.Scatter(x=x[m], y=y[m], mode="lines", line=dict(color=theme.AMBER, width=4), hoverinfo="skip", showlegend=False,
                                 opacity=0.9))
        fig.add_trace(go.Scatter(x=[x[m][0]], y=[y[m][0]], mode="markers", marker=dict(symbol="circle", size=10, color=theme.AMBER),
                                 hovertemplate="Section start<extra></extra>", showlegend=False))
    fig.add_trace(go.Scatter(x=[x[0]], y=[y[0]], mode="markers", marker=dict(symbol="square", size=8, color=theme.TEXT),
                             hovertemplate="Lap start<extra></extra>", showlegend=False))
    cn = p["corners"]
    if not cn.empty and "x" in cn:
        cx, cy = F._rotate(cn["x"].to_numpy(float), cn["y"].to_numpy(float), rot)
        for k, r in enumerate(cn.itertuples()):
            fig.add_annotation(x=cx[k], y=cy[k], text=f"{int(r.number)}", showarrow=False, font=dict(color=theme.TEXT_2, size=9, family=theme.MONO),
                               bgcolor="rgba(7,11,18,0.75)")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    return theme.style(fig, height=460, margin=dict(l=6, r=6, t=6, b=6), legend=dict(orientation="h", y=1.02, x=0))


def _channels(cmp: pd.DataFrame, p: dict[str, Any], a: str, la: int, b: str, lb: int, lo: float, hi: float, zoomed: bool) -> go.Figure:
    rows = [("Speed (km/h)", "speed"), ("Δt B−A (s)", None), ("Throttle (%)", "throttle"), ("Brake", "brake"), ("Gear", "gear"),
            ("DRS", "drs")]
    fig = make_subplots(rows=len(rows), cols=1, shared_xaxes=True, vertical_spacing=0.025, row_heights=[3, 1.6, 1.4, 0.8, 1.2, 0.8],
                        subplot_titles=[r[0] for r in rows])
    for i, (_title, ch) in enumerate(rows, start=1):
        if ch is None:
            fig.add_trace(go.Scatter(x=cmp["distance"], y=cmp["delta_time"], mode="lines", line=dict(color=theme.TEXT, width=1.4),
                                     fill="tozeroy", fillcolor="rgba(234,244,255,0.06)", showlegend=False,
                                     hovertemplate="Δt %{y:+.3f} s<extra></extra>"), row=i, col=1)
            fig.add_hline(y=0, line=dict(color=theme.MUTED, width=1), row=i, col=1)
            continue
        if f"{ch}_a" not in cmp:
            continue
        for drv, lap, suf, col in ((a, la, "a", A_COLOR), (b, lb, "b", B_COLOR)):
            yv = cmp[f"{ch}_{suf}"].astype(float)
            if ch == "drs":
                yv = (yv >= 10).astype(float)  # DRS codes >= 10 mean flap open
            fig.add_trace(go.Scatter(x=cmp["distance"], y=yv, mode="lines", name=f"{drv} L{lap}", legendgroup=drv, showlegend=i == 1,
                                     line=dict(color=col, width=1.6, shape="hv" if ch in ("brake", "gear", "drs") else "linear"),
                                     hovertemplate=f"{drv}: %{{y:.0f}}<extra></extra>"), row=i, col=1)
    for cn in p["corners"].itertuples():
        if pd.notna(getattr(cn, "distance", np.nan)):
            fig.add_vline(x=cn.distance, line=dict(color=theme.GRID, width=1))
            fig.add_annotation(x=cn.distance, y=1.0, yref="paper", text=f"T{int(cn.number)}", showarrow=False, yanchor="bottom",
                               font=dict(color=theme.MUTED, size=9))
    for d in p["sectors"]:
        fig.add_vline(x=d, line=dict(color=theme.AMBER, width=1, dash="dot"))
    if zoomed:
        fig.add_vrect(x0=lo, x1=hi, fillcolor=theme.AMBER, opacity=0.06, line_width=0)
        pad = (hi - lo) * 0.08
        fig.update_xaxes(range=[lo - pad, hi + pad])
    fig.update_xaxes(title_text="Distance (m)", row=len(rows), col=1)
    for ann in fig.layout.annotations:
        if ann.text in [r[0] for r in rows]:
            ann.font = dict(color=theme.MUTED, size=10, family=theme.MONO)
            ann.x, ann.xanchor = 0, "left"
    return theme.style(fig, height=760, hovermode="x unified", margin=dict(l=56, r=16, t=40, b=40),
                       legend=dict(orientation="h", y=1.04, x=0.5, xanchor="center"))


def _section_panel(sec: dict[str, Any], a: str, b: str, label: str) -> Any:
    if not sec:
        return C.note("Section too short.")
    d = sec["delta_b_minus_a"]
    who = a if d > 0 else b
    head = html.Div([html.Div(label, className="kpi-label"),
                     html.Div(f"{abs(d):.3f} s", className="kpi-value accent"),
                     html.Div(f"{who} faster over {sec['length_m']:.0f} m (DERIVED from integrated timing)", className="kpi-sub")],
                    className="kpi", style={"marginBottom": "10px"})
    rows = [("Time in section", f"{sec['time_a']:.3f}", f"{sec['time_b']:.3f}"),
            ("Entry speed", f"{sec['entry_speed_a']:.0f}", f"{sec['entry_speed_b']:.0f}"),
            ("Minimum speed", f"{sec['min_speed_a']:.0f}", f"{sec['min_speed_b']:.0f}"),
            ("Maximum speed", f"{sec['max_speed_a']:.0f}", f"{sec['max_speed_b']:.0f}"),
            ("Exit speed", f"{sec['exit_speed_a']:.0f}", f"{sec['exit_speed_b']:.0f}"),
            ("Full throttle", f"{C.fmt(sec['full_throttle_pct_a'], '.0f')}%", f"{C.fmt(sec['full_throttle_pct_b'], '.0f')}%"),
            ("Braking", f"{C.fmt(sec['braking_pct_a'], '.0f')}%", f"{C.fmt(sec['braking_pct_b'], '.0f')}%")]
    if "min_gear_a" in sec:
        rows.append(("Gear range", f"{sec['min_gear_a']}–{sec['max_gear_a']}", f"{sec['min_gear_b']}–{sec['max_gear_b']}"))
    return html.Div([head, C.mini_table(rows, ("", a, b), (1, 2)),
                     html.Div("Speeds in km/h, measured channels resampled every 5 m.", className="credit")])


def _corner_table(ta: pd.DataFrame, tb: pd.DataFrame, corners: pd.DataFrame, a: str, b: str) -> Any:
    if corners.empty:
        return C.empty_state("No corner data", "Circuit corner positions are not available for this circuit.")
    cc = T.corner_comparison(ta, tb, corners)
    if cc.empty:
        return C.empty_state("No corner metrics", "Could not compute corner windows.")
    out = pd.DataFrame({
        "corner": cc["corner"], f"apex {a}": cc["apex_speed_a"], f"apex {b}": cc["apex_speed_b"],
        "apex Δ (km/h)": cc["apex_speed_delta"], f"brake pt {a} (m)": cc["braking_point_a"],
        f"brake pt {b} (m)": cc["braking_point_b"], "brake Δ (m, + = B later)": cc["braking_point_delta_m"],
        f"exit {a}": cc["exit_speed_a"], f"exit {b}": cc["exit_speed_b"], "time Δ B−A (s)": cc["time_delta_b_minus_a"],
        f"min gear {a}": cc["min_gear_a"],
    })
    worst = out.reindex(out["time Δ B−A (s)"].abs().sort_values(ascending=False).index).head(3)["corner"].tolist()
    fmts = {k: ".0f" for k in out.columns if "apex" in k or "exit" in k or "brake" in k}
    fmts["time Δ B−A (s)"] = "+.3f"
    fmts["apex Δ (km/h)"] = "+.1f"
    return html.Div([C.table(out, formats=fmts, page_size=12, sort=True),
                     html.Div(f"Largest time differences: {', '.join(worst)}. Pick them in the Section selector to zoom in.",
                              className="muted small")])


def _sectors(c: Any, rid: str, s: str, a: str, la: int, b: str, lb: int) -> Any:
    sc = T.sector_comparison(c.laps(rid, s), a, la, b, lb)
    if sc.empty:
        return C.empty_state("No sector data", "Lap timing missing for these laps.")
    rows = []
    for col in ("lap_time_s", "sector1_s", "sector2_s", "sector3_s"):
        va, vb = sc.iloc[0].get(col), sc.iloc[-1].get(col) if len(sc) > 1 else np.nan
        rows.append((col.replace("_s", "").replace("_", " ").title(), C.laptime(va), C.laptime(vb),
                     C.fmt(vb - va, "+.3f") if pd.notna(va) and pd.notna(vb) else "—"))
    rows.append(("Compound", sc.iloc[0].get("compound"), sc.iloc[-1].get("compound"), ""))
    rows.append(("Tyre age", C.fmt(sc.iloc[0].get("tyre_life"), ".0f"), C.fmt(sc.iloc[-1].get("tyre_life"), ".0f"), ""))
    return C.mini_table(rows, ("", a, b, "Δ B−A"), (1, 2, 3))


def _laps_fig(c: Any, rid: str, s: str, a: str, b: str) -> go.Figure:
    laps = c.laps(rid, s)
    d = laps[laps["driver_code"].isin([a, b]) & laps["lap_time_s"].notna()]
    if d.empty:
        return theme.empty_figure("No lap times")
    # qualifying: keep push laps (<= 107% of the best); race: drop pit/SC laps (> 115% of the median)
    d = d[d["lap_time_s"] <= d["lap_time_s"].min() * 1.07] if s == "Q" else d[d["lap_time_s"] < d["lap_time_s"].median() * 1.15]
    fig = go.Figure()
    for drv, color in ((a, A_COLOR), (b, B_COLOR)):
        g = d[d["driver_code"] == drv]
        fig.add_trace(go.Scatter(x=g["lap_number"], y=g["lap_time_s"], mode="markers", name=drv,
                                 marker=dict(color=color, size=8, symbol=[theme.COMPOUND_SYMBOL.get(x, "circle") for x in g["compound"]]),
                                 customdata=g[["compound", "tyre_life"]].to_numpy(),
                                 hovertemplate=f"{drv} L%{{x}}: %{{y:.3f}} s · %{{customdata[0]}} (age %{{customdata[1]:.0f}})<extra></extra>"))
    fig.update_xaxes(title="Lap")
    fig.update_yaxes(title="Lap time (s)")
    return theme.style(fig, height=320, margin=dict(l=56, r=16, t=36, b=44))
