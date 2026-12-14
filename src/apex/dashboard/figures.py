"""Reusable Plotly figures of the command center (CircuitMap, StrategyTimeline, standings, lap charts).

Colour semantics: the selected / focused entity uses the dynamic theme accent; non-selected entities use
``theme.MUTED_MARK`` (cross-highlighting). Multi-entity charts without a selection use the validated
categorical slots in fixed order with direct end labels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from apex.dashboard import theme
from apex.dashboard.themes import circuit_xy, rgba


def _rotate(x: np.ndarray, y: np.ndarray, deg: float) -> tuple[np.ndarray, np.ndarray]:
    a = np.radians(deg)
    return x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)


def circuit_rotation(cat: Any, circuit_id: str) -> float:
    for t in ("circuit_layouts", "circuit_corners"):
        if cat.wh.has(t):
            df = cat.table(t)
            df = df[df["circuit_key"] == circuit_id] if not df.empty else df
            if not df.empty and "rotation" in df and df["rotation"].notna().any():
                return float(df["rotation"].dropna().iloc[0])
    return 0.0


def circuit_map(cat: Any, circuit_id: str | None, accent: str = theme.CYAN, height: int = 380, turns: bool = True,
                highlight: pd.DataFrame | None = None, overlay: pd.DataFrame | None = None,
                overlay_name: str = "", title_text: str | None = None) -> go.Figure:
    """CircuitMap: MultiViewer geometry (rotated like broadcast maps) with a holographic glow line.

    ``highlight``: x/y points of a section to emphasise. ``overlay``: x/y/value/label points (e.g. incidents)."""
    if not circuit_id:
        return theme.empty_figure("Select a circuit", height)
    xy = circuit_xy(cat, circuit_id)
    if len(xy) < 8:
        return theme.empty_figure("No circuit geometry available for this venue (MultiViewer data covers 2023+ venues)", height)
    rot = circuit_rotation(cat, circuit_id)
    x, y = _rotate(xy["x"].to_numpy(float), xy["y"].to_numpy(float), rot)
    x, y = np.append(x, x[0]), np.append(y, y[0])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=rgba(accent, 0.16), width=14), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=rgba(accent, 0.38), width=6), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=accent, width=1.6), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=[x[0]], y=[y[0]], mode="markers", marker=dict(symbol="square", size=8, color=theme.TEXT),
                             hovertemplate="Start / finish reference<extra></extra>", showlegend=False))
    if highlight is not None and not highlight.empty:
        hx, hy = _rotate(highlight["x"].to_numpy(float), highlight["y"].to_numpy(float), rot)
        fig.add_trace(go.Scatter(x=hx, y=hy, mode="lines", line=dict(color=theme.AMBER, width=6), name="Selected section",
                                 hoverinfo="skip"))
    corners = cat.circuit_corners(circuit_id, "corner")
    if turns and not corners.empty:
        cx, cy = _rotate(corners["x"].to_numpy(float), corners["y"].to_numpy(float), rot)
        labels = [f"{int(n)}{lt or ''}" for n, lt in zip(corners["number"], corners.get("letter", [""] * len(corners)), strict=False)]
        fig.add_trace(go.Scatter(x=cx, y=cy, mode="markers+text", text=labels,
                                 textposition="top center", textfont=dict(color=theme.TEXT_2, size=9, family=theme.MONO),
                                 marker=dict(size=7, color=theme.SURFACE, line=dict(color=accent, width=1.2)),
                                 customdata=[["turn", lab] for lab in labels],
                                 hovertemplate="Turn %{text}<br><i>click for corner detail</i><extra></extra>", showlegend=False))
    if overlay is not None and not overlay.empty:
        ox, oy = _rotate(overlay["x"].to_numpy(float), overlay["y"].to_numpy(float), rot)
        fig.add_trace(go.Scatter(x=ox, y=oy, mode="markers", name=overlay_name,
                                 marker=dict(size=8 + 4 * np.sqrt(overlay["value"].clip(lower=0)), color=overlay["value"],
                                             colorscale=theme.SEQ_SCALE, line=dict(width=1, color=theme.SURFACE), showscale=True,
                                             colorbar=dict(thickness=8, outlinewidth=0, tickfont=dict(color=theme.MUTED, size=9),
                                                           title=dict(text=overlay_name, font=dict(color=theme.MUTED, size=10)))),
                                 customdata=overlay[["label", "value"]].to_numpy(),
                                 hovertemplate="%{customdata[0]}: %{customdata[1]:.0f}<extra></extra>"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    if title_text:
        fig.add_annotation(x=0, y=1, xref="paper", yref="paper", xanchor="left", yanchor="top", text=title_text,
                           showarrow=False, font=dict(color=theme.TEXT_2, size=11, family=theme.DISPLAY))
    return theme.style(fig, height=height, margin=dict(l=6, r=6, t=6, b=6), showlegend=False, dragmode="pan")


def standings_bars(df: pd.DataFrame, label: str, value: str, key: str, selected: Any, accent: str, height: int = 330,
                   hover: str | None = None, top: int = 10, unit: str = "pts", left: int | None = None) -> go.Figure:
    if df is None or df.empty:
        return theme.empty_figure("No standings", height)
    d = df.head(top).iloc[::-1]
    colors = theme.emphasis(list(d[key]), selected, accent)
    fig = go.Figure(go.Bar(x=d[value], y=d[label], orientation="h", marker=dict(color=colors),
                           text=d[value].map(lambda v: f"{v:g}"), textposition="outside", cliponaxis=False,
                           textfont=dict(color=theme.TEXT_2, size=10.5), customdata=d[[key, hover or label]].to_numpy(),
                           hovertemplate=f"%{{customdata[1]}}: %{{x:g}} {unit}<br><i>click to focus</i><extra></extra>"))
    fig.update_yaxes(showgrid=False, tickfont=dict(family=theme.MONO, size=10.5))
    fig.update_xaxes(title=unit, showgrid=True)
    longest = int(d[label].astype(str).str.len().max()) if len(d) else 8
    return theme.style(fig, height=height, margin=dict(l=left or min(190, 22 + 7 * longest), r=36, t=8, b=36))


def points_progression(prog: pd.DataFrame, focus: str | None, accent: str, top_ids: list[str], height: int = 340,
                       key: str = "driver_id", label: str = "driver_code") -> go.Figure:
    if prog is None or prog.empty:
        return theme.empty_figure("No points data", height)
    fig = go.Figure()
    cmap = theme.color_map(top_ids)
    labels: list[tuple[float, float, str, str]] = []
    for k, g in prog.groupby(key):
        name = str(g[label].iloc[0]) if label in g else str(k)
        is_top, is_focus = k in cmap, k == focus
        if focus:
            color, width, show = (accent, 3, True) if is_focus else (theme.MUTED_MARK, 1, False)
        else:
            color, width, show = (cmap.get(k, theme.GRID), 2 if is_top else 1, is_top)
        fig.add_trace(go.Scatter(x=g["round"], y=g["cumulative_points"], mode="lines", name=name, line=dict(color=color, width=width),
                                 customdata=np.column_stack([np.full(len(g), k), g.get("race_name", pd.Series([""] * len(g))).to_numpy()]),
                                 hovertemplate=f"{name} · %{{customdata[1]}}: %{{y:g}} pts<extra></extra>", showlegend=False,
                                 opacity=1 if (show or not focus) else 0.6))
        if show or is_focus:
            last = g.iloc[-1]
            labels.append((float(last["round"]), float(last["cumulative_points"]), name, color if is_focus else theme.TEXT_2))
    ymax = float(prog["cumulative_points"].max() or 1)
    for x, y, text, col in dodge_labels(labels, min_gap=ymax * 0.045):
        fig.add_annotation(x=x, y=y, text=text, showarrow=False, xanchor="left", xshift=5,
                           font=dict(color=col, size=10, family=theme.MONO))
    fig.update_xaxes(title="Round", dtick=2)
    fig.update_yaxes(title="Points")
    return theme.style(fig, height=height, margin=dict(l=50, r=44, t=10, b=36))


def dodge_labels(labels: list[tuple[float, float, str, str]], min_gap: float) -> list[tuple[float, float, str, str]]:
    """Spread direct end-labels vertically so none is closer than ``min_gap`` to its neighbour (keeps order)."""
    out = sorted(labels, key=lambda t: t[1])
    ys = [t[1] for t in out]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    return [(t[0], y, t[2], t[3]) for t, y in zip(out, ys, strict=False)]


def stint_gantt(stints: pd.DataFrame, order: list[str], height: int | None = None, title_note: str = "",
                pits: pd.DataFrame | None = None) -> go.Figure:
    """StrategyTimeline: horizontal stints per driver/strategy (compound colour + symbol legend)."""
    if stints is None or stints.empty:
        return theme.empty_figure("No stint data", height or 300)
    fig = go.Figure()
    shown: set[str] = set()
    for comp in ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "UNKNOWN"]:
        s = stints[stints["compound"] == comp]
        if s.empty:
            continue
        fig.add_trace(go.Bar(y=s["who"], x=s["end"] - s["start"] + 1, base=s["start"] - 0.5, orientation="h", name=comp.title(),
                             marker=dict(color=theme.COMPOUND_SERIES.get(comp, theme.MUTED_MARK), line=dict(color=theme.SURFACE, width=2)),
                             customdata=np.column_stack([s["start"], s["end"], s.get("age0", pd.Series([np.nan] * len(s)))]),
                             hovertemplate="%{y}: " + comp.title() + " laps %{customdata[0]}-%{customdata[1]}<extra></extra>",
                             showlegend=comp not in shown))
        shown.add(comp)
    if pits is not None and not pits.empty:
        fig.add_trace(go.Scatter(x=pits["lap"], y=pits["who"], mode="markers", name="Pit stop", marker=dict(symbol="line-ns-open",
                                 size=14, color=theme.TEXT, line=dict(width=2)), hovertemplate="%{y}: pit lap %{x}<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=order[::-1], showgrid=False, tickfont=dict(family=theme.MONO, size=10))
    fig.update_xaxes(title="Lap" + (f" · {title_note}" if title_note else ""))
    return theme.style(fig, height=height or max(260, 70 + 22 * len(order)), barmode="overlay", bargap=0.35,
                       margin=dict(l=110, r=14, t=34, b=40))


def stints_from_laps(laps: pd.DataFrame) -> pd.DataFrame:
    if laps.empty:
        return pd.DataFrame()
    g = laps.dropna(subset=["stint"]).groupby(["driver_code", "stint"])
    s = g.agg(start=("lap_number", "min"), end=("lap_number", "max"), compound=("compound", "first"),
              age0=("tyre_life", "min")).reset_index()
    s["who"] = s["driver_code"]
    return s


def position_chart(laps: pd.DataFrame, order: list[str], focus: list[str] | None, accent: str, height: int = 460,
                   events: pd.DataFrame | None = None) -> go.Figure:
    """Lap chart: running position by lap (from timing data), focused drivers highlighted."""
    if laps.empty:
        return theme.empty_figure("No lap timing for this race (OpenF1 coverage starts in 2023)", height)
    fig = go.Figure()
    cmap = theme.color_map(order[:8])
    for code in order:
        g = laps[laps["driver_code"] == code].sort_values("lap_number")
        if g.empty:
            continue
        if focus:
            on = code in focus
            color, width, op = (accent if on else theme.MUTED_MARK), (3 if on else 1), (1 if on else 0.55)
        else:
            color, width, op = cmap.get(code, theme.MUTED_MARK), (2 if code in cmap else 1), 1
        fig.add_trace(go.Scatter(x=g["lap_number"], y=g["position"], mode="lines", name=code, line=dict(color=color, width=width),
                                 opacity=op, customdata=np.full(len(g), code),
                                 hovertemplate=f"{code} lap %{{x}}: P%{{y}}<extra></extra>", showlegend=False))
        last = g.iloc[-1]
        fig.add_annotation(x=last["lap_number"], y=last["position"], text=code, showarrow=False, xanchor="left", xshift=4,
                           font=dict(size=9, family=theme.MONO, color=color if (focus and code in focus) or not focus else theme.MUTED))
    if events is not None and not events.empty:
        for e in events.itertuples():
            fig.add_vrect(x0=e.start_lap - 0.5, x1=e.end_lap + 0.5, fillcolor=theme.AMBER if e.event_type != "RED" else theme.RED,
                          opacity=0.10, line_width=0)
            fig.add_annotation(x=e.start_lap, y=1.0, yref="paper", text=e.event_type, showarrow=False, yanchor="bottom",
                               font=dict(size=9, color=theme.AMBER, family=theme.MONO))
    fig.update_yaxes(autorange="reversed", dtick=1, title="Position", showgrid=False)
    fig.update_xaxes(title="Lap")
    return theme.style(fig, height=height, margin=dict(l=44, r=40, t=24, b=40))
