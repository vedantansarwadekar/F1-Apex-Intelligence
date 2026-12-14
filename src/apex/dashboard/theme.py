"""APEX HOLOGRAPHIC INTELLIGENCE SYSTEM - design tokens and Plotly template.

Chrome: deep navy surfaces, thin cyan technical lines, Chakra Petch display type (OFL, bundled).
Data colours (validated with the dataviz palette validator against the panel surface #101A27):
* categorical slots in FIXED order (identity; never by rank): worst adjacent CVD dE 8.4, all >= 3:1 contrast
* emphasis pattern: the selected entity uses the dynamic theme accent, everything else MUTED_MARK
* sequential: one cyan hue, receding to the surface at zero
* diverging: cyan <-> red with neutral slate midpoint
* status colours reserved for state (always with icon + label)
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

# ---- surfaces & ink
PAGE = "#070B12"
SURFACE_2 = "#0B111B"
SURFACE = "#101A27"          # panel background (validator surface)
RAISED = "#16233A"
TEXT = "#EAF4FF"
TEXT_2 = "#B4C3D3"
MUTED = "#8294A8"
GRID = "#16253A"
AXIS = "#22344D"
BORDER = "rgba(0,229,255,0.14)"
CYAN = "#00E5FF"
CYAN_2 = "#00A8CC"
AMBER = "#FFB547"
RED = "#FF3131"
ACCENT = CYAN                # default dynamic accent
MUTED_MARK = "#33465E"       # de-emphasised marks (non-selected entities)

SERIES = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"]
OTHER = MUTED_MARK
SEQUENTIAL = ["#0E2A3B", "#0B3D52", "#0A546B", "#086C86", "#0686A3", "#05A1C2", "#22BCDB", "#5ED3EC", "#9FE7F6",
              "#D6F7FC"]
SEQ_SCALE = [[0.0, "#111C2A"], [0.08, "#0E2A3B"]] + \
    [[0.18 + 0.82 * i / (len(SEQUENTIAL) - 2), c] for i, c in enumerate(SEQUENTIAL[1:])]
DIVERGING = [[0.0, "#0A93B8"], [0.25, "#38C6E0"], [0.5, "#2A3A50"], [0.75, "#FF7A6E"], [1.0, "#FF3131"]]
STATUS = {"good": "#00E676", "warning": "#FFB547", "serious": "#FF8A4C", "critical": "#FF3131"}
STATUS_ICON = {"good": "●", "warning": "▲", "serious": "◆", "critical": "■"}
# Compounds are categorical identities (validated all-pairs; worst CVD dE 6.9 -> always paired with a symbol).
COMPOUND_SERIES = {"SOFT": "#d55181", "MEDIUM": "#c98500", "HARD": "#3987e5", "INTERMEDIATE": "#008300",
                   "WET": "#9085e9", "UNKNOWN": MUTED_MARK}
COMPOUND_SYMBOL = {"SOFT": "circle", "MEDIUM": "square", "HARD": "diamond", "INTERMEDIATE": "triangle-up",
                   "WET": "triangle-down", "UNKNOWN": "x"}
FONT = '"Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
DISPLAY = '"Chakra Petch", "Segoe UI", system-ui, sans-serif'
MONO = '"JetBrains Mono", "Cascadia Mono", Consolas, monospace'


def series_color(i: int) -> str:
    return SERIES[i] if i < len(SERIES) else OTHER


def color_map(keys: list[str]) -> dict[str, str]:
    """Stable entity -> color assignment (first 8 in given order, rest folded to OTHER)."""
    return {k: series_color(i) for i, k in enumerate(keys)}


def emphasis(keys: list[str], selected: str | list[str] | None, accent: str = CYAN) -> list[str]:
    """Cross-highlight colours: selected entities in the accent, the rest muted."""
    sel = {selected} if isinstance(selected, str) else set(selected or [])
    if not sel:
        return [accent] * len(keys)
    return [accent if k in sel else MUTED_MARK for k in keys]


def register_template() -> None:
    axis = dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickcolor=AXIS, showline=True, linewidth=1,
                gridwidth=1, tickfont=dict(color=MUTED, size=10.5, family=FONT),
                title=dict(font=dict(color=TEXT_2, size=11, family=FONT)), ticks="outside", ticklen=3)
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT, color=TEXT_2, size=11.5),
        colorway=SERIES, title=dict(font=dict(color=TEXT, size=13, family=DISPLAY), x=0.0, xanchor="left"),
        xaxis=axis, yaxis=axis, margin=dict(l=52, r=14, t=30, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_2, size=10.5), orientation="h", y=1.02, x=0,
                    yanchor="bottom", xanchor="left"),
        hoverlabel=dict(bgcolor="#0B1624", bordercolor=CYAN_2, font=dict(color=TEXT, family=FONT, size=11.5)),
        hovermode="closest",
        colorscale=dict(sequential=SEQ_SCALE, diverging=DIVERGING),
        bargap=0.28, polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(gridcolor=GRID, linecolor=AXIS),
                                angularaxis=dict(gridcolor=GRID, linecolor=AXIS)),
    )
    t.data.scatter = [go.Scatter(line=dict(width=2), marker=dict(size=8, line=dict(width=1.5, color=SURFACE)))]
    t.data.bar = [go.Bar(marker=dict(line=dict(width=0), cornerradius=3))]
    pio.templates["apex_holo"] = t
    pio.templates["apex_dark"] = t  # backwards-compatible name
    pio.templates.default = "apex_holo"


def empty_figure(message: str, height: int = 240) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                       font=dict(color=MUTED, size=12, family=FONT))
    fig.update_layout(height=height, xaxis=dict(visible=False), yaxis=dict(visible=False),
                      margin=dict(l=10, r=10, t=10, b=10))
    return fig


def style(fig: go.Figure, height: int = 320, title: str | None = None, **layout: object) -> go.Figure:
    fig.update_layout(height=height, **({"title": title} if title else {}), **layout)
    return fig
