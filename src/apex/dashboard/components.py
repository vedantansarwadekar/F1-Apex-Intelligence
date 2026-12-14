"""Reusable building blocks of the Apex Holographic Intelligence System (pure functions -> Dash components).

ApexPanel = :func:`panel` (alias :func:`card`), ApexKPI = :func:`kpi` / :func:`kpi_strip`, ApexChart = :func:`graph`,
DriverProfileCard = :func:`driver_card`, ConstructorProfileCard = :func:`constructor_card`,
RiskIndicator = :func:`risk_indicator`. Header / sidebar live in ``apex.dashboard.shell``.
"""

from __future__ import annotations

import itertools
from typing import Any

import pandas as pd
from dash import dash_table, dcc, html

from apex.dashboard import theme

_PANEL_SEQ = itertools.count(1)


def icon(name: str, size: int = 18) -> html.Span:
    return html.Span(className="ico", style={"--ico": f"url('/assets/icons/{name}.svg')", "width": f"{size}px",
                                             "height": f"{size}px"})


def page_head(title: str, sub: str = "", code: str = "", right: Any = None) -> html.Div:
    return html.Div([html.Div([html.H1([html.Span("//", className="slash"), title], className="page-title"),
                               html.Div(sub, className="page-sub")]),
                     html.Div([right, html.Div(code, className="page-code") if code else None],
                              style={"display": "flex", "gap": "10px", "alignItems": "center"})], className="page-head")


def panel(title: str, *children: Any, meta: Any = None, code: str | None = None, className: str = "",
          id: str | None = None) -> html.Div:
    """ApexPanel: translucent technical panel with corner brackets and a code label."""
    code = code or f"P-{next(_PANEL_SEQ) % 100:02d}"
    head = html.Div([html.Div([html.Span(code, className="panel-code"), html.Span(title, className="panel-title")]),
                     html.Div(meta, className="panel-meta") if meta is not None else None], className="panel-head")
    kw = {"id": id} if id else {}
    return html.Div([head, *children], className=f"panel {className}".strip(), **kw)


card = panel  # backwards-compatible name used by existing pages


def kpi(label: str, value: Any, sub: Any = None, title: str | None = None, accent: bool = False) -> html.Div:
    return html.Div([html.Div(label, className="kpi-label"),
                     html.Div(value, className="kpi-value accent" if accent else "kpi-value", title=title or str(value)),
                     html.Div(sub, className="kpi-sub") if sub is not None else None], className="kpi")


def kpi_strip(items: list[Any], id: str | None = None) -> html.Div:
    kw = {"id": id} if id else {}
    return html.Div(items, className="kpi-strip", **kw)


def field(label: str, control: Any, size: str = "") -> html.Div:
    return html.Div([html.Label(label, className="field-label"), control], className=f"field {size}".strip())


def filters(*fields: Any) -> html.Div:
    return html.Div(list(fields), className="filters")


def dropdown(id: Any, options: list[dict[str, Any]] | list[Any], value: Any = None, clearable: bool = False,
             multi: bool = False, placeholder: str = "Select...", **kw: Any) -> dcc.Dropdown:
    return dcc.Dropdown(id=id, options=options, value=value, clearable=clearable, multi=multi,
                        placeholder=placeholder, className="dash-dropdown", **kw)


def radio(id: str, options: list[dict[str, Any]], value: Any, seg: bool = False) -> dcc.RadioItems:
    return dcc.RadioItems(id=id, options=options, value=value, className="seg" if seg else "radio-inline", inline=True)


def note(*children: Any, kind: str = "note") -> html.Div:
    return html.Div(list(children), className=kind)


def assumption(text: str) -> html.Div:
    return html.Div([html.Span("ASSUMPTION", className="tag assumption"), " ", text], className="assume")


def empty_state(title: str, text: str, command: str | None = None) -> html.Div:
    return html.Div([html.Div(title, className="empty-title"), html.Div(text, className="empty-text"),
                     html.Pre(command) if command else None], className="empty")


def dataset_badge(label: str, synthetic: bool) -> html.Span:
    return html.Span([html.Span(className="dot"), label], className=f"chip {'synthetic warn' if synthetic else ''}".strip(),
                     title="Synthetic, clearly-labelled demo data with fictional drivers/teams/circuits" if synthetic
                     else "Real historical data from Jolpica-F1 / OpenF1")


def status(level: str, text: str) -> html.Span:
    return html.Span([html.Span(theme.STATUS_ICON.get(level, "●"), className="icon"), text], className=f"status {level}")


def graph(id: str | dict[str, Any] | None = None, figure: Any = None, height: int | None = None, **kw: Any) -> Any:
    """ApexChart: Plotly graph with a minimal mode bar (PNG export kept) inside a loading wrapper."""
    props: dict[str, Any] = {"config": {"displaylogo": False, "responsive": True,
                                        "toImageButtonOptions": {"format": "png", "scale": 2},
                                        "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}}
    if figure is not None:
        props["figure"] = figure
    if height:
        props["style"] = {"height": f"{height}px"}
    g = dcc.Graph(id=id, **props, **kw) if id is not None else dcc.Graph(**props, **kw)
    return dcc.Loading(g, type="dot", color=theme.CYAN_2, delay_show=250)


def loading(child: Any) -> dcc.Loading:
    return dcc.Loading(child, type="dot", color=theme.CYAN_2, delay_show=250)


LABELS = {
    "position_order": "Pos", "driver_code": "Code", "code": "Code", "full_name": "Driver", "driver_name": "Driver",
    "constructor_name": "Team", "team": "Team", "grid": "Grid", "points": "Pts", "status": "Status", "races": "Starts",
    "avg_finish": "Avg finish", "avg_grid": "Avg grid", "avg_positions_gained": "Avg +/-", "dnfs": "DNF", "dnf_rate": "DNF rate",
    "finish_std": "Finish sd", "p_win": "P(win)", "p_podium": "P(podium)", "p_points": "P(points)", "p_dnf": "P(DNF)",
    "p_dnf_sim": "P(DNF) sim", "exp_position": "Exp. pos", "position_q10": "P10", "position_q90": "P90", "pos_p10": "P10",
    "pos_p90": "P90", "pace_offset_s": "Pace Δ (s/lap)", "mean_stops": "Stops", "lap_number": "Lap", "transcript": "Transcript",
    "predicted_label": "Category", "weak_label": "Rule label", "gold_label": "Gold label", "tone": "Tone",
    "teammate_name": "Teammate", "races_together": "Races", "race_wins": "Race H2H won", "race_comparisons": "Race H2H",
    "race_p_value": "Race p", "quali_wins": "Quali H2H won", "quali_comparisons": "Quali H2H", "quali_p_value": "Quali p",
    "median_gap_to_pole_pct": "Median gap to pole %", "avg_position": "Avg quali pos", "q3_appearances": "Q3",
    "sessions": "Sessions", "mean_s": "Mean (s)", "delta_mean_s": "Δ mean (s)", "std_s": "SD (s)", "p05_s": "P5 (s)",
    "p95_s": "P95 (s)", "prob_best": "P(best)", "strategy": "Strategy", "season": "Season", "race_name": "Grand Prix",
    "wins": "Wins", "podiums": "Podiums", "poles": "Poles", "rank": "Pos", "race_points": "GP pts (excl. sprint)",
}


def _fmt_col(name: str) -> str:
    return LABELS.get(name, name.replace("_", " ").strip())


def table(df: pd.DataFrame, id: str | None = None, page_size: int = 12, columns: list[str] | None = None,
          formats: dict[str, str] | None = None, sort: bool = True, height: int | None = None,
          highlight: tuple[str, Any] | None = None) -> Any:
    """Dark DataTable. ``formats``: col -> python format spec. ``highlight``: (column, value) row to emphasise."""
    if df is None or df.empty:
        return html.Div("No rows.", className="muted small")
    d = df[columns].copy() if columns else df.copy()
    formats = formats or {}
    for c in d.columns:
        if c in formats:
            spec = formats[c]
            d[c] = d[c].map(lambda v, s=spec: "" if pd.isna(v) else format(v, s))
        elif pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}".rstrip("0").rstrip("."))
        elif pd.api.types.is_datetime64_any_dtype(d[c]):
            d[c] = d[c].dt.strftime("%Y-%m-%d")
        else:
            d[c] = d[c].map(lambda v: "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))
    cond: list[dict[str, Any]] = [{"if": {"state": "active"}, "backgroundColor": theme.RAISED, "border": f"1px solid {theme.AXIS}"}]
    if highlight and highlight[0] in d.columns:
        cond.append({"if": {"filter_query": f'{{{highlight[0]}}} = "{highlight[1]}"'},
                     "backgroundColor": "rgba(0,229,255,0.08)", "color": theme.TEXT, "fontWeight": "600"})
    kw: dict[str, Any] = {"id": id} if id else {}
    return dash_table.DataTable(
        data=d.to_dict("records"), columns=[{"name": _fmt_col(c), "id": c} for c in d.columns],
        page_size=page_size, sort_action="native" if sort else "none", style_as_list_view=True,
        style_table={"overflowX": "auto", **({"maxHeight": f"{height}px", "overflowY": "auto"} if height else {})},
        style_header={"backgroundColor": "rgba(0,0,0,0)", "color": theme.MUTED, "fontWeight": "500", "fontSize": "9.5px",
                      "textTransform": "uppercase", "letterSpacing": "0.1em", "border": "none",
                      "borderBottom": f"1px solid {theme.AXIS}", "fontFamily": theme.MONO},
        style_cell={"backgroundColor": "rgba(0,0,0,0)", "color": theme.TEXT_2, "border": "none",
                    "borderBottom": "1px solid rgba(130,148,168,0.12)", "fontFamily": theme.FONT, "fontSize": "12px",
                    "padding": "5px 8px", "textAlign": "left", "maxWidth": "420px", "overflow": "hidden",
                    "textOverflow": "ellipsis"},
        style_data_conditional=cond, **kw,
    )


def mini_table(rows: list[tuple[Any, ...]], header: tuple[str, ...] | None = None, num_cols: tuple[int, ...] = ()) -> html.Table:
    head = html.Thead(html.Tr([html.Th(h, className="num" if i in num_cols else None) for i, h in enumerate(header)])) if header else None
    body = html.Tbody([html.Tr([html.Td(v, className="num" if i in num_cols else None) for i, v in enumerate(r)])
                       for r in rows])
    return html.Table([head, body] if head else [body], className="mini-table")


def provenance_tag(source: str) -> html.Span:
    s = (source or "").lower()
    kind = "estimated" if s.startswith("estimated") else ("assumption" if "assum" in s else "derived")
    return html.Span(kind.upper(), className=f"tag {kind}", title=source)


def fmt(v: Any, spec: str = ".2f", na: str = "—") -> str:
    try:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return na
        return format(v, spec)
    except (TypeError, ValueError):
        return str(v)


def laptime(seconds: float | None) -> str:
    if seconds is None or pd.isna(seconds):
        return "—"
    m, s = divmod(float(seconds), 60)
    return f"{int(m)}:{s:06.3f}" if m else f"{s:.3f}"


# ------------------------------------------------------------------ identity components
def initials(name: str) -> str:
    parts = [p for p in str(name).replace("-", " ").split() if p]
    return (parts[0][0] + parts[-1][0]).upper() if len(parts) >= 2 else str(name)[:2].upper()


def portrait(image_url: str | None, name: str, small: bool = False, credit: str | None = None) -> html.Div:
    """Driver portrait with a monogram fallback (never breaks when the image is missing)."""
    inner: Any = html.Img(src=image_url, alt=name) if image_url else html.Div(initials(name), className="mono")
    box = html.Div(inner, className="portrait sm" if small else "portrait")
    if credit and not small:
        return html.Div([box, html.Div(credit, className="credit")])
    return box


def team_mark(monogram: str, color: str) -> html.Span:
    return html.Span(monogram, className="team-mark", style={"background": color})


def driver_card(id: Any, name: str, sub: str, image_url: str | None, color: str) -> html.Button:
    """DriverProfileCard: clickable compact card (drill-through to the driver profile)."""
    return html.Button([portrait(image_url, name, small=True),
                        html.Div([html.Div(name, className="n"), html.Div(sub, className="s")])],
                       id=id, className="pcard", style={"borderLeft": f"3px solid {color}"}, n_clicks=0)


def constructor_card(id: Any, name: str, sub: str, monogram: str, color: str) -> html.Button:
    """ConstructorProfileCard: clickable team card (drill-through to the constructor profile)."""
    return html.Button([team_mark(monogram, color), html.Div([html.Div(name, className="n"), html.Div(sub, className="s")])],
                       id=id, className="pcard", n_clicks=0)


def risk_indicator(label: str, p: float | None, explanation: str, color: str = theme.AMBER) -> html.Div:
    """RiskIndicator: a probability (never an unexplained score) with a bar and its meaning."""
    if p is None or pd.isna(p):
        return html.Div([html.Div(label, className="lbl"), html.Div("—", className="p"),
                         html.Div("Unavailable: model not trained or no data.", className="exp")], className="risk-ind")
    return html.Div([html.Div(label, className="lbl"), html.Div(f"{p:.0%}", className="p", style={"color": color}),
                     html.Div(html.Span(style={"width": f"{min(max(p, 0), 1) * 100:.1f}%", "background": color}), className="risk-bar"),
                     html.Div(explanation, className="exp")], className="risk-ind")


def export_button(id: str, label: str = "Export CSV") -> html.Div:
    return html.Div([html.Button([icon("download", 14), html.Span(label, style={"marginLeft": "6px"})], id=id, className="btn sm"),
                     dcc.Download(id=f"{id}-dl")], style={"display": "inline-flex"})
