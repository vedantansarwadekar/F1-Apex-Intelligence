"""RIQ-02 Race Intelligence - model forecasts (qualifying/race outcome models) and the Monte Carlo race simulator.

Both panels are the existing, tested predictor and simulator; this page syncs them to the header Grand Prix and adds a
status line saying exactly which outputs exist for the selected race (never shows an untrained model's output).
"""

from __future__ import annotations

from typing import Any

from dash import Input, Output, State, callback, dcc, html, no_update

from apex.dashboard import components as C
from apex.dashboard import data as D
from apex.dashboard.pages import predictor, simulator
from apex.models.common import load_card

PAGE = "rq"


def _tab(label: str, value: str, child: Any) -> dcc.Tab:
    return dcc.Tab(label=label, value=value, children=html.Div(child, className="stack", style={"paddingTop": "12px"}),
                   className="apex-tab", selected_className="apex-tab--selected")


def layout(state: dict[str, Any] | None = None) -> Any:
    state = state or {}
    c = D.cat()
    if not c.available():
        return C.empty_state("No data", "Load a dataset first (Settings).")
    rid = state.get("race_id")
    return html.Div([
        html.Div(id="rq-head"),
        dcc.Tabs(id="rq-tabs", value="forecast", className="apex-tabs", children=[
            _tab("Outcome forecast · ML models", "forecast", predictor.layout(rid)),
            _tab("Race simulator · Monte Carlo", "simulator", simulator.layout(rid)),
        ]),
    ], className="stack")


@callback(Output("rq-head", "children"), Input("g-race", "value"))
def head(race_id: str | None) -> Any:
    c = D.cat()
    row = D.race_row(c, race_id)
    if row is None:
        return C.note("Select a Grand Prix in the header.")
    upcoming = not bool(row.get("has_results"))
    laps = race_id in set(c.lap_race_ids())
    trained = bool(load_card(c.dataset, "race_prediction", "win_pre") or load_card(c.dataset, "race_prediction", "win_post"))
    bt = race_id in predictor.backtest_races(c.dataset) if trained else False
    chips = [html.Span([html.Span(className="dot"), "Upcoming" if upcoming else "Completed"], className="chip opt" if upcoming else "chip")]
    if not trained:
        chips.append(html.Span([html.Span(className="dot"), "Race models not trained"], className="chip crit"))
    elif upcoming:
        chips.append(html.Span([html.Span(className="dot"), "Live forecast available"], className="chip"))
    else:
        chips.append(html.Span([html.Span(className="dot"), "Out-of-sample backtest" if bt else "No backtest for this race"],
                               className="chip" if bt else "chip warn"))
    chips.append(html.Span([html.Span(className="dot"), "Simulator: race-day replay available" if laps else
                            ("Simulator: pre-race mode" if upcoming else "Simulator needs lap data (2023+)")],
                           className="chip" if (laps or upcoming) else "chip warn"))
    return html.Div([html.Div([html.Span(c.race_label(race_id), className="panel-title"), *chips], className="row",
                              style={"gap": "8px", "flexWrap": "wrap", "alignItems": "center"}),
                     html.Div("Forecasts come from season-based rolling-origin backtested models; simulator probabilities are "
                              "outputs of the explicitly defined Monte Carlo model (see Assumptions), not guarantees.",
                              className="muted small", style={"marginTop": "6px"})], className="panel")


@callback(Output("pr-race", "value", allow_duplicate=True), Input("g-race", "value"), State("pr-race", "options"),
          State("pr-race", "value"), prevent_initial_call=True)
def sync_forecast(race_id: str | None, opts: list[dict[str, Any]] | None, cur: str | None) -> Any:
    vals = [o["value"] for o in (opts or [])]
    return race_id if race_id in vals and race_id != cur else no_update


@callback(Output("si-race", "value", allow_duplicate=True), Input("g-race", "value"), State("si-race", "options"),
          State("si-race", "value"), prevent_initial_call=True)
def sync_simulator(race_id: str | None, opts: list[dict[str, Any]] | None, cur: str | None) -> Any:
    vals = [o["value"] for o in (opts or [])]
    return race_id if race_id in vals and race_id != cur else no_update
