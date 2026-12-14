"""TYR-08 Tyre Degradation & lap-time forecasting (follows the header Grand Prix when it has lap timing)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, dcc, html, no_update

from apex.analytics.historical import representative_laps
from apex.dashboard import components as C
from apex.dashboard import data as D
from apex.dashboard import theme
from apex.models.common import load_card, load_frame
from apex.models.tire_degradation.degradation import (
    degradation_curve,
    driver_degradation,
    expected_stint_length,
)


def layout(state: dict[str, Any] | None = None) -> Any:
    state = state or {}
    c = D.cat()
    races = c.race_options(with_laps_only=True)
    if not races:
        return C.empty_state("No lap timing", "Tyre analysis needs lap-by-lap timing.", "python -m apex ingest openf1")
    trained = load_card(c.dataset, "lap_time", "next_lap") is not None
    vals = [o["value"] for o in races]
    want = state.get("race_id")
    rid = want if want in vals else vals[0]
    drivers = D.driver_options_for_race(c, rid)
    return html.Div([
        C.note(f"{c.race_label(want)} has no lap timing (OpenF1 covers 2023+) - showing the latest race with lap data.",
               kind="note warn") if want and want not in vals else None,
        C.filters(C.field("Race (with lap timing)", C.dropdown("ty-race", races, rid, searchable=True), "wide"),
                  C.field("Drivers (max 4)", C.dropdown("ty-drivers", drivers, [d["value"] for d in drivers[:2]], multi=True), "wide")),
        C.note(html.B("Confounding: "), "lap times also fall as fuel burns off and the track rubbers in, and rise in traffic "
               "or when drivers manage tyres. Raw slopes therefore understate degradation; the pooled model separates tyre "
               "age from the race-lap trend (fuel + track evolution) using pit-stop resets.", kind="warn"),
        C.card("Representative race laps by stint", C.graph("ty-laps"),
               meta="Green-flag, non-pit laps ≤107% of driver median · lines = per-stint OLS fit · symbol = compound"),
        html.Div([C.card("Degradation curves (pooled race model, 95% CI)", C.graph("ty-curves"),
                         meta="Lap-time change vs tyre age, relative to a new reference-compound tyre"),
                  C.card("Driver degradation comparison", C.graph("ty-driver"),
                         meta=html.Span(["Median per-stint slope + fuel ", html.Span("ASSUMPTION", className="tag assumption")]))],
                 className="grid g2"),
        C.card("Pooled degradation estimates & expected stint length", C.loading(html.Div(id="ty-table"))),
        html.Div([C.field("Forecast driver", C.dropdown("ty-f-driver", drivers, drivers[0]["value"] if drivers else None), "narrow"),
                  C.field("Origin lap (end of)", C.dropdown("ty-f-origin", [], None), "narrow")], className="filters"),
        html.Div([C.card("Next 5-lap forecast", C.graph("ty-forecast"),
                         meta="Multi-horizon LightGBM vs naive (last lap) and stint-trend extrapolation"),
                  C.card("Model comparison (test races)", html.Div(id="ty-models"))], className="grid g2"),
        C.card("Forecast error by horizon (test races)", C.graph("ty-horizon")),
        None if trained else C.empty_state("Forecasting models not trained",
                                           "Train the lap-time models to enable forecasts and comparisons.",
                                           "python -m apex train laptime"),
    ], className="stack")


@callback(Output("ty-race", "value", allow_duplicate=True), Input("g-race", "value"), State("ty-race", "options"),
          State("ty-race", "value"), prevent_initial_call=True)
def sync_race(race_id: str | None, opts: list[dict[str, Any]] | None, cur: str | None) -> Any:
    vals = [o["value"] for o in (opts or [])]
    return race_id if race_id in vals and race_id != cur else no_update


@callback(Output("ty-drivers", "options"), Output("ty-drivers", "value"), Output("ty-f-driver", "options"),
          Output("ty-f-driver", "value"), Input("ty-race", "value"), State("ty-drivers", "value"))
def race_changed(rid: str | None, current: list[str] | None) -> Any:
    opts = D.driver_options_for_race(D.cat(), rid)
    vals = [o["value"] for o in opts]
    keep = [v for v in (current or []) if v in vals] or vals[:2]
    return opts, keep, opts, keep[0] if keep else None


@callback(Output("ty-laps", "figure"), Output("ty-curves", "figure"), Output("ty-driver", "figure"),
          Output("ty-table", "children"), Input("ty-race", "value"), Input("ty-drivers", "value"))
def render(rid: str | None, drivers: list[str] | None) -> Any:
    c = D.cat()
    e = theme.empty_figure("Select a race")
    if not rid:
        return e, e, e, None
    laps = c.laps(rid)
    clean = representative_laps(laps)
    drivers = (drivers or [])[:4]
    cmap = theme.color_map(drivers)
    f1 = go.Figure()
    for d in drivers:
        g = clean[clean["driver_code"] == d]
        f1.add_trace(go.Scatter(x=g["lap_number"], y=g["lap_time_s"], mode="markers", name=d,
                                marker=dict(color=cmap[d], size=7, symbol=[theme.COMPOUND_SYMBOL.get(x, "circle") for x in g["compound"]]),
                                customdata=g[["compound", "tyre_life", "stint"]].to_numpy(),
                                hovertemplate=f"{d} L%{{x}}: %{{y:.3f}} s · %{{customdata[0]}} age %{{customdata[1]:.0f}}<extra></extra>"))
        for _, sg in g.groupby("stint"):
            if len(sg) >= 5 and sg["tyre_life"].notna().all():
                b, a = np.polyfit(sg["tyre_life"], sg["lap_time_s"], 1)
                f1.add_trace(go.Scatter(x=sg["lap_number"], y=a + b * sg["tyre_life"], mode="lines", showlegend=False,
                                        line=dict(color=cmap[d], width=2), hovertemplate=f"{d} stint slope {b:+.3f} s/lap<extra></extra>"))
    f1.update_xaxes(title="Race lap")
    f1.update_yaxes(title="Lap time (s)")
    theme.style(f1, height=380)

    pooled = load_frame(c.dataset, "tire_degradation", "pooled_race_models")
    pr = pooled[pooled["race_id"] == rid] if pooled is not None else pd.DataFrame()
    if pr.empty:
        f2 = theme.empty_figure("No pooled model (train lap-time models or too few clean laps)")
        tbl: Any = C.empty_state("No estimates", "Train the lap-time / degradation models.", "python -m apex train laptime")
    else:
        model = {"degradation": {r.compound: {"slope_s_per_lap": r.slope_s_per_lap, "ci_low": r.ci_low, "ci_high": r.ci_high}
                                 for r in pr.itertuples()},
                 "compound_offsets": {r.compound: r.offset_s for r in pr.itertuples()}}
        curve = degradation_curve(model, max_age=40)
        f2 = go.Figure()
        for comp, g in curve.groupby("compound"):
            col = theme.COMPOUND_SERIES.get(comp, theme.OTHER)
            f2.add_trace(go.Scatter(x=list(g["tyre_age"]) + list(g["tyre_age"][::-1]), y=list(g["high"]) + list(g["low"][::-1]),
                                    fill="toself", fillcolor="rgba(150,150,150,0.10)", line=dict(width=0), hoverinfo="skip",
                                    showlegend=False))
            f2.add_trace(go.Scatter(x=g["tyre_age"], y=g["delta_s"], mode="lines", name=comp, line=dict(color=col, width=2),
                                    hovertemplate=f"{comp} age %{{x}}: %{{y:+.2f}} s<extra></extra>"))
            last = g.iloc[-1]
            f2.add_annotation(x=last["tyre_age"], y=last["delta_s"], text=comp, showarrow=False, xanchor="left", xshift=4,
                              font=dict(color=theme.TEXT_2, size=10))
        f2.update_xaxes(title="Tyre age (laps)")
        f2.update_yaxes(title="Δ lap time (s)")
        theme.style(f2, height=340, margin=dict(l=56, r=60, t=36, b=44))
        from apex.strategy.calibration import get_params

        try:
            p = get_params(c, rid)
            pit_loss = p.pit_loss_s
        except Exception:
            pit_loss = float("nan")
        rows = []
        for r in pr.itertuples():
            rows.append({"compound": r.compound, "slope_s_per_lap": r.slope_s_per_lap, "ci_low": r.ci_low, "ci_high": r.ci_high,
                         "laps": r.laps, "offset_vs_ref_s": r.offset_s, "lap_trend_s_per_lap": r.lap_trend_s_per_lap,
                         "r2": r.r2, "crossover_stint_len_laps": expected_stint_length(r.slope_s_per_lap, pit_loss)})
        t = pd.DataFrame(rows)
        tbl = html.Div([C.table(t, formats={"slope_s_per_lap": "+.4f", "ci_low": "+.4f", "ci_high": "+.4f", "offset_vs_ref_s": "+.3f",
                                             "lap_trend_s_per_lap": "+.4f", "r2": ".2f", "crossover_stint_len_laps": ".1f", "laps": ".0f"},
                                sort=False),
                        html.Div(f"Crossover stint length = tyre age at which accumulated degradation equals the pit loss "
                                 f"({pit_loss:.1f} s) under linear degradation - a heuristic, see Strategy Optimizer for the "
                                 "optimised windows.", className="muted small")])
    fits = load_frame(c.dataset, "tire_degradation", "stint_fits")
    dd = driver_degradation(fits, rid) if fits is not None else pd.DataFrame()
    if dd.empty:
        f3 = theme.empty_figure("No per-stint fits")
    else:
        f3 = go.Figure()
        for comp in ("SOFT", "MEDIUM", "HARD"):
            g = dd[dd["compound"] == comp].sort_values("median_fuel_corrected_slope")
            if g.empty:
                continue
            f3.add_trace(go.Bar(x=g["driver_code"], y=g["median_fuel_corrected_slope"], name=comp,
                                marker=dict(color=theme.COMPOUND_SERIES[comp]), customdata=g[["laps", "median_raw_slope"]].to_numpy(),
                                hovertemplate=f"%{{x}} {comp}: %{{y:+.3f}} s/lap (raw %{{customdata[1]:+.3f}}, %{{customdata[0]}} laps)<extra></extra>"))
        f3.update_yaxes(title="Fuel-corrected slope (s/lap)")
        theme.style(f3, height=340, barmode="group", bargap=0.25, bargroupgap=0.06)
    return f1, f2, f3, tbl


@callback(Output("ty-f-origin", "options"), Output("ty-f-origin", "value"), Input("ty-f-driver", "value"),
          State("ty-race", "value"))
def origins(driver: str | None, rid: str | None) -> Any:
    if not (driver and rid):
        return [], None
    from apex.models.lap_time.forecast import usable_origins

    o = usable_origins(D.cat(), rid, driver)
    opts = [{"label": f"Lap {x}", "value": x} for x in o]
    return opts, (o[len(o) // 3] if o else None)


@callback(Output("ty-forecast", "figure"), Input("ty-f-origin", "value"), State("ty-f-driver", "value"), State("ty-race", "value"))
def forecast(origin: int | None, driver: str | None, rid: str | None) -> Any:
    if not (origin and driver and rid):
        return theme.empty_figure("Select a driver and origin lap")
    from apex.models.lap_time.forecast import forecast_stint

    c = D.cat()
    fc = forecast_stint(c, rid, driver, int(origin))
    if fc.empty:
        return theme.empty_figure("Forecast unavailable (model not trained or unusable origin)")
    clean = representative_laps(c.laps(rid))
    hist = clean[(clean["driver_code"] == driver) & clean["lap_number"].between(origin - 10, origin)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["lap_number"], y=hist["lap_time_s"], mode="markers", name="History",
                             marker=dict(color=theme.OTHER, size=7), hovertemplate="L%{x}: %{y:.3f} s<extra></extra>"))
    fig.add_trace(go.Scatter(x=fc["lap"], y=fc["predicted_s"], mode="lines+markers", name="LightGBM forecast",
                             line=dict(color=theme.SERIES[0]), marker=dict(color=theme.SERIES[0]),
                             hovertemplate="L%{x}: forecast %{y:.3f} s<extra></extra>"))
    fig.add_trace(go.Scatter(x=fc["lap"], y=fc["naive_s"], mode="lines", name="Naive", line=dict(color=theme.SERIES[1], width=2),
                             hovertemplate="naive %{y:.3f} s<extra></extra>"))
    fig.add_trace(go.Scatter(x=fc["lap"], y=fc["trend_s"], mode="lines", name="Trend", line=dict(color=theme.SERIES[2], width=2),
                             hovertemplate="trend %{y:.3f} s<extra></extra>"))
    act = fc.dropna(subset=["actual_s"])
    fig.add_trace(go.Scatter(x=act["lap"], y=act["actual_s"], mode="markers", name="Actual",
                             marker=dict(symbol="circle-open", size=11, color=theme.TEXT, line=dict(width=2)),
                             hovertemplate="actual %{y:.3f} s<extra></extra>"))
    fig.add_vline(x=origin + 0.5, line=dict(color=theme.MUTED, width=1))
    fig.update_xaxes(title="Lap")
    fig.update_yaxes(title="Lap time (s)")
    return theme.style(fig, height=340)


@callback(Output("ty-models", "children"), Output("ty-horizon", "figure"), Input("ty-race", "value"))
def models(_: Any) -> Any:
    c = D.cat()
    card = load_card(c.dataset, "lap_time", "next_lap")
    if not card:
        return C.empty_state("Not trained", "python -m apex train laptime"), theme.empty_figure("Not trained")
    comp = pd.DataFrame(card["metrics"]["comparison"]).sort_values("test_mae")
    tbl = html.Div([C.table(comp, columns=[k for k in ("model", "family", "val_mae", "test_mae", "test_rmse",
                                                       "test_skill_vs_naive", "n_test") if k in comp],
                            formats={"val_mae": ".3f", "test_mae": ".3f", "test_rmse": ".3f", "test_skill_vs_naive": "+.1%",
                                     "n_test": ".0f"}, page_size=14, sort=False),
                    html.Div(f"Selected for inference: {card['metrics']['best']['model']} (lowest validation MAE). "
                             f"{card['validation']} Sequence models are scored on consecutive-lap windows (slightly "
                             "different test rows).", className="muted small")])
    hz = pd.DataFrame(card["metrics"]["by_horizon"])
    fig = go.Figure()
    series = [("lightgbm_multi_mae", "LightGBM (multi-horizon)"), ("naive_mae", "Naive"), ("moving_average_mae", "3-lap mean"),
              ("trend_mae", "Trend extrapolation"), ("arima_mae", "ARIMA(1,0,0)+trend")]
    for i, (col, name) in enumerate([s for s in series if s[0] in hz]):
        fig.add_trace(go.Scatter(x=hz["horizon"], y=hz[col], mode="lines+markers", name=name,
                                 line=dict(color=theme.series_color(i)), marker=dict(color=theme.series_color(i)),
                                 hovertemplate=f"{name} h=%{{x}}: MAE %{{y:.3f}} s<extra></extra>"))
    fig.update_xaxes(title="Forecast horizon (laps ahead)", dtick=1)
    fig.update_yaxes(title="MAE (s)", rangemode="tozero")
    return tbl, theme.style(fig, height=320)


_ = dcc
