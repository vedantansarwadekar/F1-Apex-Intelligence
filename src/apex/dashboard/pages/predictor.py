"""Race Predictor - qualifying & race outcome probabilities, explanations and model comparison."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, callback, html

from apex.dashboard import components as C
from apex.dashboard import data as D
from apex.dashboard import theme
from apex.features.race_features import FEATURE_DESCRIPTIONS
from apex.models.common import load_card, load_frame
from apex.models.race_prediction.predict import (
    backtest_races,
    explain_prediction,
    global_importance,
    race_predictions,
)
from apex.models.race_prediction.trainer import TASKS

TASK_OPTIONS = [{"label": f"{v['title']}", "value": k} for k, v in TASKS.items()]


def _race_options(c: Any) -> list[dict[str, Any]]:
    opts = []
    nxt = c.next_race()
    if nxt is not None:
        opts.append({"label": f"UPCOMING · {int(nxt['season'])} {nxt['race_name']}", "value": str(nxt["race_id"])})
    bt = backtest_races(c.dataset)
    for o in c.race_options():
        if o["value"] in bt:
            opts.append({"label": f"Backtest · {o['label']}", "value": o["value"]})
    return opts


def layout(race_id: str | None = None) -> Any:
    """Outcome forecast panel (embedded in Race Intelligence). ``race_id``: preselect the header race if available."""
    c = D.cat()
    if not c.available():
        return C.empty_state("No data", "Load a dataset first (Settings).")
    opts = _race_options(c)
    if not load_card(c.dataset, "race_prediction", "win_post") and not load_card(c.dataset, "race_prediction", "win_pre"):
        return C.empty_state("Race models are not trained",
                             "Train the qualifying / race prediction models (season-based rolling-origin backtests). "
                             "This takes a few minutes on CPU.", "python -m apex train race")
    vals = [o["value"] for o in opts]
    value = race_id if race_id in vals else (vals[0] if vals else None)
    return html.Div([
        C.filters(
            C.field("Race (upcoming or backtest)", C.dropdown("pr-race", opts, value, searchable=True), "wide"),
            C.field("Prediction mode", C.radio("pr-mode", [{"label": "Pre-qualifying", "value": "pre"},
                                                           {"label": "Post-qualifying", "value": "post"}], "pre")),
        ),
        html.Div(id="pr-message"),
        html.Div([C.card("Win probability", C.graph("pr-win"), meta="Normalised within the race (sums to 100%)"),
                  C.card("Podium probability", C.graph("pr-podium"))], className="grid g2"),
        C.card("Expected finishing position with 80% interval (LightGBM quantiles)", C.graph("pr-position"),
               meta="Hollow marker = actual result (backtest races)"),
        C.card("Prediction table", C.loading(html.Div(id="pr-table"))),
        html.Div([
            C.card("Why? Driver-level explanation (TreeSHAP)",
                   html.Div([C.field("Driver", C.dropdown("pr-x-driver", [], None), "wide"),
                             C.field("Target", C.dropdown("pr-x-task", [{"label": "Win", "value": "win"},
                                                                        {"label": "Podium", "value": "podium"},
                                                                        {"label": "Finishing position", "value": "position"}], "win"))],
                            className="row"),
                   C.graph("pr-shap"),
                   html.Div("Contributions are in model log-odds (classification) or positions (regression), from the "
                            "LightGBM model of the same validation fold. Positive = raises the prediction.",
                            className="muted small")),
            C.card("Global feature importance (mean |SHAP|, out-of-sample)", C.graph("pr-importance")),
        ], className="grid g2"),
        html.Div([C.field("Model comparison for", C.dropdown("pr-cmp-task", TASK_OPTIONS, "win"), "wide"),
                  C.field("Mode", C.radio("pr-cmp-mode", [{"label": "Pre", "value": "pre"}, {"label": "Post", "value": "post"}],
                                          "post"))], className="filters"),
        html.Div([C.card("Pooled backtest metrics by model", C.loading(html.Div(id="pr-cmp-table"))),
                  C.card("Metric by test season", C.graph("pr-cmp-season"))], className="grid g2"),
    ])


@callback(Output("pr-message", "children"), Output("pr-win", "figure"), Output("pr-podium", "figure"),
          Output("pr-position", "figure"), Output("pr-table", "children"), Output("pr-x-driver", "options"),
          Output("pr-x-driver", "value"), Input("pr-race", "value"), Input("pr-mode", "value"))
def predict(race_id: str | None, mode: str) -> Any:
    c = D.cat()
    e = theme.empty_figure("No prediction")
    if not race_id:
        return C.note("Select a race."), e, e, e, None, [], None
    pred = race_predictions(c, race_id, mode)
    t = pred["table"]
    kind = "note" if pred["source"] == "backtest" else "warn"
    msg = C.note(html.B(pred["source"] or "unavailable"), " · ", pred["message"], kind=kind if not t.empty else "warn")
    if t.empty:
        return msg, e, e, e, C.empty_state("No prediction", pred["message"]), [], None
    has_actual = "position_order" in t
    figs = [_prob_bar(t, "p_win", has_actual, "win"), _prob_bar(t, "p_podium", has_actual, "podium")]
    figs.append(_position_fig(t, has_actual))
    cols = [x for x in ("full_name", "constructor_name", "grid", "p_win", "p_podium", "p_points", "p_dnf", "exp_position",
                        "position_q10", "position_q90", "position_order", "status") if x in t]
    tbl = C.table(t, columns=cols, formats={"p_win": ".1%", "p_podium": ".1%", "p_points": ".1%", "p_dnf": ".1%",
                                             "exp_position": ".1f", "position_q10": ".1f", "position_q90": ".1f",
                                             "grid": ".0f", "position_order": ".0f"}, page_size=20)
    opts = [{"label": f"{r.full_name}", "value": r.driver_id} for r in t.itertuples()]
    return msg, *figs, tbl, opts, opts[0]["value"] if opts else None


def _prob_bar(t: pd.DataFrame, col: str, has_actual: bool, what: str) -> go.Figure:
    if col not in t:
        return theme.empty_figure(f"No {what} model for this mode")
    d = t.sort_values(col, ascending=True).tail(12)
    labels = d["driver_code"].fillna(d["driver_id"])
    fig = go.Figure(go.Bar(x=d[col], y=labels, orientation="h", marker=dict(color=theme.SERIES[0]),
                           text=d[col].map(lambda v: f"{v:.0%}" if v >= 0.005 else ""), textposition="outside",
                           cliponaxis=False, textfont=dict(color=theme.TEXT_2, size=11),
                           customdata=d[["full_name"]].to_numpy(), hovertemplate="%{customdata[0]}: %{x:.1%}<extra></extra>"))
    if has_actual:
        actual = d[(d["position_order"] <= (1 if what == "win" else 3))]
        if not actual.empty:
            fig.add_trace(go.Scatter(x=[0] * len(actual), y=actual["driver_code"], mode="markers+text", text=["actual"] * len(actual),
                                     textposition="middle left", textfont=dict(color=theme.MUTED, size=10),
                                     marker=dict(symbol="star", size=11, color=theme.TEXT), name=f"Actual {what}",
                                     hovertemplate=f"actual {what}<extra></extra>", cliponaxis=False))
    fig.update_xaxes(tickformat=".0%", title="Probability", rangemode="tozero")
    fig.update_yaxes(showgrid=False)
    return theme.style(fig, height=380, margin=dict(l=60, r=40, t=24, b=44), showlegend=False)


def _position_fig(t: pd.DataFrame, has_actual: bool) -> go.Figure:
    if "exp_position" not in t:
        return theme.empty_figure("No position model for this mode")
    d = t.sort_values("exp_position")
    labels = d["driver_code"].fillna(d["driver_id"])
    fig = go.Figure()
    if "position_q10" in d:
        fig.add_trace(go.Scatter(x=labels, y=d["exp_position"], mode="markers", name="Predicted (median model)",
                                 marker=dict(color=theme.SERIES[0], size=9),
                                 error_y=dict(type="data", symmetric=False, array=(d["position_q90"] - d["exp_position"]).clip(lower=0),
                                              arrayminus=(d["exp_position"] - d["position_q10"]).clip(lower=0),
                                              color=theme.SERIES[0], thickness=1.5, width=0),
                                 hovertemplate="%{x}: expected P%{y:.1f}<extra></extra>"))
    else:
        fig.add_trace(go.Scatter(x=labels, y=d["exp_position"], mode="markers", name="Predicted",
                                 marker=dict(color=theme.SERIES[0], size=9)))
    if has_actual:
        fig.add_trace(go.Scatter(x=labels, y=d["position_order"], mode="markers", name="Actual",
                                 marker=dict(symbol="circle-open", size=10, color=theme.TEXT, line=dict(width=2)),
                                 hovertemplate="%{x}: actual P%{y}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="Position", dtick=2)
    return theme.style(fig, height=360)


@callback(Output("pr-shap", "figure"), Input("pr-race", "value"), Input("pr-mode", "value"), Input("pr-x-driver", "value"),
          Input("pr-x-task", "value"))
def explain(race_id: str | None, mode: str, driver: str | None, task: str) -> Any:
    c = D.cat()
    if not (race_id and driver):
        return theme.empty_figure("Select a driver")
    ex = explain_prediction(c, race_id, mode, task, driver)
    if ex.empty:
        return theme.empty_figure("No explanation available for this race / target")
    ex = ex.head(12).iloc[::-1]
    colors = [theme.DIVERGING[-1][1] if v > 0 else theme.DIVERGING[0][1] for v in ex["contribution"]]
    if task == "position":  # positive contribution = worse position -> invert semantic colours
        colors = [theme.DIVERGING[0][1] if v > 0 else theme.DIVERGING[-1][1] for v in ex["contribution"]]
    desc = [FEATURE_DESCRIPTIONS.get(f, f) for f in ex["feature"]]
    fig = go.Figure(go.Bar(x=ex["contribution"], y=ex["feature"], orientation="h", marker=dict(color=colors),
                           customdata=list(zip(desc, ex.get("value", pd.Series([None] * len(ex))), strict=False)),
                           hovertemplate="%{customdata[0]}<br>contribution %{x:+.3f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=theme.MUTED, width=1))
    fig.update_xaxes(title="SHAP contribution")
    fig.update_yaxes(showgrid=False)
    return theme.style(fig, height=380, margin=dict(l=170, r=16, t=16, b=44))


@callback(Output("pr-importance", "figure"), Input("pr-mode", "value"), Input("pr-x-task", "value"))
def importance(mode: str, task: str) -> Any:
    imp = global_importance(D.cat().dataset, task, mode)
    if imp.empty:
        return theme.empty_figure("No importance for this target/mode")
    imp = imp.sort_values().tail(14)
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker=dict(color=theme.SERIES[0]),
                           customdata=[FEATURE_DESCRIPTIONS.get(f, f) for f in imp.index],
                           hovertemplate="%{customdata}<br>mean |SHAP| %{x:.4f}<extra></extra>"))
    fig.update_yaxes(showgrid=False)
    fig.update_xaxes(title="Mean |SHAP|")
    return theme.style(fig, height=380, margin=dict(l=170, r=16, t=16, b=44))


@callback(Output("pr-cmp-table", "children"), Output("pr-cmp-season", "figure"), Input("pr-cmp-task", "value"),
          Input("pr-cmp-mode", "value"))
def compare(task: str, mode: str) -> Any:
    c = D.cat()
    card = load_card(c.dataset, "race_prediction", f"{task}_{mode}")
    if not card:
        return C.empty_state("Not available", f"No {mode}-qualifying model for this target."), theme.empty_figure("—")
    pooled = pd.DataFrame(card["metrics"]["pooled"])
    clf = TASKS[task]["kind"] == "clf"
    cols = ["model", "log_loss", "brier", "brier_skill", "roc_auc", "pr_auc", "top1_accuracy", "ece"] if clf else \
        ["model", "mae", "rmse", "r2", "spearman_per_race"]
    cols = [x for x in cols if x in pooled]
    tbl = html.Div([C.table(pooled, columns=cols, sort=False),
                    html.Div(f"Selected: {card['metrics']['best'].get('model')} · {card['validation']}", className="muted small")])
    ps = load_frame(c.dataset, "race_prediction", "per_season_metrics")
    metric = "log_loss" if clf else "mae"
    if ps is None or ps.empty:
        return tbl, theme.empty_figure("No per-season metrics")
    d = ps[(ps["task"] == task) & (ps["mode"] == mode) & ps[metric].notna()] if metric in ps else pd.DataFrame()
    fig = go.Figure()
    models = [m for m in ("baseline", "logreg", "ridge", "random_forest", "lightgbm", "xgboost") if not d.empty and m in set(d["model"])]
    cmap = theme.color_map(models)
    for m in models:
        g = d[d["model"] == m].sort_values("season")
        fig.add_trace(go.Scatter(x=g["season"], y=g[metric], mode="lines+markers", name=m, line=dict(color=cmap[m]),
                                 marker=dict(color=cmap[m]), hovertemplate=f"{m} %{{x}}: %{{y:.4f}}<extra></extra>"))
    fig.update_xaxes(title="Test season", dtick=1)
    fig.update_yaxes(title=metric.replace("_", " ") + " (lower is better)")
    return tbl, theme.style(fig, height=340)
