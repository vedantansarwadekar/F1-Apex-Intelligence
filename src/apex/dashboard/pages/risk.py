"""RSK-10 Safety Car & DNF Intelligence - pre-race probabilities, SC/VSC models, retirement risk, survival, incidents.

Every probability is labelled with how it is produced; untrained models show "unavailable" instead of a number.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, html, no_update

from apex.dashboard import components as C
from apex.dashboard import data as D
from apex.dashboard import figures as F
from apex.dashboard import theme
from apex.dashboard.themes import driver_constructor, team_accent
from apex.models.common import load_card, load_frame
from apex.strategy.calibration import circuit_sc_rates

TARGETS = [{"label": "SC or VSC", "value": "y_any"}, {"label": "Safety Car", "value": "y_sc"},
           {"label": "Virtual Safety Car", "value": "y_vsc"}]


def _race_options(c: Any) -> list[dict[str, Any]]:
    out = []
    nxt = c.next_race()
    if nxt is not None:
        out.append({"label": f"UPCOMING · {int(nxt['season'])} {nxt['race_name']}", "value": str(nxt["race_id"])})
    return out + c.race_options(with_laps_only=True)


def layout(state: dict[str, Any] | None = None) -> Any:
    state = state or {}
    c = D.cat()
    races = _race_options(c)
    if len(races) == 0 or not c.lap_race_ids():
        return C.empty_state("No lap timing", "Risk models need lap timing and race-control data.", "python -m apex ingest openf1")
    trained = load_card(c.dataset, "safety_car", "y_any_base") is not None
    vals = [o["value"] for o in races]
    rid = state.get("race_id") if state.get("race_id") in vals else vals[0]
    return html.Div([
        C.filters(C.field("Race", C.dropdown("rk-race", races, rid, searchable=True), "wide"),
                  C.field("Event", C.radio("rk-target", TARGETS, "y_any")),
                  C.field("Feature set", C.radio("rk-fset", [{"label": "Base (no race-control)", "value": "base"},
                                                             {"label": "Full (+ yellow flags)", "value": "full"}], "base"))),
        html.Div(id="rk-ind", className="grid g4"),
        None if trained else C.empty_state("Safety Car models not trained", "Train the race-risk models.", "python -m apex train risk"),
        html.Div([C.panel("Driver retirement risk ranking", C.graph("rk-rank"), code="RNK",
                          meta="Pre-race P(DNF) per car · same source as the simulator"),
                  C.panel("Neutralisations by circuit and season", C.graph("rk-heat"), code="HMP",
                          meta="SC + VSC + red flags per race (OpenF1 races only)")], className="grid g2"),
        C.card("P(new neutralisation within next 5 laps) - out-of-sample", C.graph("rk-timeline"),
               meta="Shaded = actual SC / VSC / red-flag laps; shown only for races in a test fold"),
        html.Div([C.card("Model comparison (pooled test folds)", C.loading(html.Div(id="rk-models"))),
                  C.card("Calibration of selected model", C.graph("rk-calib"))], className="grid g-2-1"),
        html.Div([C.card("Safety Cars per race by circuit", C.graph("rk-circuits"),
                         meta="Shrunk towards the global rate with 3 pseudo-races; raw rate as hollow marker"),
                  C.card("When are neutralisations deployed?", C.graph("rk-when"), meta="Share of race distance at deployment")],
                 className="grid g2"),
        html.Div([C.card("Driver retirement risk for this race", C.loading(html.Div(id="rk-dnf"))),
                  C.card("Kaplan-Meier: probability of still running", C.graph("rk-km"),
                         meta="By constructor, race's season; distance = fraction of race completed")], className="grid g2"),
        html.Div([C.card("Cox proportional hazards (any DNF)", C.loading(html.Div(id="rk-cox"))),
                  C.card("Incident map - yellow flags by marshal sector at this circuit", C.graph("rk-map"),
                         meta="All races at the circuit with race-control data")], className="grid g2"),
    ], className="stack")


@callback(Output("rk-race", "value", allow_duplicate=True), Input("g-race", "value"), State("rk-race", "options"),
          State("rk-race", "value"), prevent_initial_call=True)
def sync_race(race_id: str | None, opts: list[dict[str, Any]] | None, cur: str | None) -> Any:
    vals = [o["value"] for o in (opts or [])]
    return race_id if race_id in vals and race_id != cur else no_update


@callback(Output("rk-ind", "children"), Output("rk-rank", "figure"), Input("rk-race", "value"))
def indicators(rid: str | None) -> Any:
    from apex.agents.tools import dnf_risk

    c = D.cat()
    if not rid:
        return None, theme.empty_figure("Select a race")
    row = c.races().set_index("race_id").loc[rid]
    rates = circuit_sc_rates(c, before_date=row["date"])
    glob = rates.attrs.get("global", {}) if not rates.empty else {}
    r = rates[rates["circuit_id"] == row["circuit_id"]] if not rates.empty else rates
    n_prev = int(r["races"].iloc[0]) if not r.empty else 0
    sc = float(r["sc_per_race"].iloc[0]) if not r.empty else glob.get("SC")
    vsc = float(r["vsc_per_race"].iloc[0]) if not r.empty else glob.get("VSC")
    src = (f"{n_prev} earlier race(s) here with timing data, shrunk to the global rate" if n_prev else
           "no earlier timed race here - global rate")
    ind = [C.risk_indicator("P(≥1 Safety Car)", 1 - np.exp(-sc) if sc is not None else None,
                            f"Poisson on the pre-race SC rate {C.fmt(sc, '.2f')}/race ({src}). DERIVED estimate, not a model.",
                            theme.AMBER),
           C.risk_indicator("P(≥1 Virtual SC)", 1 - np.exp(-vsc) if vsc is not None else None,
                            f"Poisson on the pre-race VSC rate {C.fmt(vsc, '.2f')}/race ({src}).", theme.STATUS["serious"])]
    d = dnf_risk(c, rid)
    if d.ok and not d.data.empty and d.data["p_dnf"].notna().any():
        t = d.data.dropna(subset=["p_dnf"])
        p_any = 1 - float(np.prod(1 - t["p_dnf"]))
        top = t.iloc[0]
        ind += [C.risk_indicator("P(≥1 retirement)", p_any, f"1 − Π(1 − P(DNF)) over {len(t)} cars, assuming independence; "
                                 f"expected retirements {t['p_dnf'].sum():.1f}. Source: {d.sources[0].strip('[]')}.", theme.RED),
                C.risk_indicator(f"Highest risk · {top['code']}", float(top["p_dnf"]),
                                 f"{top.get('team', '')}: pre-race P(DNF). DNF models show little skill beyond base rates "
                                 "(see Model Evaluation).", theme.STATUS["critical"])]
        q = t.sort_values("p_dnf")
        fig = go.Figure(go.Bar(x=q["p_dnf"], y=q["code"], orientation="h",
                               marker=dict(color=[team_accent(driver_constructor(c, k, int(row["season"]))) for k in q["driver_id"]]),
                               text=q["p_dnf"].map(lambda v: f"{v:.0%}"), textposition="outside", cliponaxis=False,
                               textfont=dict(size=9.5, color=theme.TEXT_2), customdata=q[["team"]].to_numpy(),
                               hovertemplate="%{y} (%{customdata[0]}): P(DNF) %{x:.1%}<extra></extra>"))
        fig.update_xaxes(tickformat=".0%", title="Pre-race P(DNF)", rangemode="tozero")
        fig.update_yaxes(showgrid=False, tickfont=dict(family=theme.MONO, size=10))
        fig = theme.style(fig, height=max(320, 18 * len(q) + 50), margin=dict(l=50, r=40, t=10, b=34))
    else:
        ind += [C.risk_indicator("P(≥1 retirement)", None, ""), C.risk_indicator("Highest risk", None, "")]
        fig = theme.empty_figure(d.summary if not d.ok else "No retirement estimates")
    return ind, fig


@callback(Output("rk-heat", "figure"), Input("rk-race", "value"))
def neutralisation_heatmap(rid: str | None) -> Any:
    c = D.cat()
    races = c.races()
    lap = races[races["race_id"].isin(c.lap_race_ids())]
    if lap.empty:
        return theme.empty_figure("No timed races")
    ev = c.race_events()
    n = ev.groupby("race_id").size() if not ev.empty else pd.Series(dtype=float)
    lap = lap.assign(n=lap["race_id"].map(n).fillna(0))
    m = lap.pivot_table(index="circuit_name", columns="season", values="n", aggfunc="sum")
    m = m.loc[m.sum(axis=1).sort_values().index]
    cur = races.set_index("race_id")["circuit_name"].get(rid) if rid else None
    fig = go.Figure(go.Heatmap(z=m.to_numpy(), x=[str(int(s)) for s in m.columns], y=list(m.index), colorscale=theme.SEQ_SCALE,
                               xgap=2, ygap=2, colorbar=dict(thickness=8, outlinewidth=0, tickfont=dict(color=theme.MUTED, size=9)),
                               hovertemplate="%{y} %{x}: %{z:.0f} neutralisation(s)<extra></extra>"))
    fig.update_yaxes(tickfont=dict(size=9.5), showgrid=False, type="category")
    fig.update_xaxes(type="category")
    if cur in m.index:
        fig.add_annotation(x=1.0, xref="paper", y=cur, text="◀ selected", showarrow=False, xanchor="left",
                           font=dict(color=theme.AMBER, size=10))
    return theme.style(fig, height=max(320, 16 * len(m) + 60), margin=dict(l=150, r=70, t=10, b=34))


@callback(Output("rk-timeline", "figure"), Output("rk-models", "children"), Output("rk-calib", "figure"),
          Input("rk-race", "value"), Input("rk-target", "value"), Input("rk-fset", "value"))
def sc_panels(rid: str | None, target: str, fset: str) -> Any:
    from apex.models.safety_car.trainer import race_sc_timeline

    c = D.cat()
    card = load_card(c.dataset, "safety_car", f"{target}_{fset}")
    if not rid or not card:
        e = theme.empty_figure("Model not trained")
        return e, C.empty_state("Not trained", "python -m apex train risk"), e
    tl = race_sc_timeline(c, rid, target, fset)
    best = card["metrics"]["best"]["model"]
    fig = go.Figure()
    ev = c.race_events()
    ev = ev[ev["race_id"] == rid] if not ev.empty else ev
    kinds = {"SC": "Safety Car", "VSC": "Virtual SC", "RED": "Red flag"}
    for k, e_ in enumerate(ev.sort_values("start_lap").itertuples()):
        fig.add_vrect(x0=e_.start_lap - 0.5, x1=e_.end_lap + 0.5, fillcolor=theme.STATUS["warning"] if e_.event_type != "RED"
                      else theme.STATUS["critical"], opacity=0.15, line_width=0)
        fig.add_annotation(x=e_.start_lap, y=1.0 + 0.07 * (k % 2), yref="paper", text=kinds.get(e_.event_type, e_.event_type),
                           showarrow=False, xanchor="left", yanchor="bottom", font=dict(color=theme.TEXT_2, size=10))
    if tl.empty:
        fig.add_annotation(text="This race is not in a test fold (no out-of-sample prediction)", x=0.5, y=0.5,
                           xref="paper", yref="paper", showarrow=False, font=dict(color=theme.MUTED))
    else:
        if "baseline" in tl:
            fig.add_trace(go.Scatter(x=tl["lap"], y=tl["baseline"], mode="lines", name="Circuit base rate",
                                     line=dict(color=theme.OTHER, width=2), hovertemplate="L%{x}: %{y:.1%}<extra>base rate</extra>"))
        if best in tl:
            fig.add_trace(go.Scatter(x=tl["lap"], y=tl[best], mode="lines", name=f"Model ({best})",
                                     line=dict(color=theme.SERIES[0], width=2), hovertemplate="L%{x}: %{y:.1%}<extra>model</extra>"))
            thr = card["metrics"]["best"].get("threshold")
            if thr:
                fig.add_hline(y=thr, line=dict(color=theme.MUTED, width=1),
                              annotation=dict(text="alert threshold", font=dict(color=theme.MUTED, size=10)))
    fig.update_xaxes(title="End of lap t")
    fig.update_yaxes(title="Probability", tickformat=".0%", rangemode="tozero")
    theme.style(fig, height=340, margin=dict(l=56, r=16, t=64, b=44))

    comp = pd.DataFrame(card["metrics"]["comparison"])
    cols = [k for k in ("model", "pr_auc", "base_rate", "roc_auc", "brier", "brier_skill", "ece", "event_recall", "detected",
                        "deployments", "false_alerts_per_race") if k in comp]
    tbl = html.Div([C.table(comp, columns=cols, sort=False, formats={"pr_auc": ".3f", "base_rate": ".3f", "roc_auc": ".3f",
                                                                     "brier": ".4f", "brier_skill": "+.3f", "ece": ".3f",
                                                                     "event_recall": ".0%", "false_alerts_per_race": ".1f",
                                                                     "detected": ".0f", "deployments": ".0f"}),
                    html.Div("PR-AUC must be compared with the base rate (prevalence); a model that never alerts has "
                             "high accuracy but zero recall. Event recall = deployments preceded by an alert in the 5 laps "
                             "before.", className="muted small")])
    cal = pd.DataFrame(card["metrics"]["calibration"])
    f3 = go.Figure()
    if not cal.empty:
        mx = float(max(cal["mean_pred"].max(), cal["observed"].max(), 0.05)) * 1.1
        f3.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(color=theme.AXIS, width=1), showlegend=False,
                                hoverinfo="skip"))
        f3.add_trace(go.Scatter(x=cal["mean_pred"], y=cal["observed"], mode="lines+markers", name=best,
                                line=dict(color=theme.SERIES[0]), marker=dict(color=theme.SERIES[0], size=8),
                                customdata=cal[["count"]].to_numpy(),
                                hovertemplate="predicted %{x:.1%} → observed %{y:.1%} (n=%{customdata[0]})<extra></extra>"))
    f3.update_xaxes(title="Mean predicted", tickformat=".0%")
    f3.update_yaxes(title="Observed frequency", tickformat=".0%")
    theme.style(f3, height=320, showlegend=False)
    return fig, tbl, f3


@callback(Output("rk-circuits", "figure"), Output("rk-when", "figure"), Input("rk-race", "value"))
def circuit_panels(rid: str | None) -> Any:
    c = D.cat()
    rates = circuit_sc_rates(c)
    if rates.empty:
        e = theme.empty_figure("No race events")
        return e, e
    names = c.circuits().set_index("circuit_id")["circuit_name"]
    rates["name"] = rates["circuit_id"].map(names).fillna(rates["circuit_id"])
    d = rates.sort_values("sc_per_race").tail(24)
    cur = c.races().set_index("race_id")["circuit_id"].get(rid) if rid else None
    colors = [theme.SERIES[1] if cid == cur else theme.SERIES[0] for cid in d["circuit_id"]]
    f1 = go.Figure()
    f1.add_trace(go.Bar(x=d["sc_per_race"], y=d["name"], orientation="h", marker=dict(color=colors), name="Shrunk estimate",
                        customdata=d[["races", "raw_sc_per_race"]].to_numpy(),
                        hovertemplate="%{y}: %{x:.2f} SC/race (raw %{customdata[1]:.2f} from %{customdata[0]} races)<extra></extra>"))
    f1.add_trace(go.Scatter(x=d["raw_sc_per_race"], y=d["name"], mode="markers", name="Raw rate",
                            marker=dict(symbol="circle-open", color=theme.TEXT, size=8, line=dict(width=1.5)), hoverinfo="skip"))
    f1.update_yaxes(showgrid=False)
    f1.update_xaxes(title="Safety Cars per race")
    theme.style(f1, height=520, margin=dict(l=170, r=16, t=36, b=44))
    ev = c.race_events()
    laps = c.laps()
    if ev.empty or laps.empty:
        return f1, theme.empty_figure("No events")
    total = laps.groupby("race_id")["lap_number"].max()
    ev = ev.assign(frac=ev["start_lap"] / ev["race_id"].map(total))
    f2 = go.Figure()
    for i, k in enumerate(("SC", "VSC", "RED")):
        g = ev[ev["event_type"] == k]
        if not g.empty:
            f2.add_trace(go.Histogram(x=g["frac"], name=k, xbins=dict(start=0, end=1, size=0.05),
                                      marker=dict(color=theme.series_color(i), line=dict(width=1, color=theme.SURFACE)),
                                      hovertemplate=f"{k}: %{{y}} deployments<extra></extra>"))
    f2.update_xaxes(title="Fraction of race distance", tickformat=".0%")
    f2.update_yaxes(title="Deployments")
    return f1, theme.style(f2, height=520, barmode="stack")


@callback(Output("rk-dnf", "children"), Output("rk-km", "figure"), Output("rk-cox", "children"), Input("rk-race", "value"))
def dnf_panels(rid: str | None) -> Any:
    from apex.agents.tools import dnf_risk
    from apex.models.dnf.survival import kaplan_meier

    c = D.cat()
    if not rid:
        return None, theme.empty_figure("Select a race"), None
    r = dnf_risk(c, rid)
    tbl: Any = html.Div([C.table(r.data, columns=["code", "team", "grid", "p_dnf"], formats={"p_dnf": ".1%", "grid": ".0f"},
                                 page_size=10), html.Div(r.summary.split(": ", 1)[0], className="muted small")]) if r.ok else \
        C.empty_state("Unavailable", r.summary)
    sf = load_frame(c.dataset, "dnf", "survival_frame")
    if sf is None or sf.empty:
        return tbl, theme.empty_figure("Survival model not trained"), C.empty_state("Not trained", "python -m apex train risk")
    season = int(rid[:4])
    s = sf[sf["season"] == season]
    teams = s.groupby("constructor_name")["event"].sum().sort_values(ascending=False).index[:6].tolist()
    km = kaplan_meier(s, by="constructor_name", groups=teams)
    fig = go.Figure()
    cmap = theme.color_map(teams)
    for t in teams:
        g = km[km["group"] == t]
        if g.empty:
            continue
        fig.add_trace(go.Scatter(x=g["distance"], y=g["survival"], mode="lines", name=t, line=dict(color=cmap[t], width=2, shape="hv"),
                                 customdata=g[["events", "n"]].to_numpy(),
                                 hovertemplate=f"{t}: %{{y:.1%}} running at %{{x:.0%}} (%{{customdata[0]}} DNFs / %{{customdata[1]}} starts)<extra></extra>"))
    fig.update_xaxes(title="Race distance completed", tickformat=".0%")
    fig.update_yaxes(title="P(still running)", tickformat=".0%")
    theme.style(fig, height=340)
    card = load_card(c.dataset, "dnf", "cox_any")
    if card:
        m = card["metrics"]
        summ = pd.DataFrame(m["any_dnf"]["summary"])
        cox = html.Div([html.Div(f"Concordance on held-out season {m['test_season']}: {m['any_dnf']['c_index_test']:.3f} "
                                 "(0.5 = random).", className="small"),
                        C.table(summ, formats={"coef": "+.3f", "exp(coef)": ".3f", "p": ".3f"}, sort=False),
                        html.Div("exp(coef) > 1 raises the retirement hazard. Cause-specific models: mechanical "
                                 f"{_c(m.get('mechanical'))}, incident {_c(m.get('incident'))}.", className="muted small")])
    else:
        cox = C.empty_state("Not trained", "python -m apex train risk")
    return tbl, fig, cox


def _c(d: dict[str, Any] | None) -> str:
    if not d:
        return "n/a"
    if "c_index_test" in d:
        return f"c-index {d['c_index_test']:.3f} (seasons {d['seasons'][0]}-{d['seasons'][-1]})"
    return f"unavailable ({d.get('reason', '')})"


@callback(Output("rk-map", "figure"), Input("rk-race", "value"))
def incident_map(rid: str | None) -> Any:
    c = D.cat()
    if not rid:
        return theme.empty_figure("Select a race")
    races = c.races()
    cid = races.loc[races["race_id"] == rid, "circuit_id"].iloc[0]
    sectors = c.circuit_corners(cid, "marshal_sector")
    if sectors.empty:
        return theme.empty_figure("No marshal-sector positions for this circuit")
    rc = c.race_control()
    ids = races.loc[races["circuit_id"] == cid, "race_id"]
    rc = rc[rc["race_id"].isin(ids)] if not rc.empty else rc
    yel = rc[rc["flag"].astype(str).str.upper().str.contains("YELLOW") & rc["sector"].notna()] if not rc.empty else rc
    counts = yel.groupby("sector").size() if not yel.empty else pd.Series(dtype=float)
    turn_counts: dict[int, int] = {}
    if not rc.empty:
        for msg in rc.loc[rc["message"].str.contains("INCIDENT", case=False, na=False), "message"]:
            for t in re.findall(r"TURN (\d+)", str(msg).upper()):
                turn_counts[int(t)] = turn_counts.get(int(t), 0) + 1
    s = sectors.assign(yellows=sectors["number"].map(counts).fillna(0))
    ov = pd.DataFrame({"x": s["x"], "y": s["y"], "value": s["yellows"], "label": "Marshal sector " + s["number"].astype(str)})
    fig = F.circuit_map(c, cid, height=420, turns=False, overlay=ov, overlay_name="yellows")
    rot = F.circuit_rotation(c, cid)
    corners = c.circuit_corners(cid, "corner")
    if turn_counts and not corners.empty:
        tc = corners.assign(n=corners["number"].map(turn_counts)).dropna(subset=["n"])
        if not tc.empty:
            tx, ty = F._rotate(tc["x"].to_numpy(float), tc["y"].to_numpy(float), rot)
            fig.add_trace(go.Scatter(x=tx, y=ty, mode="markers", name="Incidents noted at turn",
                                     marker=dict(symbol="x", size=7 + 3 * np.sqrt(tc["n"]), color=theme.RED),
                                     customdata=tc[["number", "n"]].to_numpy(),
                                     hovertemplate="Turn %{customdata[0]}: %{customdata[1]:.0f} incident messages<extra></extra>"))
    n_races = int(rc["race_id"].nunique()) if not rc.empty else 0
    fig.add_annotation(x=0, y=0, xref="paper", yref="paper", xanchor="left", yanchor="bottom", showarrow=False,
                       text=f"{int(counts.sum()) if len(counts) else 0} yellow-flag messages in {n_races} race(s) · × = incident at turn",
                       font=dict(color=theme.TEXT_2, size=11))
    return fig
