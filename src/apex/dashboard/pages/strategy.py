"""STR-09 Pit Strategy - calibrated single-car strategy engine (exhaustive search, DP policy, Monte Carlo, undercut, RL)
plus a custom plan builder and multi-car position projections from the race simulator.

Every number here is computed by ``apex.strategy`` / ``apex.simulation`` for the selected calibration race; nothing is
hard-coded. Optimality claims hold only inside the explicitly defined simulator.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, dcc, html, no_update

from apex.dashboard import components as C
from apex.dashboard import data as D
from apex.dashboard import figures as F
from apex.dashboard import theme
from apex.models.common import load_card, load_frame
from apex.strategy import engine as E
from apex.strategy.calibration import get_params
from apex.strategy.dp import solve
from apex.strategy.model import WeatherScenario

COMPOUNDS = [{"label": k.title(), "value": k} for k in ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE")]


@lru_cache(maxsize=6)
def _engine(dataset: str, rid: str, step: int = 2) -> tuple[Any, Any, pd.DataFrame]:
    """(params, green-flag DP solution, deterministic plan table) for a calibration race - cached because the DP and
    the exhaustive search take seconds and do not depend on the custom-plan inputs."""
    p = get_params(D.cat(), rid)
    return p, solve(p), E.enumerate_plans(p, step=step)


def _calibration_race(c: Any, race_id: str | None, races: list[dict[str, Any]]) -> tuple[str, str | None]:
    """The header race if it has lap timing, else the latest race at the same circuit that has (with a note)."""
    vals = [o["value"] for o in races]
    if race_id in vals:
        return race_id, None
    row = D.race_row(c, race_id)
    if row is not None:
        r = c.races()
        same = r[(r["circuit_id"] == row["circuit_id"]) & r["race_id"].isin(vals)].sort_values("date")
        if not same.empty:
            alt = str(same["race_id"].iloc[-1])
            return alt, (f"{c.race_label(race_id)} has no lap timing - strategy is calibrated on the latest race at the same "
                         f"circuit with lap data ({c.race_label(alt)}).")
    return vals[0], (f"{c.race_label(race_id)} has no lap timing and no earlier race at its circuit has - showing the latest "
                     "calibratable race instead." if race_id else None)


def layout(state: dict[str, Any] | None = None) -> Any:
    state = state or {}
    c = D.cat()
    races = c.race_options(with_laps_only=True)
    if not races:
        return C.empty_state("No lap timing", "Strategy calibration needs lap timing.", "python -m apex ingest openf1")
    rid, why = _calibration_race(c, state.get("race_id"), races)
    return html.Div([
        C.note(why, kind="note warn") if why else None,
        C.filters(
            C.field("Race (calibration source)", C.dropdown("st-race", races, rid, searchable=True), "wide"),
            C.field("Monte Carlo races", C.dropdown("st-n", [{"label": str(n), "value": n} for n in (300, 1000, 2000)], 1000), "narrow"),
            C.field("Seed", dcc.Input(id="st-seed", type="number", value=42, min=0, step=1, className="text-input",
                                      style={"width": "90px"}), "narrow"),
            C.field("Force SC on lap (optional)", dcc.Input(id="st-sc", type="number", min=2, step=1, placeholder="none",
                                                            className="text-input", style={"width": "110px"}), "narrow"),
            C.field("Rain laps from-to (optional)", html.Div([
                dcc.Input(id="st-rain-from", type="number", min=2, step=1, placeholder="from", className="text-input", style={"width": "70px"}),
                dcc.Input(id="st-rain-to", type="number", min=2, step=1, placeholder="to", className="text-input", style={"width": "70px"})],
                className="row"), "narrow"),
            html.Button("Run optimisation", id="st-run", className="btn primary"),
        ),
        html.Div(id="st-kpis", className="kpi-strip"),
        C.panel("Custom plan builder · evaluated by the strategy engine", C.filters(
            C.field("Start tyre", C.dropdown("st-c1", COMPOUNDS, "MEDIUM"), "narrow"),
            C.field("Stop 1 on lap", dcc.Input(id="st-p1", type="number", min=2, step=1, placeholder="lap", className="text-input",
                                               style={"width": "80px"}), "narrow"),
            C.field("Then", C.dropdown("st-c2", COMPOUNDS, "HARD"), "narrow"),
            C.field("Stop 2 on lap (optional)", dcc.Input(id="st-p2", type="number", min=2, step=1, placeholder="none",
                                                          className="text-input", style={"width": "80px"}), "narrow"),
            C.field("Then", C.dropdown("st-c3", COMPOUNDS, "HARD"), "narrow"),
            html.Div(id="st-custom-out", className="field", style={"minWidth": "260px"})), code="PLN"),
        html.Div([C.panel("Strategy timeline · compared plans", C.graph("st-gantt"), code="GNT",
                          meta="Green-flag nominal plans; shaded laps = forced neutralisation"),
                  C.panel("Race trace · gap to the DP plan", C.graph("st-trace"), code="TRC",
                          meta="Cumulative modelled time vs DP plan (> 0 = behind)")], className="grid g2"),
        html.Div([C.panel("Race time vs pit lap (1-stop plans, deterministic)", C.graph("st-curve"), code="WIN",
                          meta="Dot = optimum per family · shaded = best family's pit window (within 1 s)"),
                  C.panel("Tyre degradation model", C.graph("st-deg"), code="DEG",
                          meta="Calibrated lap-time delta vs tyre age (fuel effect excluded)")], className="grid g2"),
        html.Div([C.panel("Best plan per family", C.graph("st-families"), code="FAM", meta="Δ to overall best (deterministic, no SC)"),
                  html.Div(id="st-params")], className="grid g2"),
        html.Div([C.card("Monte Carlo comparison (common random numbers)", C.graph("st-mc"),
                         meta="Race-time difference to the DP policy in each simulated race"),
                  C.card("Monte Carlo summary", C.loading(html.Div(id="st-mc-table")))], className="grid g-2-1"),
        html.Div([C.card("DP policy: response to a Safety Car", C.graph("st-scmap"),
                         meta="Along the green-flag plan: does the optimal policy pit if lap L is neutralised?"),
                  C.card("Lap-time profile of the recommended plan", C.graph("st-profile"))], className="grid g2"),
        html.Div([C.field("Undercut: attacker pits on lap", dcc.Input(id="st-u-lap", type="number", value=20, min=2, step=1,
                                                                      className="text-input", style={"width": "90px"}), "narrow"),
                  C.field("Gap to car ahead (s)", dcc.Input(id="st-u-gap", type="number", value=1.5, min=0, step=0.1,
                                                            className="text-input", style={"width": "90px"}), "narrow"),
                  C.field("Old → new compound", C.dropdown("st-u-comp", [{"label": "MEDIUM → HARD", "value": "MEDIUM|HARD"},
                                                                         {"label": "SOFT → HARD", "value": "SOFT|HARD"},
                                                                         {"label": "SOFT → MEDIUM", "value": "SOFT|MEDIUM"},
                                                                         {"label": "MEDIUM → MEDIUM", "value": "MEDIUM|MEDIUM"},
                                                                         {"label": "HARD → MEDIUM", "value": "HARD|MEDIUM"}],
                                                           "MEDIUM|HARD"))], className="filters"),
        html.Div([C.card("Undercut / overcut", C.graph("st-undercut"), meta=html.Span(id="st-u-meta")),
                  C.card("Reinforcement learning vs DP vs rule-based", html.Div(id="st-rl"))], className="grid g2"),
        C.panel("Position projection · multi-car race simulator", html.Div([
            C.filters(C.field("Driver", C.dropdown("st-drv", [], None, searchable=True), "wide"),
                      html.Button([C.icon("simulate", 14), html.Span("Project positions", style={"marginLeft": "6px"})],
                                  id="st-proj-run", className="btn primary"),
                      html.Div("Runs 500 Monte Carlo races per plan (other cars keep their default plans); ~10-30 s on CPU.",
                               className="muted small field")),
            C.loading(html.Div(id="st-proj-out"))]), code="POS"),
    ], className="stack")


# ------------------------------------------------------------------ plans compared on the timeline
def _custom_plan(p: Any, c1: str | None, p1: int | None, c2: str | None, p2: int | None, c3: str | None) -> tuple[Any, str]:
    if not (c1 and c2 and p1):
        return None, "Set a start tyre, a first stop lap and the next tyre."
    p1 = int(p1)
    plan = [(c1, p1), (c2, p.total_laps - p1)] if not p2 else [(c1, p1), (c2, int(p2) - p1), (c3 or c2, p.total_laps - int(p2))]
    if any(n <= 0 for _, n in plan):
        return None, f"Stop laps must be increasing and before lap {p.total_laps}."
    if not E.valid_plan(plan, p.total_laps, p.min_stint_laps):
        return None, (f"Not a legal dry plan: every stint ≥ {p.min_stint_laps} laps and at least two different dry compounds "
                      "(unless intermediates are used).")
    return plan, ""


def _compared_plans(p: Any, sol: Any, table: pd.DataFrame, custom: Any) -> dict[str, Any]:
    plans: dict[str, Any] = {"DP plan": sol.nominal_plan(), "Best fixed": table["plan"].iloc[0], "Rule-based": E.rule_based_plan(p)}
    two = table[table["stops"] == 2]
    if not two.empty:
        plans["Best 2-stop"] = two["plan"].iloc[0]
    if custom is not None:
        plans["Custom"] = custom
    return plans


@callback(Output("st-gantt", "figure"), Output("st-trace", "figure"), Output("st-deg", "figure"), Output("st-custom-out", "children"),
          Output("st-drv", "options"), Output("st-drv", "value"),
          Input("st-race", "value"), Input("st-c1", "value"), Input("st-p1", "value"), Input("st-c2", "value"), Input("st-p2", "value"),
          Input("st-c3", "value"), Input("st-sc", "value"), State("st-drv", "value"))
def compare_plans(rid: str | None, c1: str, p1: int | None, c2: str, p2: int | None, c3: str, sc_lap: int | None, drv: str | None) -> Any:
    c = D.cat()
    e = theme.empty_figure("Select a race")
    if not rid:
        return e, e, e, None, [], None
    p, sol, table = _engine(c.dataset, rid)
    custom, why = _custom_plan(p, c1, p1, c2, p2, c3)
    plans = _compared_plans(p, sol, table, custom)
    forced = set(range(int(sc_lap), min(p.total_laps, int(sc_lap) + 3) + 1)) if sc_lap else None
    # gantt
    rows = []
    for name, plan in plans.items():
        lap = 1
        for comp, n in plan:
            rows.append({"who": name, "start": lap, "end": lap + n - 1, "compound": comp})
            lap += n
    st = pd.DataFrame(rows)
    pits = pd.DataFrame([{"who": k, "lap": lp} for k, pl in plans.items() for lp in E.plan_pit_laps(pl)])
    g = F.stint_gantt(st, list(plans), pits=pits, height=80 + 46 * len(plans))
    if forced:
        g.add_vrect(x0=min(forced) - 0.5, x1=max(forced) + 0.5, fillcolor=theme.AMBER, opacity=0.12, line_width=0)
    # race trace
    ref = E.lap_profile(p, plans["DP plan"], sc_laps=forced).set_index("lap")["cumulative_s"]
    tr = go.Figure()
    cmap = theme.color_map(list(plans))
    ends: list[tuple[float, float, str, str]] = []
    span = 1.0
    for name, plan in plans.items():
        prof = E.lap_profile(p, plan, sc_laps=forced)
        d = prof.set_index("lap")["cumulative_s"] - ref
        col = theme.AMBER if name == "Custom" else cmap[name]
        tr.add_trace(go.Scatter(x=d.index, y=d.values, mode="lines", name=name, line=dict(color=col, width=3 if name == "Custom" else 1.8),
                                hovertemplate=f"{name} lap %{{x}}: %{{y:+.1f}} s vs DP plan<extra></extra>"))
        ends.append((float(d.index[-1]), float(d.values[-1]), f"{name} {d.values[-1]:+.1f}s", col))
        span = max(span, float(np.nanmax(np.abs(d.values))))
    for x, y, txt, col in F.dodge_labels(ends, min_gap=span * 0.09):
        tr.add_annotation(x=x, y=y, text=txt, showarrow=False, xanchor="left", xshift=4, font=dict(size=9.5, color=col, family=theme.MONO))
    tr.add_hline(y=0, line=dict(color=theme.MUTED, width=1))
    tr.update_xaxes(title="Lap", range=[1, p.total_laps + 1])
    tr.update_yaxes(title="Δ cumulative time (s)")
    tr = theme.style(tr, height=80 + 46 * len(plans) if len(plans) > 5 else 320, margin=dict(l=50, r=110, t=10, b=34), showlegend=False)
    # degradation
    dg = go.Figure()
    age = np.arange(0, 41)
    for comp in ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE"):
        if comp not in p.tyres:
            continue
        tp = p.tyres[comp]
        dg.add_trace(go.Scatter(x=age, y=p.tyre_delta(comp, age), mode="lines+markers", name=comp.title(),
                                line=dict(color=theme.COMPOUND_SERIES.get(comp, theme.MUTED), width=2),
                                marker=dict(symbol=theme.COMPOUND_SYMBOL.get(comp, "circle"), size=5, maxdisplayed=10),
                                hovertemplate=f"{comp.title()} age %{{x}}: %{{y:+.2f}} s ({tp.source})<extra></extra>"))
    dg.update_xaxes(title="Tyre age (laps)")
    dg.update_yaxes(title="Lap-time delta vs base (s)")
    dg = theme.style(dg, height=320, legend=dict(orientation="h", y=1.08, x=0))
    # custom plan verdict
    if custom is None:
        out: Any = C.note(why, kind="note warn")
    else:
        t_c = E.plan_race_time(p, custom, sc_laps=forced)
        t_dp = E.plan_race_time(p, plans["DP plan"], sc_laps=forced)
        out = html.Div([html.Div(E.plan_label(custom), className="kpi-label"),
                        html.Div(f"{t_c - t_dp:+.1f} s", className="kpi-value accent"),
                        html.Div("vs DP plan, deterministic" + (" with the forced SC" if forced else ", green flag"), className="kpi-sub")],
                       className="kpi")
    ent = c.results()
    ent = ent[ent["race_id"] == rid].sort_values("position_order")
    opts = [{"label": f"{x.driver_code if isinstance(x.driver_code, str) else '—'} · {x.full_name}", "value": x.driver_id}
            for x in ent.itertuples()]
    vals = [o["value"] for o in opts]
    return g, tr, dg, out, opts, drv if drv in vals else (vals[0] if vals else None)


@callback(Output("st-proj-out", "children"), Input("st-proj-run", "n_clicks"), State("st-race", "value"), State("st-drv", "value"),
          State("st-c1", "value"), State("st-p1", "value"), State("st-c2", "value"), State("st-p2", "value"), State("st-c3", "value"),
          State("st-seed", "value"), prevent_initial_call=True)
def project(_: int, rid: str | None, drv: str | None, c1: str, p1: int | None, c2: str, p2: int | None, c3: str, seed: int | None) -> Any:
    from apex.simulation.builder import build_simulation
    from apex.simulation.race_sim import focus_strategy_comparison

    c = D.cat()
    if not (rid and drv):
        return C.note("Choose a driver.")
    base = build_simulation(c, rid, "recent_form", n_sims=500, seed=int(seed or 42))
    p = base["params"]
    _p, sol, table = _engine(c.dataset, rid)
    custom, _why = _custom_plan(p, c1, p1, c2, p2, c3)
    plans = _compared_plans(p, sol, table, custom)
    plans["Simulator default"] = base["default_plan"]
    cmp_ = focus_strategy_comparison(p, base["entrants"], base["scenario"], drv, plans)
    cmp_["plan"] = cmp_["strategy"].map(lambda k: E.plan_label(plans[k]))
    d = cmp_.sort_values("exp_position", ascending=False)
    fig = go.Figure(go.Scatter(x=d["exp_position"], y=d["strategy"], mode="markers",
                               marker=dict(size=11, color=[theme.AMBER if s == "Custom" else theme.CYAN for s in d["strategy"]]),
                               error_x=dict(type="data", symmetric=False, array=(d["pos_p90"] - d["exp_position"]).clip(lower=0),
                                            arrayminus=(d["exp_position"] - d["pos_p10"]).clip(lower=0), color=theme.AXIS, thickness=1.5, width=0),
                               customdata=d[["plan", "p_podium", "p_points"]].to_numpy(),
                               hovertemplate="%{y} (%{customdata[0]}): expected P%{x:.2f}<br>podium %{customdata[1]:.0%} · points "
                                             "%{customdata[2]:.0%}<extra></extra>"))
    fig.update_xaxes(autorange="reversed", title="Finishing position (expected, P10–P90 band)")
    fig.update_yaxes(showgrid=False)
    fig = theme.style(fig, height=60 + 44 * len(d), margin=dict(l=130, r=16, t=10, b=40))
    name = c.results().drop_duplicates("driver_id").set_index("driver_id")["full_name"].get(drv, drv)
    return html.Div([C.graph(figure=fig),
                     C.table(cmp_, columns=["strategy", "plan", "exp_position", "p_win", "p_podium", "p_points", "pos_p10", "pos_p90"],
                             formats={"exp_position": ".2f", "p_win": ".1%", "p_podium": ".1%", "p_points": ".1%", "pos_p10": ".0f",
                                      "pos_p90": ".0f"}, sort=False),
                     html.Div(f"{name}: 500 simulated races per plan, seed {int(seed or 42)}, pace from recent form. "
                              f"Sources: {base['sources']['pace']}; grid {base['sources']['grid']}.", className="muted small")])


@callback(Output("st-race", "value", allow_duplicate=True), Input("g-race", "value"), State("st-race", "options"),
          State("st-race", "value"), prevent_initial_call=True)
def sync_race(race_id: str | None, opts: list[dict[str, Any]] | None, cur: str | None) -> Any:
    vals = [o["value"] for o in (opts or [])]
    return race_id if race_id in vals and race_id != cur else no_update


@callback(Output("st-params", "children"), Output("st-kpis", "children"), Output("st-curve", "figure"),
          Output("st-families", "figure"), Output("st-mc", "figure"), Output("st-mc-table", "children"),
          Output("st-scmap", "figure"), Output("st-profile", "figure"),
          Input("st-run", "n_clicks"), Input("st-race", "value"),
          State("st-n", "value"), State("st-seed", "value"), State("st-sc", "value"), State("st-rain-from", "value"),
          State("st-rain-to", "value"))
def run(_: Any, rid: str | None, n: int, seed: int | None, sc_lap: int | None, rf: int | None, rt: int | None) -> Any:
    c = D.cat()
    e = theme.empty_figure("Select a race")
    if not rid:
        return None, [], e, e, e, None, e, e
    weather = WeatherScenario(int(rf), int(rt or rf + 8)) if rf else None
    if weather is None:
        p, sol, table = _engine(c.dataset, rid, 1)
    else:
        p = get_params(c, rid)
        sol, table = solve(p, weather=weather), _weather_plans(p, weather)
    plan = sol.nominal_plan()
    fam = E.best_per_family(table)
    rule = E.rule_based_plan(p)
    best_fixed = table["plan"].iloc[0]
    two = table[table["stops"] == 2]
    forced = set(range(int(sc_lap), min(p.total_laps, int(sc_lap) + 3) + 1)) if sc_lap else None
    strategies = {"DP policy (reacts to SC)": (sol.as_policy(), sol.best_start),
                  f"Best fixed: {E.plan_label(best_fixed)}": (E.plan_policy(best_fixed), best_fixed[0][0]),
                  f"Rule-based: {E.plan_label(rule)}": (E.plan_policy(rule), rule[0][0])}
    if not two.empty and E.plan_label(two["plan"].iloc[0]) != E.plan_label(best_fixed):
        tp = two["plan"].iloc[0]
        strategies[f"Best 2-stop: {E.plan_label(tp)}"] = (E.plan_policy(tp), tp[0][0])
    mc = E.monte_carlo(p, strategies, n_sims=int(n or 1000), seed=int(seed or 42), weather=weather, forced_sc=forced)
    params = _params_panel(p)
    s = mc["summary"]
    kpis = [
        C.kpi("Recommended (green flag)", E.plan_label(plan), f"DP start on {sol.best_start}"),
        C.kpi("Expected race time", f"{sol.expected_time_s:,.1f} s", "DP value incl. SC risk"),
        C.kpi("Gain vs rule-based", f"{float(s.loc[s['strategy'].str.startswith('Rule'), 'mean_s'].iloc[0] - s.loc[s['strategy'].str.startswith('DP'), 'mean_s'].iloc[0]):+.1f} s",
              "Monte Carlo mean difference"),
        C.kpi("P(≥1 neutralisation)", f"{mc['p_any_sc']:.0%}", "forced scenario" if forced else f"hazard {p.sc_hazard_per_lap:.3f}/lap"),
        C.kpi("Pit loss", f"{p.pit_loss_s:.1f} s", p.provenance.get("pit_loss", "")),
    ]
    return (params, kpis, _curve_fig(p, table), _families_fig(fam), _mc_fig(mc), _mc_table(mc),
            _scmap_fig(sol), _profile_fig(p, plan, weather, forced))


def _weather_plans(p: Any, w: WeatherScenario) -> pd.DataFrame:
    comps = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE")
    return E.enumerate_plans(p, max_stops=2, step=2, compounds=comps, weather=w)


def _params_panel(p: Any) -> Any:
    rows = [("Race laps", str(p.total_laps), "data"), ("Base lap", f"{p.base_lap_s:.3f} s", p.provenance.get("base_lap_s", "")),
            ("Fuel + track trend", f"{p.fuel_effect_s_per_lap:.3f} s/lap", p.provenance.get("fuel_effect", "")),
            ("Pit loss", f"{p.pit_loss_s:.1f} s", p.provenance.get("pit_loss", "")),
            ("SC hazard", f"{p.sc_hazard_per_lap:.4f} /lap, mean {p.sc_mean_duration_laps:.1f} laps", p.provenance.get("sc_hazard", "")),
            ("SC pit-loss factor", f"{p.sc_pit_loss_factor:.2f}", "assumption"), ("SC lap factor", f"{p.sc_lap_factor:.2f}", "assumption"),
            ("Lap noise σ", f"{p.lap_noise_s:.2f} s", "estimated (pooled residual)")]
    for comp, tp in p.tyres.items():
        rows.append((f"{comp}", f"offset {tp.offset_s:+.2f} s · deg {tp.deg_s_per_lap:.3f} s/lap", tp.source))
    body = [html.Tr([html.Td(a), html.Td(b, className="num"), html.Td(C.provenance_tag(src)), html.Td(src, className="muted small")])
            for a, b, src in rows]
    notes = [C.note(n, kind="warn") for n in p.notes]
    return C.card("Calibrated simulator parameters", html.Table(html.Tbody(body), className="mini-table"), *notes,
                  html.Div("Strategies are optimal only within this single-car simulator (no traffic, no rival reactions).",
                           className="muted small"), meta=f"{p.race_id} · {p.circuit_id}")


def _curve_fig(p: Any, table: pd.DataFrame) -> go.Figure:
    one = table[table["stops"] == 1].copy()
    if one.empty:
        return theme.empty_figure("No 1-stop plans")
    one["family"] = one["plan"].map(lambda pl: f"{pl[0][0]} → {pl[1][0]}")
    one["pit_lap"] = one["plan"].map(lambda pl: pl[0][1])
    fams = one.groupby("family")["race_time_s"].min().sort_values().index.tolist()[:6]
    best = one["race_time_s"].min()
    cmap = theme.color_map(fams)
    fig = go.Figure()
    for k, f in enumerate(fams):
        g = one[one["family"] == f].sort_values("pit_lap")
        fbest = g["race_time_s"].min()
        win = g[g["race_time_s"] <= fbest + 1.0]
        if k == 0:  # only the best family's window is shaded (neutral), to keep the plot readable
            fig.add_vrect(x0=win["pit_lap"].min() - 0.5, x1=win["pit_lap"].max() + 0.5, fillcolor=theme.TEXT_2, opacity=0.07,
                          line_width=0, annotation=dict(text=f"window {int(win['pit_lap'].min())}-{int(win['pit_lap'].max())}",
                                                        font=dict(color=theme.MUTED, size=10)))
        fig.add_trace(go.Scatter(x=g["pit_lap"], y=g["race_time_s"] - best, mode="lines", name=f, line=dict(color=cmap[f], width=2),
                                 hovertemplate=f"{f}, pit lap %{{x}}: +%{{y:.1f}} s vs best "
                                               f"(window {int(win['pit_lap'].min())}-{int(win['pit_lap'].max())})<extra></extra>"))
        opt = g.loc[g["race_time_s"].idxmin()]
        fig.add_trace(go.Scatter(x=[opt["pit_lap"]], y=[opt["race_time_s"] - best], mode="markers", showlegend=False,
                                 marker=dict(color=cmap[f], size=9, line=dict(width=2, color=theme.SURFACE)),
                                 hovertemplate=f"{f} optimum: pit lap %{{x}}<extra></extra>"))
    fig.update_xaxes(title="Pit lap")
    fig.update_yaxes(title="Race time vs best plan (s)", range=[-1, 40])
    return theme.style(fig, height=360)


def _families_fig(fam: pd.DataFrame) -> go.Figure:
    d = fam.head(10).iloc[::-1]
    fig = go.Figure(go.Bar(x=d["delta_to_best_s"], y=d["label"], orientation="h", marker=dict(color=theme.SERIES[0]),
                           text=d["delta_to_best_s"].map(lambda v: f"+{v:.1f} s"), textposition="outside", cliponaxis=False,
                           textfont=dict(color=theme.TEXT_2, size=11), hovertemplate="%{y}: +%{x:.2f} s<extra></extra>"))
    fig.update_yaxes(showgrid=False)
    fig.update_xaxes(title="Δ to best (s)")
    return theme.style(fig, height=360, margin=dict(l=190, r=50, t=16, b=44))


def _mc_fig(mc: dict[str, Any]) -> go.Figure:
    samples = mc["samples"]
    ref = [c for c in samples.columns if c.startswith("DP")][0]
    fig = go.Figure()
    for i, col in enumerate([c for c in samples.columns if c != ref]):
        d = samples[col] - samples[ref]
        fig.add_trace(go.Box(x=d, name=col, orientation="h", marker=dict(color=theme.series_color(i + 1), size=3),
                             line=dict(color=theme.series_color(i + 1), width=1.5), boxpoints="outliers", showlegend=False,
                             hovertemplate="%{x:+.1f} s vs DP<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=theme.MUTED, width=1))
    fig.update_xaxes(title="Race time minus DP policy (s); > 0 = DP faster")
    fig.update_yaxes(showgrid=False)
    return theme.style(fig, height=320, margin=dict(l=260, r=16, t=16, b=44))


def _mc_table(mc: dict[str, Any]) -> Any:
    s = mc["summary"].copy()
    return html.Div([C.table(s, columns=["strategy", "mean_s", "delta_mean_s", "std_s", "p05_s", "p95_s", "prob_best"],
                             formats={"mean_s": ",.1f", "delta_mean_s": "+.1f", "std_s": ".1f", "p05_s": ",.1f", "p95_s": ",.1f",
                                      "prob_best": ".0%"}, sort=False),
                     html.Div(f"{mc['n_sims']} simulated races, seed {mc['seed']}; every strategy sees the same Safety Cars "
                              "and lap noise.", className="muted small")])


def _scmap_fig(sol: Any) -> go.Figure:
    rows = pd.DataFrame(sol.sc_response())
    if rows.empty:
        return theme.empty_figure("—")
    rows["pit_if_sc"] = rows["if_sc"] != "STAY"
    rows["pit_if_green"] = rows["if_green"] != "STAY"
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rows["lap"], y=rows["tyre_age"], mode="lines", name="Tyre age on plan",
                             line=dict(color=theme.OTHER, width=2), hovertemplate="L%{x}: tyre age %{y}<extra></extra>"))
    sc = rows[rows["pit_if_sc"]]
    fig.add_trace(go.Scatter(x=sc["lap"], y=sc["tyre_age"], mode="markers", name="Pit if SC/VSC",
                             marker=dict(color=theme.SERIES[0], size=8), customdata=sc[["if_sc", "compound"]].to_numpy(),
                             hovertemplate="L%{x}: pit for %{customdata[0]} if neutralised (on %{customdata[1]})<extra></extra>"))
    gr = rows[rows["pit_if_green"]]
    fig.add_trace(go.Scatter(x=gr["lap"], y=gr["tyre_age"], mode="markers", name="Planned stop",
                             marker=dict(color=theme.SERIES[1], size=11, symbol="diamond"),
                             customdata=gr[["if_green"]].to_numpy(), hovertemplate="L%{x}: planned stop for %{customdata[0]}<extra></extra>"))
    fig.update_xaxes(title="Lap")
    fig.update_yaxes(title="Tyre age (laps)")
    return theme.style(fig, height=320)


def _profile_fig(p: Any, plan: Any, weather: Any, forced: set[int] | None) -> go.Figure:
    prof = E.lap_profile(p, plan, weather, forced)
    fig = go.Figure()
    for comp, g in prof.groupby("compound"):
        fig.add_trace(go.Scatter(x=g["lap"], y=g["lap_time_s"].where(~g["pit_in"]), mode="markers", name=comp,
                                 marker=dict(color=theme.COMPOUND_SERIES.get(comp, theme.OTHER), size=6,
                                             symbol=theme.COMPOUND_SYMBOL.get(comp, "circle")),
                                 hovertemplate=f"L%{{x}} {comp}: %{{y:.2f}} s<extra></extra>"))
    for lap in prof.loc[prof["pit_in"], "lap"]:
        fig.add_vline(x=lap + 0.5, line=dict(color=theme.MUTED, width=1))
    fig.update_xaxes(title="Lap")
    fig.update_yaxes(title="Modelled lap time (s, pit laps hidden)")
    return theme.style(fig, height=320)


@callback(Output("st-undercut", "figure"), Output("st-u-meta", "children"), Input("st-race", "value"), Input("st-u-lap", "value"),
          Input("st-u-gap", "value"), Input("st-u-comp", "value"))
def undercut(rid: str | None, lap: int | None, gap: float | None, comp: str) -> Any:
    if not rid or not lap:
        return theme.empty_figure("Set a lap"), ""
    p = get_params(D.cat(), rid)
    old, new = comp.split("|")
    t = E.undercut_analysis(p, int(lap), float(gap or 0), defender_age=int(lap), compound_old=old, compound_new=new)
    if t.empty:
        return theme.empty_figure("Too close to the end of the race"), ""
    colors = [theme.SERIES[2] if ok else theme.SERIES[1] for ok in t["undercut_successful"]]
    fig = go.Figure(go.Bar(x=t["defender_delay_laps"], y=t["gap_after_s"], marker=dict(color=colors),
                           customdata=t[["attacker_gain_s"]].to_numpy(),
                           hovertemplate="defender stops %{x} lap(s) later: attacker gains %{customdata[0]:+.2f} s → "
                                         "gap after %{y:+.2f} s<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=theme.MUTED, width=1))
    fig.update_xaxes(title="Laps the defender stays out after the attacker stops", dtick=1)
    fig.update_yaxes(title="Attacker ahead (+) / behind (−) after both stops (s)")
    theme.style(fig, height=320, showlegend=False)
    meta = f"Attacker {gap:.1f} s behind, both tyres aged {lap} laps; green = undercut succeeds, orange = defender keeps position."
    return fig, meta


@callback(Output("st-rl", "children"), Input("st-race", "value"))
def rl_panel(_: Any) -> Any:
    c = D.cat()
    card = load_card(c.dataset, "strategy", "rl_ppo")
    if not card:
        return C.empty_state("RL agent not trained", "Train PPO on the calibrated simulator (several minutes on CPU). It is "
                             "evaluated against the DP optimum and the rule-based baseline on held-out races.",
                             "python -m apex train rl")
    m = card["metrics"]
    rows = [(k.replace("_", " "), f"{v:,.1f} s", f"{m['mean_regret_vs_dp_s'].get(k, 0):+.1f} s" if k != "dp" else "—")
            for k, v in m["mean_time_s"].items()]
    ev = load_frame(c.dataset, "strategy", "rl_evaluation")
    extra = []
    if ev is not None and not ev.empty:
        forced = m.get("rl_forced_stop_rate")
        extra.append(html.Div(f"RL beats rule-based in {m['rl_beats_rule_based_rate']:.0%} of episodes; illegal strategies "
                              f"{m['rl_illegal_rate']:.0%}" + (f"; safety-layer forced stops in {forced:.0%} of episodes"
                                                               if forced is not None else "") + ".", className="small"))
    return html.Div([C.mini_table(rows, ("Policy", "Mean race time", "Regret vs DP"), (1, 2)), *extra,
                     html.Div(f"{m['episodes']} episodes on held-out races {', '.join(m['test_races'][:6])}… "
                              "DP is optimal within the simulator, so regret ≥ 0 is expected.", className="muted small")])
