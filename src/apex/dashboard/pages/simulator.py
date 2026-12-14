"""Race Simulator - Monte Carlo outcomes, position distributions, scenario and strategy comparison."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, dcc, html

from apex.dashboard import components as C
from apex.dashboard import data as D
from apex.dashboard import theme
from apex.strategy.model import WeatherScenario


def _race_opts(c: Any) -> list[dict[str, Any]]:
    out = []
    nxt = c.next_race()
    if nxt is not None:
        out.append({"label": f"UPCOMING · {int(nxt['season'])} {nxt['race_name']}", "value": str(nxt["race_id"])})
    lap_ids = set(c.lap_race_ids())
    out += [o for o in c.race_options() if o["value"] in lap_ids]
    return out


def layout(race_id: str | None = None) -> Any:
    """Monte Carlo race simulator (embedded in Race Intelligence). ``race_id``: preselect the header race if available."""
    c = D.cat()
    if not c.available():
        return C.empty_state("No data", "Load a dataset first (Settings).")
    opts = _race_opts(c)
    if not opts:
        return C.empty_state("No calibratable races", "The simulator needs lap timing for at least one race.",
                             "python -m apex ingest openf1")
    vals = [o["value"] for o in opts]
    return html.Div([
        C.filters(
            C.field("Race (upcoming or with lap data)", C.dropdown("si-race", opts, race_id if race_id in vals else vals[0],
                                                                   searchable=True), "wide"),
            C.field("Pace source", C.radio("si-pace", [{"label": "Recent form (pre-race)", "value": "recent_form"},
                                                       {"label": "This race (what-if replay)", "value": "race_actual"}],
                                           "recent_form")),
            C.field("Simulations", C.dropdown("si-n", [{"label": str(n), "value": n} for n in (500, 1000, 2000, 5000)], 2000), "narrow"),
            C.field("Seed", dcc.Input(id="si-seed", type="number", value=42, min=0, step=1, className="text-input",
                                      style={"width": "80px"}), "narrow"),
        ),
        C.filters(
            C.field("Scenario: SC on lap", dcc.Input(id="si-sc", type="number", min=2, step=1, placeholder="none",
                                                     className="text-input", style={"width": "100px"}), "narrow"),
            C.field("Rain from lap", dcc.Input(id="si-rf", type="number", min=2, step=1, placeholder="none", className="text-input",
                                               style={"width": "90px"}), "narrow"),
            C.field("Rain to lap", dcc.Input(id="si-rt", type="number", min=2, step=1, placeholder="—", className="text-input",
                                             style={"width": "90px"}), "narrow"),
            C.field("Options", dcc.Checklist(id="si-opts", options=[{"label": "Disable random Safety Cars", "value": "nosc"}],
                                             value=[], className="check-inline")),
            html.Button("Run simulation", id="si-run", className="btn primary"),
        ),
        html.Div(id="si-kpis", className="kpi-strip"),
        html.Div([C.card("Outcome probabilities", C.graph("si-probs")),
                  C.card("Finishing-position distribution", C.graph("si-heat"), meta="P(driver finishes in position k)")],
                 className="grid g2"),
        C.card("Scenario vs baseline (same seed, common random numbers)", C.graph("si-scenario"),
               meta="Shown when a Safety Car or rain scenario is set"),
        C.card("Simulation table", C.loading(html.Div(id="si-table"))),
        html.Div([C.field("Focus driver strategy test", C.dropdown("si-focus", [], None), "narrow"),
                  html.Button("Compare strategies for driver", id="si-focus-run", className="btn")], className="filters"),
        html.Div([C.card("Strategy comparison for the focus driver", C.loading(html.Div(id="si-focus-out"))),
                  C.card("Assumptions & sources", html.Div(id="si-assume"))], className="grid g2"),
        dcc.Store(id="si-store"),
    ])


def _scenario(sc: int | None, rf: int | None, rt: int | None, opts: list[str]) -> dict[str, Any]:
    kw: dict[str, Any] = {}
    if sc:
        kw["forced_sc_lap"] = int(sc)
    if rf:
        kw["weather"] = WeatherScenario(int(rf), int(rt or rf + 10))
    if "nosc" in (opts or []):
        kw["disable_sc"] = True
    return kw


@callback(Output("si-kpis", "children"), Output("si-probs", "figure"), Output("si-heat", "figure"),
          Output("si-scenario", "figure"), Output("si-table", "children"), Output("si-assume", "children"),
          Output("si-focus", "options"), Output("si-focus", "value"),
          Input("si-run", "n_clicks"), Input("si-race", "value"), State("si-pace", "value"), State("si-n", "value"),
          State("si-seed", "value"), State("si-sc", "value"), State("si-rf", "value"), State("si-rt", "value"),
          State("si-opts", "value"))
def run(_: Any, rid: str | None, pace: str, n: int, seed: int | None, sc: int | None, rf: int | None, rt: int | None,
        opts: list[str]) -> Any:
    from apex.simulation.builder import build_simulation

    c = D.cat()
    e = theme.empty_figure("Select a race")
    if not rid:
        return [], e, e, e, None, None, [], None
    if pace == "race_actual" and rid not in set(c.lap_race_ids()):
        pace = "recent_form"
    seed = int(seed or 42)
    n = int(n or 2000)
    base = build_simulation(c, rid, pace, n_sims=n, seed=seed)
    kw = _scenario(sc, rf, rt, opts)
    scen = build_simulation(c, rid, pace, n_sims=n, seed=seed, **kw) if kw else None
    res = scen or base
    t = res["table"]
    fav = t.sort_values("p_win", ascending=False).iloc[0]
    kpis = [C.kpi("Favourite", f"{fav['code']} {fav['p_win']:.0%}", f"win probability ({n} races)"),
            C.kpi("P(≥1 Safety Car)", f"{res['p_safety_car']:.0%}", f"mean {res['mean_sc_laps']:.1f} SC laps"),
            C.kpi("Expected retirements", f"{t['p_dnf_sim'].sum():.1f}", "sum of simulated DNF rates"),
            C.kpi("Winner race time", f"{res['winner_time_mean_s'] / 60:.1f} min" if res["winner_time_mean_s"] else "—", "mean"),
            C.kpi("Default plan", " → ".join(f"{cmp_[0]}{n_}" for cmp_, n_ in res["default_plan"]), "DP plan ± 3 laps per car")]
    d = t.sort_values("p_win", ascending=True).tail(12)
    f1 = go.Figure()
    for i, (col, name) in enumerate((("p_win", "Win"), ("p_podium", "Podium"), ("p_points", "Points"))):
        f1.add_trace(go.Bar(y=d["code"], x=d[col], name=name, orientation="h", marker=dict(color=theme.series_color(i)),
                            hovertemplate=f"%{{y}} {name.lower()}: %{{x:.1%}}<extra></extra>"))
    f1.update_xaxes(tickformat=".0%", range=[0, 1])
    f1.update_yaxes(showgrid=False)
    theme.style(f1, height=440, barmode="group", bargap=0.25, bargroupgap=0.05, margin=dict(l=56, r=16, t=36, b=40))
    pdist = res["position_distribution"].loc[t["code"]]
    f2 = go.Figure(go.Heatmap(z=pdist.to_numpy(), x=[f"P{k}" for k in pdist.columns], y=list(pdist.index),
                              colorscale=theme.SEQ_SCALE, zmin=0, colorbar=dict(tickformat=".0%", thickness=10, outlinewidth=0,
                                                                             tickfont=dict(color=theme.MUTED)),
                              hovertemplate="%{y} finishes %{x}: %{z:.1%}<extra></extra>", xgap=1, ygap=1))
    f2.update_yaxes(autorange="reversed", showgrid=False)
    f2.update_xaxes(showgrid=False)
    theme.style(f2, height=440, margin=dict(l=56, r=16, t=16, b=40))
    if scen is None:
        f3 = theme.empty_figure("No scenario set - add a Safety Car lap or rain laps and run")
    else:
        a, b = scen["table"].set_index("code"), base["table"].set_index("code")
        delta = (a["p_win"] - b["p_win"]).reindex(b.index).sort_values()
        dpos = (a["exp_position"] - b["exp_position"]).reindex(delta.index)
        colors = [theme.DIVERGING[-1][1] if v > 0 else theme.DIVERGING[0][1] for v in delta.values]
        f3 = go.Figure(go.Bar(x=delta.index, y=delta.values, marker=dict(color=colors), customdata=dpos.to_numpy(),
                              hovertemplate="%{x}: Δ win %{y:+.1%}, Δ expected position %{customdata:+.2f}<extra></extra>"))
        f3.add_hline(y=0, line=dict(color=theme.MUTED, width=1))
        f3.update_yaxes(title="Δ win probability (scenario − baseline)", tickformat="+.0%")
        theme.style(f3, height=300)
    tbl = C.table(t, columns=["code", "team", "grid", "pace_offset_s", "p_win", "p_podium", "p_points", "p_dnf_sim", "exp_position",
                              "pos_p10", "pos_p90", "mean_stops"],
                  formats={"pace_offset_s": "+.3f", "p_win": ".1%", "p_podium": ".1%", "p_points": ".1%", "p_dnf_sim": ".1%",
                           "exp_position": ".2f", "pos_p10": ".0f", "pos_p90": ".0f", "mean_stops": ".2f", "grid": ".0f"},
                  page_size=22)
    src = res["sources"]
    s_ = res["scenario"]
    assume = html.Div([
        C.mini_table([("Pace", src["pace"]), ("Grid", src["grid"]), ("Retirements", src["dnf"]),
                      ("Overtaking ease", src["overtake_ease"]), ("Strategies", src["strategy"]),
                      ("SC hazard (total)", f"{res['target_sc_hazard']:.4f}/lap = independent {res['independent_sc_hazard']:.4f} + "
                                            f"incident-triggered {res['incident_sc_hazard']:.4f}")]),
        C.assumption(f"Incident share of retirements {s_.incident_share:.0%}; P(SC | incident) capped at "
                     f"{res['p_sc_given_incident_effective']:.2f} so the total SC rate stays calibrated (no double counting)."),
        C.assumption(f"Race-day form noise σ = {s_.form_std_s} s/lap per driver; held-up cars lose dirty-air time."),
        *[C.note(x, kind="warn") for x in src.get("notes", [])],
        html.Div(f"{n} simulations, seed {seed}: identical inputs reproduce identical outputs.", className="muted small"),
    ])
    fopts = [{"label": r.code, "value": r.driver_id} for r in t.itertuples()]
    return kpis, f1, f2, f3, tbl, assume, fopts, fopts[0]["value"] if fopts else None


@callback(Output("si-focus-out", "children"), Input("si-focus-run", "n_clicks"), State("si-focus", "value"),
          State("si-race", "value"), State("si-pace", "value"), State("si-seed", "value"), prevent_initial_call=True)
def focus(_: int, driver: str | None, rid: str | None, pace: str, seed: int | None) -> Any:
    from apex.simulation.builder import build_simulation
    from apex.simulation.race_sim import focus_strategy_comparison
    from apex.strategy import engine as E

    c = D.cat()
    if not (driver and rid):
        return C.note("Choose a driver.")
    if pace == "race_actual" and rid not in set(c.lap_race_ids()):
        pace = "recent_form"
    base = build_simulation(c, rid, pace, n_sims=600, seed=int(seed or 42))
    p = base["params"]
    table = E.enumerate_plans(p, step=2)
    plans = {"DP plan": base["default_plan"], "Rule-based": E.rule_based_plan(p)}
    for stops in (1, 2):
        sub = table[table["stops"] == stops]
        if not sub.empty:
            plans[f"Best {stops}-stop"] = sub["plan"].iloc[0]
    alt_first = table[table["plan"].map(lambda pl: pl[0][0]) != base["default_plan"][0][0]]
    if not alt_first.empty:
        plans["Alternative start tyre"] = alt_first["plan"].iloc[0]
    cmp_ = focus_strategy_comparison(p, base["entrants"], base["scenario"], driver, plans)
    cmp_["plan"] = cmp_["strategy"].map(lambda k: E.plan_label(plans[k]))
    return html.Div([C.table(cmp_, columns=["strategy", "plan", "exp_position", "p_win", "p_podium", "p_points", "pos_p10", "pos_p90"],
                             formats={"exp_position": ".2f", "p_win": ".1%", "p_podium": ".1%", "p_points": ".1%",
                                      "pos_p10": ".0f", "pos_p90": ".0f"}, sort=False),
                     html.Div("600 races per strategy with the same seed; other cars keep their default plans.",
                              className="muted small")])


_ = pd
