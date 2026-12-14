"""ENG-13 Apex Race Engineer - a workspace around the tool-using engineer (not a generic chatbot).

Left: live dashboard context (season / Grand Prix / focus entity), system status and contextual suggested queries.
Centre: conversation with tool-execution indicators. Right: the numeric output of the tools rendered as a chart, the
sources, the tool trace and the grounding check. Numbers always come from Python tools (``apex.agents.tools``).
"""

from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from dash import ALL, Input, Output, State, callback, ctx, dcc, html, no_update

from apex.agents.llm import ollama_status
from apex.dashboard import components as C
from apex.dashboard import data as D
from apex.dashboard import theme
from apex.rag.index import index_manifest

LABEL_COLS = ("code", "driver_code", "strategy", "label", "corner", "full_name", "compound", "team", "defender_delay_laps", "lap")
METRIC_COLS = ("p_win", "p_dnf", "delta_to_best_s", "time_delta_b_minus_a", "gap_after_s", "exp_position", "p_podium",
               "median_lap_s", "deg_s_per_lap", "lap_time_s", "points", "probability")


def _context(c: Any, state: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"season": state.get("season")}
    row = D.race_row(c, state.get("race_id"))
    if row is not None:
        out.update(race_id=str(row["race_id"]), race=str(row["race_name"]), circuit=str(row.get("circuit_name", "")),
                   completed=bool(row.get("has_results")), laps=str(row["race_id"]) in set(c.lap_race_ids()))
    focus = state.get("focus")
    if focus == "driver" and state.get("driver_id"):
        d = c.drivers()
        hit = d[d["driver_id"] == state["driver_id"]]
        if not hit.empty:
            out.update(driver=str(hit.iloc[0]["full_name"]), code=str(hit.iloc[0]["code"] or ""))
    elif focus == "constructor" and state.get("constructor_id"):
        k = c.constructors()
        hit = k[k["constructor_id"] == state["constructor_id"]]
        if not hit.empty:
            out["constructor"] = str(hit.iloc[0]["name"])
    elif focus == "circuit" and state.get("circuit_id"):
        k = c.circuits()
        hit = k[k["circuit_id"] == state["circuit_id"]]
        if not hit.empty:
            out["circuit_focus"] = str(hit.iloc[0]["circuit_name"])
    return out


def _suggestions(c: Any, cx: dict[str, Any]) -> list[str]:
    race = f"{cx['season']} {cx['race']}" if cx.get("race") else None
    out: list[str] = []
    if race and not cx.get("completed"):
        out += [f"Who is likely to win the {race}?", f"What is the Safety Car risk at the {race}?",
                f"What is the retirement risk at the {race}?"]
    elif race and cx.get("laps"):
        out += [f"Summarise what happened at the {race}", f"What would happen if a Safety Car appeared on lap 30 at the {race}?",
                f"Should the driver pit now on lap 20 on 18-lap-old mediums at the {race}?", f"Summarise tyre degradation at the {race}",
                f"Explain the undercut using {race} data"]
    elif race:
        out += [f"Who won the {race}?", f"Summarise what happened at the {race}"]
    if cx.get("code") and race and cx.get("laps"):
        out.insert(1, f"Why did {cx['code']} lose time during the second stint at the {race}?")
        out.insert(2, f"What did {cx['code']} say on the radio at the {race}?")
    if cx.get("driver"):
        out.append(f"How did {cx['driver']} perform in {cx['season']}?")
    tel = c.telemetry_sessions()
    if tel:
        rid, s = tel[0]
        laps = c.laps(rid, s)
        codes = laps.groupby("driver_code")["lap_time_s"].min().sort_values().index[:2].tolist() if not laps.empty else []
        if len(codes) == 2:
            lab = c.race_label(rid).split(" · ", 1)[-1]
            out.append(f"Compare the telemetry of {codes[0]} and {codes[1]} at the {rid[:4]} {lab} {'qualifying' if s == 'Q' else 'race'}")
    if not out:
        out = ["Who is likely to win the next race?", "Explain the undercut", "What is a Safety Car pit-loss factor?"]
    return list(dict.fromkeys(out))[:8]


def layout(state: dict[str, Any] | None = None) -> Any:
    c = D.cat()
    if not c.available():
        return C.empty_state("No data", "Load a dataset first (Settings).")
    st = ollama_status()  # cached for 30 s (a refused localhost probe can take ~2 s on Windows)
    man = index_manifest(c.dataset)
    if st["available"] and st["model_installed"]:
        llm = C.status("good", f"LLM {st['model']} (Ollama) · tool calling")
    elif st["available"]:
        llm = C.status("warning", f"Ollama up, model '{st['model']}' missing · deterministic mode")
    else:
        llm = C.status("warning", "No local LLM · deterministic mode (tools answer directly)")
    rag = C.status("good", f"RAG {man['chunks']} chunks · {man['embedding_model']}") if man else \
        C.status("critical", "RAG index missing · python -m apex rag build")
    return html.Div([
        dcc.Store(id="en-history", data=[]), dcc.Store(id="en-sugg", data=[]),
        html.Div([
            html.Div([
                C.panel("Live context", html.Div(id="en-context"),
                        dcc.Checklist(id="en-usectx", options=[{"label": " Attach this context to my questions", "value": "on"}],
                                      value=["on"], className="check-inline", style={"marginTop": "8px"}), code="CTX"),
                C.panel("Systems", html.Div([llm, rag, C.status("good" if not c.is_synthetic else "warning", c.label)],
                                            className="stack", style={"gap": "6px"}), code="SYS"),
                C.panel("Suggested queries", html.Div(id="en-examples", className="examples"), code="SUG"),
            ], className="stack eng-side"),
            html.Div([
                C.panel("Conversation", C.loading(html.Div(id="en-chat", className="chat", children=[
                    html.Div("Ask about races, drivers, strategy, telemetry, tyres, risk or radio. Every number in an answer is "
                             "computed by a Python tool; the right-hand panel shows those outputs.", className="muted")])),
                        code="COM"),
                html.Div([dcc.Textarea(id="en-input", placeholder="e.g. Why did NOR lose time during the second stint at the 2024 British GP?",
                                       style={"width": "100%", "height": "64px"}),
                          html.Div([html.Button([C.icon("engineer", 14), html.Span("Ask the engineer", style={"marginLeft": "6px"})],
                                                id="en-ask", className="btn primary"),
                                    html.Button("Clear", id="en-clear", className="btn"),
                                    html.Span(id="en-status", className="muted small")], className="row", style={"marginTop": "8px"})],
                         className="panel"),
            ], className="stack eng-main"),
            html.Div([
                C.panel("Model output", C.loading(html.Div(id="en-viz", children=C.note("Charts of tool outputs appear here."))), code="OUT"),
                C.panel("Sources", html.Div(id="en-sources", children=C.note("—")), code="SRC"),
                C.panel("Tool trace & grounding", html.Div(id="en-trace", children=C.note("—")), code="TRC"),
            ], className="stack eng-side"),
        ], className="eng"),
        C.panel("How answers are produced", dcc.Markdown(
            "1. **Entity resolution** - race, drivers, lap, compound from your question (plus the live context if attached) · "
            "2. **Tool selection** - LLM tool-calling (Ollama) or deterministic router · "
            "3. **Python tools** - warehouse queries, statistics, ML predictions, DP / Monte Carlo simulation · "
            "4. **Document retrieval** - hybrid dense + keyword search · "
            "5. **Explanation** - the LLM writes prose *only* from tool outputs · "
            "6. **Grounding check** - numbers not found in tool outputs are flagged", className="md small"), code="HOW"),
    ], className="stack")


@callback(Output("en-context", "children"), Output("en-examples", "children"), Output("en-sugg", "data"), Input("apex-state", "data"))
def context_panel(state: dict[str, Any] | None) -> Any:
    c = D.cat()
    cx = _context(c, state or {})
    rows: list[tuple[Any, ...]] = [("Season", str(cx.get("season") or "—")), ("Grand Prix", cx.get("race", "—")),
                                   ("Status", ("completed" + (" · lap data" if cx.get("laps") else " · no lap data")) if cx.get("completed")
                                    else ("upcoming" if cx.get("race") else "—"))]
    for k, lab in (("driver", "Driver focus"), ("constructor", "Team focus"), ("circuit_focus", "Circuit focus")):
        if cx.get(k):
            rows.append((lab, cx[k]))
    sugg = _suggestions(c, cx)
    chips = [html.Button(q, id={"type": "en-ex", "i": i}, className="chip-q", n_clicks=0) for i, q in enumerate(sugg)]
    return C.mini_table(rows), chips, sugg


@callback(Output("en-input", "value"), Input({"type": "en-ex", "i": ALL}, "n_clicks"), State("en-sugg", "data"), prevent_initial_call=True)
def example(clicks: list[int | None], sugg: list[str] | None) -> Any:
    if not ctx.triggered_id or not any(clicks or []):
        return no_update
    i = ctx.triggered_id["i"]
    return (sugg or [])[i] if i < len(sugg or []) else no_update


def _with_context(question: str, cx: dict[str, Any]) -> str:
    """Append the live dashboard context unless the question already names a season / race / driver."""
    q = question.lower()
    extra = []
    if cx.get("race") and not any(t in q for t in (str(cx.get("season")), cx["race"].lower().replace(" grand prix", ""))):
        extra.append(f"at the {cx['season']} {cx['race']}")
    if cx.get("code") and cx["code"].lower() not in q and cx.get("driver", "").split(" ")[-1].lower() not in q:
        extra.append(f"(driver {cx['code']})")
    return question if not extra else f"{question.rstrip('?')} {' '.join(extra)}?"


@callback(Output("en-chat", "children"), Output("en-history", "data"), Output("en-status", "children"), Output("en-viz", "children"),
          Output("en-sources", "children"), Output("en-trace", "children"),
          Input("en-ask", "n_clicks"), Input("en-clear", "n_clicks"), State("en-input", "value"), State("en-history", "data"),
          State("en-usectx", "value"), State("apex-state", "data"), prevent_initial_call=True)
def ask(_: int | None, __: int | None, question: str | None, history: list[dict[str, Any]], usectx: list[str] | None,
        state: dict[str, Any] | None) -> Any:
    from apex.agents.engineer import RaceEngineer

    none = C.note("—")
    if ctx.triggered_id == "en-clear":
        return [html.Div("Conversation cleared.", className="muted")], [], "", C.note("Charts of tool outputs appear here."), none, none
    if not question or not question.strip():
        return no_update, no_update, "Type a question first.", no_update, no_update, no_update
    c = D.cat()
    q = question.strip()
    effective = _with_context(q, _context(c, state or {})) if usectx else q
    t0 = time.time()
    eng = RaceEngineer(c)
    llm_hist = [{"role": h["role"], "content": h["content"]} for h in history if h["role"] in ("user", "assistant")]
    ans = eng.answer(effective, llm_hist)
    dt = time.time() - t0
    history = history + [{"role": "user", "content": q, "effective": effective if effective != q else None},
                         {"role": "assistant", "content": ans.answer, "mode": ans.mode, "tools": ans.tool_calls,
                          "entities": ans.entities, "grounding": ans.grounding, "seconds": round(dt, 1)}]
    tools = ans.tool_calls
    srcs = list(dict.fromkeys(s for t in tools for s in t.get("sources", [])))
    sources = html.Ul([html.Li(s, className="small") for s in srcs]) if srcs else C.note("No sources (no tool succeeded).")
    g = ans.grounding or {}
    trace = html.Div([
        html.Div([_tool_chip(t) for t in tools], className="row", style={"gap": "6px", "flexWrap": "wrap"}),
        html.Div(f"Mode: {ans.mode} · {dt:.1f} s", className="small", style={"marginTop": "6px"}),
        html.Div(("Grounding: all numbers verified against tool outputs" if g.get("grounded") else
                  f"Grounding: unverified numbers {g.get('unverified_numbers')}") if g.get("checked") else
                 f"Grounding: {g.get('note', 'not checked')}", className="small"),
        html.Details([html.Summary("Entities"), html.Pre(json.dumps(ans.entities, indent=1, default=str))], className="trace"),
    ])
    return _render(history), history, f"Answered in {ans.mode} mode ({dt:.1f} s).", _viz(tools), sources, trace


def _tool_chip(t: dict[str, Any]) -> html.Span:
    return html.Span([html.Span(className="dot"), t["tool"].replace("_", " ")], className="chip" if t.get("ok") else "chip warn",
                     title=t.get("summary", "")[:300])


def _frames(data: Any) -> list[tuple[str, pd.DataFrame]]:
    out: list[tuple[str, pd.DataFrame]] = []
    if isinstance(data, list) and data and isinstance(data[0], dict):
        out.append(("", pd.DataFrame(data)))
    elif isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                out.append((k, pd.DataFrame(v)))
    return out


def _viz(tools: list[dict[str, Any]]) -> Any:
    """Chart the numeric output of the first tool whose data has a label column and a known metric column."""
    for t in tools:
        if not t.get("ok"):
            continue
        frames = _frames(t.get("data"))
        if t["tool"] == "simulate_race" and len(frames) == 2:
            a, b = frames[0][1].set_index("code"), frames[1][1].set_index("code")
            top = a["p_win"].sort_values(ascending=False).head(8).index
            fig = go.Figure([go.Bar(x=list(top), y=a.loc[top, "p_win"], name="Baseline", marker=dict(color=theme.series_color(0))),
                             go.Bar(x=list(top), y=b.reindex(top)["p_win"], name="Scenario", marker=dict(color=theme.AMBER))])
            fig.update_yaxes(tickformat=".0%", title="Win probability")
            return _fig_block(fig, "simulate_race · baseline vs scenario (same seed)")
        for key, df in frames:
            lab = next((col for col in LABEL_COLS if col in df), None)
            met = next((col for col in METRIC_COLS if col in df and pd.api.types.is_numeric_dtype(df[col])), None)
            if not lab or not met or df[met].notna().sum() < 2:
                continue
            d = df.dropna(subset=[met]).copy()
            if met in ("p_win", "p_dnf", "p_podium", "probability"):
                d = d.sort_values(met, ascending=False).head(12)
            else:
                d = d.head(16)
            pct = met.startswith("p_") or met == "probability"
            if lab == "lap":
                fig = go.Figure(go.Scatter(x=d[lab], y=d[met], mode="lines", line=dict(color=theme.CYAN)))
            else:
                cols = [theme.STATUS["good"] if (met in ("time_delta_b_minus_a", "gap_after_s") and v > 0) else
                        (theme.STATUS["critical"] if met in ("time_delta_b_minus_a", "gap_after_s") else theme.CYAN_2) for v in d[met]]
                fig = go.Figure(go.Bar(x=d[lab].astype(str), y=d[met], marker=dict(color=cols),
                                       hovertemplate="%{x}: %{y" + (":.1%" if pct else ":.3f") + "}<extra></extra>"))
            fig.update_yaxes(title=met.replace("_", " "), tickformat=".0%" if pct else None)
            return _fig_block(fig, f"{t['tool'].replace('_', ' ')}{' · ' + key if key else ''} · {met.replace('_', ' ')}")
    return C.note("The last answer has no tabular numeric output to chart (text / document answer).")


def _fig_block(fig: go.Figure, caption: str) -> Any:
    return html.Div([C.graph(figure=theme.style(fig, height=300, margin=dict(l=50, r=10, t=10, b=60))),
                     html.Div(f"Rendered directly from tool data: {caption}", className="credit")])


def _render(history: list[dict[str, Any]]) -> list[Any]:
    out = []
    for h in history:
        if h["role"] == "user":
            out.append(html.Div([html.Div("YOU", className="msg-meta"), html.Div(h["content"]),
                                 html.Div(f"with context → {h['effective']}", className="muted small") if h.get("effective") else None],
                                className="msg user"))
            continue
        tools = h.get("tools", [])
        chips = html.Div([_tool_chip(t) for t in tools], className="row", style={"gap": "6px", "flexWrap": "wrap", "marginBottom": "6px"})
        trace = html.Details([html.Summary(f"Tool trace · {len(tools)} call(s) · mode: {h.get('mode')} · {h.get('seconds', '')} s"),
                              html.Pre(json.dumps([{"tool": t["tool"], "ok": t["ok"], "sources": t["sources"]} for t in tools],
                                                  indent=1))], className="trace")
        out.append(html.Div([html.Div("APEX RACE ENGINEER", className="msg-meta"), chips, dcc.Markdown(h["content"], className="md"), trace],
                            className="msg bot"))
    return out
