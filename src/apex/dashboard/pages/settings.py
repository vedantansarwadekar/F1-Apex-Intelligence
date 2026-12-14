"""Settings - data mode, data inventory, background jobs (ingest / train / index), validation and LLM status."""

from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd
from dash import ALL, Input, Output, callback, ctx, dcc, html, no_update

from apex.agents.llm import ollama_status
from apex.config import get_settings
from apex.dashboard import components as C
from apex.dashboard import jobs
from apex.data.catalog import data_status, read_app_state, resolve_dataset, write_app_state

JOBS = [
    ("demo", "Generate synthetic demo dataset", "Fictional data for demo mode (~30 s)"),
    ("ingest_jolpica", "Download results (Jolpica-F1)", "Schedules, results, qualifying, sprint, pit stops (~10 min, throttled)"),
    ("ingest_openf1", "Download lap timing + telemetry (OpenF1)", "Laps, stints, race control, weather, telemetry (~30 min)"),
    ("ingest_radio", "Download + transcribe team radio", "OpenF1 clips, Whisper on CPU (slow: ~1-2 s per clip)"),
    ("train_race", "Train race prediction models", "Rolling-origin backtests (~3-5 min)"),
    ("train_laptime", "Train lap-time & degradation models", "Includes LSTM/GRU/TCN/Transformer (~5-15 min)"),
    ("train_strategy", "Calibrate strategy simulator", "Per-race parameters (~1 min)"),
    ("train_risk", "Train Safety Car & DNF models", "~1-2 min"),
    ("train_radio", "Train radio NLP models", "~1-2 min"),
    ("train_rl", "Train RL strategy agent (PPO)", "~5-15 min"),
    ("rag", "Build RAG index", "Embeds docs + race reports (~1-3 min)"),
]


def _job_fn(kind: str) -> Any:
    if kind == "demo":
        from apex.data.synthetic.generator import generate_synthetic_dataset

        return generate_synthetic_dataset
    if kind == "ingest_jolpica":
        from apex.data.ingestion.jolpica import ingest_jolpica

        return ingest_jolpica
    if kind == "ingest_openf1":
        from apex.data.ingestion.openf1_loader import ingest_openf1

        return ingest_openf1
    if kind == "ingest_radio":
        from apex.data.ingestion.radio import ingest_radio

        return ingest_radio
    if kind.startswith("train_"):
        from apex.models.training import train

        target = kind.split("_", 1)[1]
        return lambda: train(target)
    if kind == "rag":
        from apex.rag.index import build_index

        return build_index
    raise ValueError(kind)


def layout() -> Any:
    state = read_app_state()
    mode = state.get("mode") or get_settings().data_mode
    return html.Div([
        html.Div([
            C.card("Data mode", C.radio("se-mode", [{"label": "Auto (real if available)", "value": "auto"},
                                                    {"label": "Real data", "value": "real"},
                                                    {"label": "Synthetic demo", "value": "demo"}], mode),
                   html.Div(id="se-mode-msg", className="small", style={"marginTop": "8px"}),
                   html.Div("Real and synthetic datasets are stored, trained and indexed separately - never mixed.",
                            className="muted small")),
            C.card("Local LLM (Ollama)", html.Div(id="se-llm"),
                   html.Button("Re-check", id="se-llm-check", className="btn", style={"marginTop": "8px"})),
            C.card("Validation", html.Button("Validate all tables", id="se-validate", className="btn"),
                   C.loading(html.Div(id="se-validate-out", style={"marginTop": "8px"}))),
        ], className="grid g3"),
        C.card("Background jobs", html.Div([
            html.Div([html.Div([html.Button(label, id={"type": "se-job", "k": k}, className="btn"),
                                html.Div(desc, className="muted small")], style={"display": "flex", "flexDirection": "column", "gap": "4px"})
                      for k, label, desc in JOBS], className="grid g4"),
            html.Div(id="se-job-msg", className="small", style={"marginTop": "10px"}),
            html.Pre(id="se-job-log", style={"maxHeight": "260px", "overflowY": "auto"}),
            dcc.Interval(id="se-poll", interval=3000),
        ]), meta="One job at a time; logs stream below"),
        C.card("Data inventory", C.loading(html.Div(id="se-inventory"))),
        C.card("Configuration (configs/default.yaml + overrides)", html.Details([
            html.Summary("Show configuration"), html.Pre(json.dumps(get_settings().as_dict(), indent=1, default=str))])),
    ])


@callback(Output("se-mode-msg", "children"), Input("se-mode", "value"), prevent_initial_call=True)
def set_mode(mode: str) -> Any:
    write_app_state(mode=mode)
    return html.Span(["Active dataset: ", html.B(resolve_dataset()), ". ", dcc.Link("Reload pages", href="/settings"),
                      " to apply everywhere."])


@callback(Output("se-llm", "children"), Input("se-llm-check", "n_clicks"))
def llm(_: Any) -> Any:
    st = ollama_status(force=True)
    s = get_settings()
    if st["available"]:
        head = C.status("good" if st["model_installed"] else "warning",
                        f"Ollama reachable · models: {', '.join(st['models']) or 'none'}")
    else:
        head = C.status("warning", st["error"] or "Not reachable")
    return html.Div([head, dcc.Markdown(
        f"Configured model: `{s.get('llm.model')}` at `{s.get('llm.base_url')}`.\n\n"
        "Without Ollama the AI Race Engineer runs in **deterministic mode** (all numbers from tools).\n\n"
        f"Setup (free, local): install from https://ollama.com, then `ollama pull {s.get('llm.model')}`. "
        "Change the model with `APEX_LLM__MODEL=llama3.2:3b`.", className="md small")])


@callback(Output("se-validate-out", "children"), Input("se-validate", "n_clicks"), prevent_initial_call=True)
def validate(_: int) -> Any:
    from apex.data.catalog import validate_all

    rep = validate_all()
    rows = []
    for ds, reports in rep.items():
        for r in reports:
            lv = "good" if r["ok"] and not r["warnings"] else ("warning" if r["ok"] else "critical")
            msg = "; ".join(r["errors"] + r["warnings"])[:160] or "ok"
            rows.append((ds, r["table"], f"{r['rows']:,}", C.status(lv, msg)))
    return C.mini_table(rows, ("Dataset", "Table", "Rows", "Result"), (2,))


@callback(Output("se-job-msg", "children"), Input({"type": "se-job", "k": ALL}, "n_clicks"), prevent_initial_call=True)
def start_job(clicks: list[int | None]) -> Any:
    if not ctx.triggered_id or not any(clicks or []):
        return no_update
    kind = ctx.triggered_id["k"]
    ok, msg = jobs.start(kind, _job_fn(kind))
    return C.status("good" if ok else "warning", msg)


@callback(Output("se-job-log", "children"), Output("se-inventory", "children"), Input("se-poll", "n_intervals"))
def poll(_: int | None) -> Any:
    j = jobs.current()
    log = "No job started in this session."
    if j:
        elapsed = int(time.time() - j["started"])
        log = f"[{j['status'].upper()}] {j['kind']} · {elapsed}s\n" + "\n".join(j["log"][-40:])
        if j["status"] != "running" and j.get("result") is not None:
            log += "\n\nResult: " + json.dumps(j["result"], default=str)[:1500]
    return log, _inventory()


_INV_CACHE: dict[str, Any] = {"t": 0.0, "v": None}


def _inventory() -> Any:
    if _INV_CACHE["v"] is not None and time.time() - _INV_CACHE["t"] < 15:
        return _INV_CACHE["v"]
    st = data_status()
    blocks = [html.Div(f"Active dataset: {st['active_dataset']} (configured mode: {st['configured_mode']})", className="small")]
    for ds, info in st["datasets"].items():
        rows = [{"table": t, "rows": v["rows"], "updated_utc": str(v["updated_at"])[:16]} for t, v in info["tables"].items()]
        blocks.append(html.H4(f"{ds} · {'available' if info['available'] else 'not available'} · seasons "
                              f"{info['seasons'][0] if info['seasons'] else '—'}–{info['seasons'][-1] if info['seasons'] else '—'} · "
                              f"telemetry sessions: {len(info['telemetry_sessions'])}"))
        blocks.append(C.table(pd.DataFrame(rows), page_size=20, sort=False) if rows else html.Div("empty", className="muted small"))
    _INV_CACHE.update(t=time.time(), v=html.Div(blocks))
    return _INV_CACHE["v"]
