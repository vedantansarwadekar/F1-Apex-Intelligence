"""ApexHeader and ApexSidebar - the command-center frame around every page."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dash import dcc, html

from apex.dashboard import components as C


@dataclass(frozen=True)
class Page:
    path: str
    module: str
    title: str
    icon: str
    code: str
    group: str
    subtitle: str = ""


PAGES = [
    Page("/", "command", "Command Center", "command", "CMD-01", "Command", "Season, race and model situation overview"),
    Page("/race-intelligence", "race_intel", "Race Intelligence", "race", "RIQ-02", "Command",
         "Outcome probabilities, explanations and Monte Carlo race simulation"),
    Page("/drivers", "drivers", "Driver Profiles", "driver", "DRV-03", "Profiles", "Career intelligence for any driver since 1950"),
    Page("/constructors", "constructors", "Constructor Profiles", "constructor", "CON-04", "Profiles", "Team history, drivers and dominance"),
    Page("/circuits", "circuits", "Circuit Intelligence", "circuit", "CIR-05", "Profiles", "Venue geometry, records and race character"),
    Page("/weekend", "weekend", "Race Weekend Analytics", "weekend", "RWA-06", "Race", "Grid, race replay, pace, stints and race control"),
    Page("/telemetry", "telemetry", "Telemetry Lab", "telemetry", "TEL-07", "Race", "Two-driver lap engineering workstation"),
    Page("/tyres", "tyres", "Tire Degradation", "tyre", "TYR-08", "Race", "Degradation curves and lap-time forecasting"),
    Page("/strategy", "strategy", "Pit Strategy", "strategy", "STR-09", "Race", "Stints, windows, DP / Monte Carlo / RL strategy engine"),
    Page("/risk", "risk", "Safety Car & DNF Intelligence", "risk", "RSK-10", "Race", "Neutralisation and retirement probabilities"),
    Page("/radio", "radio", "Radio Intelligence", "radio", "RAD-11", "Race", "Team-radio timeline, NLP and race context"),
    Page("/championship", "championship", "Championship Analytics", "championship", "CHP-12", "Season", "Title fights, form and season statistics"),
    Page("/engineer", "engineer", "Apex Race Engineer", "engineer", "ENG-13", "Intelligence", "Tool-grounded analytical assistant"),
    Page("/evaluation", "evaluation", "Model Evaluation", "evaluation", "EVL-14", "Intelligence", "Research questions, validation and metrics"),
    Page("/settings", "settings", "Settings", "settings", "SYS-00", "System", "Data mode, jobs, validation and LLM status"),
]
ALIASES = {"/historical": "/championship", "/predictor": "/race-intelligence", "/simulator": "/race-intelligence",
           "/overview": "/"}
NAV_GROUPS = ["Command", "Profiles", "Race", "Season", "Intelligence"]


def header() -> html.Div:
    return html.Div([
        html.Div([html.Div("A", className="brand-hex"),
                  html.Div([html.Div("APEX INTELLIGENCE", className="brand-name"),
                            html.Div("HOLOGRAPHIC F1 SYSTEM", className="brand-sub")])], className="brand"),
        html.Button(C.icon("collapse"), id="sb-toggle", className="icon-btn", title="Collapse / expand navigation"),
        html.Div([
            html.Div([html.Div("Season", className="gf-label"), C.dropdown("g-season", [], None, searchable=True)], className="gf season"),
            html.Div([html.Div("Grand Prix", className="gf-label"), C.dropdown("g-race", [], None, searchable=True)], className="gf race"),
            html.Div([html.Div("Session", className="gf-label"), C.dropdown("g-session", [{"label": "Race", "value": "R"}], "R")],
                     className="gf session"),
            html.Div(id="hdr-status", className="hdr-status"),
            html.Div([html.Div("Search", className="gf-label"),
                      C.dropdown("g-search", [], None, clearable=True, searchable=True, placeholder="Driver, team, circuit, page…")],
                     className="gf search"),
        ], className="gfilters"),
        html.Button(C.icon("reset"), id="g-reset", className="icon-btn", title="Reset filters and focus"),
        dcc.Link(html.Span(C.icon("settings")), href="/settings", className="icon-btn", title="Settings"),
    ], className="apex-header")


def sidebar() -> html.Div:
    items: list[Any] = []
    for group in NAV_GROUPS:
        items.append(html.Div(group, className="nav-section"))
        for p in [p for p in PAGES if p.group == group]:
            items.append(dcc.Link([C.icon(p.icon), html.Span(p.title, className="nav-label"),
                                   html.Span(p.code.split("-")[-1], className="nav-code")],
                                  href=p.path, id=f"nav-{p.module}", className="nav-item", title=p.title))
    items.append(html.Div([html.Span("Local-first · CPU · no paid APIs"), html.Br(), html.Span("Jolpica · OpenF1 · MultiViewer")],
                          className="sidebar-foot"))
    return html.Div(items, className="apex-sidebar")


def frame() -> html.Div:
    return html.Div([
        dcc.Location(id="url"),
        dcc.Store(id="apex-state", storage_type="session"),
        dcc.Store(id="sb-toggled", data=False, storage_type="local"),
        html.Div([header(), sidebar(), html.Div(html.Div(id="page-content", className="page"), className="apex-main")],
                 id="apex-shell", className="apex-shell"),
    ])
