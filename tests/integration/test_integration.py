"""Integration: RAG index + retrieval, Race Engineer routing & grounding, dashboard pages, CLI."""

from __future__ import annotations

from typing import Any

import pytest

from apex.agents.engineer import RaceEngineer, grounding_check, route
from apex.agents.entities import resolve
from apex.rag.documents import Document, chunk_document


def test_chunking_keeps_headings() -> None:
    doc = Document("d", "T", "# T\nintro\n## Undercut\n" + "x " * 800 + "\n## Overcut\nshort", "knowledge", "s", "[s]")
    chunks = chunk_document(doc, size=500, overlap=100)
    assert {c["heading"] for c in chunks} >= {"Undercut", "Overcut"}
    assert all(len(c["text"]) <= 500 for c in chunks)


@pytest.fixture(scope="module")
def rag_index(synthetic: dict[str, Any]) -> dict[str, Any]:
    from apex.rag.index import build_index

    return build_index("synthetic")


def test_rag_build_and_retrieve(rag_index: dict[str, Any], synthetic: dict[str, Any]) -> None:
    from apex.rag.index import get_retriever

    assert rag_index["embedder"] in ("lsa", "sentence-transformers")
    assert rag_index["evaluation"]["questions"] > 5
    assert rag_index["evaluation"]["recall_at_5"] >= 0.6
    ret = get_retriever("synthetic")
    cat = synthetic["catalog"]
    race = cat.completed_races().iloc[0]
    hits = ret.search(f"Who won the {race['season']} {race['race_name']}?", k=5)
    assert f"race:{race['race_id']}" in set(hits["doc_id"])
    hits = ret.search("What is an undercut?", k=3)
    assert "knowledge:strategy_concepts" in set(hits["doc_id"])


def test_entity_resolution(synthetic: dict[str, Any]) -> None:
    cat = synthetic["catalog"]
    r = cat.completed_races().iloc[-1]
    circuit = str(r["circuit_name"]).split()[0]
    code = cat.results()[cat.results()["race_id"] == r["race_id"]]["driver_code"].iloc[0]
    ent = resolve(f"Why did {code} lose time on lap 12 at {circuit} {r['season']} on 15-lap-old mediums?", cat)
    assert ent.codes and ent.codes[0] == code
    assert ent.race_id is not None and ent.lap == 12 and ent.compound == "MEDIUM" and ent.tyre_age == 15


def test_router_selects_tools(synthetic: dict[str, Any]) -> None:
    cat = synthetic["catalog"]
    def tools(q: str) -> list[str]:
        return [n for n, _ in route(q, cat, resolve(q, cat))]
    assert "simulate_race" in tools("What would happen if a Safety Car appeared on lap 30?")
    assert "pit_decision" in tools("Should we pit now on lap 20?")
    assert "undercut" in tools("Explain the undercut")
    assert "race_prediction" in tools("Who is likely to win the next race?")
    assert tools("Tell me something")[-1] == "search_documents"


def test_engineer_deterministic_answers(synthetic: dict[str, Any], rag_index: dict[str, Any]) -> None:
    eng = RaceEngineer(synthetic["catalog"], use_llm=False)
    a = eng.answer("Should the driver pit now on lap 20 on 15-lap-old mediums?")
    assert a.mode == "deterministic" and a.tool_calls and a.tool_calls[0]["tool"] == "pit_decision"
    assert a.sources
    b = eng.answer("What is an undercut?")
    assert any(t["tool"] == "search_documents" and t["ok"] for t in b.tool_calls)


def test_grounding_check_flags_invented_numbers() -> None:
    tools = ["Winner probability 46.9%, expected P4.1, pit loss 22.4 s"]
    assert grounding_check("He has a 46.9% chance and loses 22.4 s.", tools, "q")["grounded"]
    g = grounding_check("He has a 63.2% chance.", tools, "q")
    assert not g["grounded"] and "63.2%" in g["unverified_numbers"]


def test_dashboard_pages_render(synthetic: dict[str, Any]) -> None:
    from apex.dashboard.app import PAGES, _render, create_app

    app = create_app()
    assert app.layout is not None
    cat = synthetic["catalog"]
    rid = cat.completed_races()["race_id"].iloc[-1]
    states = [{}, {"season": int(rid[:4]), "race_id": rid, "session": "R"},
              {"season": int(rid[:4]), "race_id": rid, "focus": "driver", "driver_id": cat.results()["driver_id"].iloc[-1]}]
    for p in PAGES:
        for st in states:
            out = _render(p, st)  # must not raise
            assert out and out[1] is not None


def _ids(node: Any, out: set[str]) -> set[str]:
    if isinstance(node, (list, tuple)):
        for n in node:
            _ids(n, out)
        return out
    if hasattr(node, "to_plotly_json"):
        i = getattr(node, "id", None)
        if isinstance(i, str):
            out.add(i)
        _ids(getattr(node, "children", None), out)
    return out


def test_shell_callback_outputs_exist(synthetic: dict[str, Any]) -> None:
    """Every static-id output of the shell callbacks (router, slicers, theme) must exist in the frame layout -
    a missing id makes Dash reject the whole callback in the browser (e.g. a nav item that is not rendered)."""
    from apex.dashboard.app import create_app
    from apex.dashboard.shell import frame

    app = create_app()
    ids = _ids(frame(), set())
    shell_inputs = {"url", "g-season", "g-race", "g-session", "g-reset", "g-search", "apex-state", "sb-toggle"}
    for key, cb in app.callback_map.items():
        ins = {i["id"] for i in cb["inputs"] if isinstance(i["id"], str)}
        if not ins or not ins <= shell_inputs:
            continue
        outs = [o.split(".")[0] for o in key.lstrip(".").split("...") if o and not o.startswith("{")]
        page_outs = {"page-content"}
        for o in outs:
            if o in ids or o in page_outs:
                continue
            # outputs into page components are allowed only for pattern ids or page-level selectors
            assert not o.startswith(("nav-", "g-", "hdr-", "apex-")), f"shell callback writes to missing component {o}"


def test_dashboard_callbacks(synthetic: dict[str, Any]) -> None:
    from apex.dashboard.pages import (
        championship,
        circuits,
        command,
        constructors,
        drivers,
        simulator,
        strategy,
        telemetry,
        weekend,
    )

    cat = synthetic["catalog"]
    rid = cat.completed_races()["race_id"].iloc[-1]
    season = int(rid[:4])
    res = cat.results()
    drv, con = res["driver_id"].iloc[-1], res["constructor_id"].iloc[-1]
    cid = cat.races().set_index("race_id").loc[rid, "circuit_id"]
    body = weekend.body(rid, "R")
    assert len(body) >= 3  # title, KPI strip, podium...
    assert len(command.render(season, rid, None, None)) > 0
    assert len(drivers.render(drv, season)) == 13
    assert len(constructors.render(con, season)) == 11
    assert len(circuits.render(cid)) == 10
    figs = championship.pits_tab(season)
    assert len(figs) == 3
    assert len(championship.drivers_title(season, drv)) == 7
    lap_rid = cat.lap_race_ids()[-1]
    res = strategy.run(None, lap_rid, 200, 1, None, None, None)
    assert len(res) == 8
    sim = simulator.run(None, lap_rid, "recent_form", 300, 1, 20, None, None, [])
    assert sim[0]  # KPIs
    trid, s = cat.telemetry_sessions()[0]
    opts = telemetry.session_changed(f"{trid}|{s}")
    assert opts[1] and opts[3]


def test_cli_parser_and_status(synthetic: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    from apex.cli import build_parser, main

    p = build_parser()
    assert p.parse_args(["train", "race", "--dataset", "synthetic"]).target == "race"
    assert main(["status"]) == 0
    assert '"active_dataset": "synthetic"' in capsys.readouterr().out
