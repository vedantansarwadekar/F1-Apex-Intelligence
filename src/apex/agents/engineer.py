"""Apex Race Engineer - question answering over data, models, simulators and documents.

Architecture (layers are kept distinct and reported in every answer):
1. Entity resolution            (apex.agents.entities)
2. Tool selection               - LLM native tool-calling (Ollama) or deterministic intent router
3. Structured retrieval / stats / ML predictions / simulation  (apex.agents.tools -> Python)
4. Document retrieval (RAG)     (search_documents tool)
5. LLM reasoning / explanation  (optional; numbers must come from step 3/4)
6. Grounding check              - every number in an LLM answer must appear in a tool output

Without Ollama the engineer still answers: the deterministic router runs the tools and the answer is
composed from their summaries (labelled "deterministic mode").
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from apex.agents import tools as T
from apex.agents.entities import Entities, describe, resolve
from apex.agents.llm import chat, ollama_status
from apex.data.catalog import DataCatalog

SYSTEM_PROMPT = """You are "Apex Race Engineer", an F1 data analyst inside the F1 Apex Intelligence platform.
Rules:
- Use the provided tools for ANY fact or number (results, lap times, probabilities, simulations).
- Never invent or estimate numbers yourself. Only repeat numbers that appear in tool outputs.
- If tools cannot answer, say what data or model is missing.
- Keep answers concise (<= 180 words), explain the reasoning, and end with a 'Sources:' line listing the
  citations given in tool outputs.
- Be explicit about uncertainty and modelling assumptions mentioned by the tools.
Dataset in use: {dataset_label}. Resolved entities from the question: {entities}."""


@dataclass
class Answer:
    question: str
    answer: str
    mode: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    entities: dict[str, Any] = field(default_factory=dict)
    grounding: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"question": self.question, "answer": self.answer, "mode": self.mode, "tool_calls": self.tool_calls,
                "sources": self.sources, "entities": self.entities, "grounding": self.grounding}


# ------------------------------------------------------------------ deterministic routing
def _default_race(cat: DataCatalog, ent: Entities, prefer_laps: bool = False) -> str | None:
    if ent.race_id:
        return ent.race_id
    ids = cat.lap_race_ids() if prefer_laps else list(cat.completed_races()["race_id"])
    if ent.seasons and ids:
        ids = [r for r in ids if r.startswith(str(ent.seasons[0]))] or ids
    return ids[-1] if ids else None


def route(question: str, cat: DataCatalog, ent: Entities) -> list[tuple[str, dict[str, Any]]]:
    q = question.lower()
    calls: list[tuple[str, dict[str, Any]]] = []
    codes = [c for c in ent.codes if c]
    rid_laps = _default_race(cat, ent, prefer_laps=True)
    rid = _default_race(cat, ent)
    if re.search(r"telemetry|corner|braking|apex|throttle|top speed|faster through|sector", q) and len(codes) >= 2:
        tel_sessions = cat.telemetry_sessions()
        race = ent.race_id or (tel_sessions[-1][0] if tel_sessions else rid_laps)
        calls.append(("telemetry_comparison", {"race_id": race, "session": ent.session if ent.session else "Q",
                                               "code_a": codes[0], "code_b": codes[1]}))
    if re.search(r"what (would|will|happens|if)|what-if|scenario", q) and re.search(r"safety car|\bsc\b|rain|wet", q):
        rain = re.search(r"rain(?:s|ing)? (?:from |on |at )?lap (\d+)", q)
        calls.append(("simulate_race", {"race_id": rid_laps or rid, "sc_lap": ent.lap if "safety" in q or " sc" in q else None,
                                        "rain_from": int(rain.group(1)) if rain else None}))
        if ent.lap and ("safety" in q or " sc" in q):
            calls.append(("pit_decision", {"race_id": rid_laps, "lap": ent.lap, "compound": ent.compound,
                                           "tyre_age": ent.tyre_age, "sc": True}))
    elif re.search(r"\bpit\b|stay out|\bbox\b", q) and ent.lap:
        calls.append(("pit_decision", {"race_id": rid_laps, "lap": ent.lap, "compound": ent.compound,
                                       "tyre_age": ent.tyre_age, "sc": bool(re.search(r"safety car|\bsc\b|vsc", q))}))
    if re.search(r"undercut|overcut", q):
        lap = ent.lap or 20
        calls.append(("undercut", {"race_id": rid_laps, "lap": lap, "gap_s": ent.gap_s or 1.5}))
        calls.append(("search_documents", {"query": "undercut overcut pit stop strategy"}))
    if re.search(r"strateg|one[- ]stop|two[- ]stop|pit window|when should .* pit", q) and not any(c[0] == "pit_decision" for c in calls):
        calls.append(("strategy_recommendation", {"race_id": rid_laps}))
    if re.search(r"lose time|lost time|losing time|why .* slow|stint|pace", q) and codes:
        calls.append(("stint_analysis", {"race_id": rid_laps, "driver_code": codes[0]}))
    if re.search(r"degradation|tyre wear|tire wear|deg\b", q) and not any(c[0] == "stint_analysis" for c in calls):
        calls.append(("tyre_degradation", {"race_id": rid_laps}))
    if re.search(r"\bwin\b|winner|predict|chance|favourite|favorite|podium|pole", q) and not calls:
        target = ent.race_id or (str(cat.next_race()["race_id"]) if cat.next_race() is not None else rid)
        calls.append(("race_prediction", {"race_id": target, "mode": "pre" if "pole" in q else "post"}))
    if re.search(r"\bdnf|retire|reliab", q):
        calls.append(("dnf_risk", {"race_id": rid}))
    if re.search(r"safety car|\bvsc\b|incident|red flag", q) and not any(c[0] in ("simulate_race", "pit_decision") for c in calls):
        calls.append(("safety_car_risk", {"race_id": rid_laps or rid}))
    if re.search(r"radio|message|said|complain", q):
        calls.append(("radio_analysis", {"race_id": rid_laps or rid, "driver_code": codes[0] if codes else None}))
    if re.search(r"compare|versus|\bvs\b|head[- ]to[- ]head|better than", q) and len(ent.drivers) >= 2 and \
            not any(c[0] == "telemetry_comparison" for c in calls):
        calls.append(("compare_drivers", {"a": ent.drivers[0], "b": ent.drivers[1],
                                          "season": ent.seasons[0] if ent.seasons else None}))
    if re.search(r"circuit|track layout|about the track", q) and ent.circuit_id:
        calls.append(("circuit_info", {"circuit_id": ent.circuit_id}))
    if re.search(r"report|summar|what happened|recap", q) and rid:
        calls.append(("race_report", {"race_id": rid}))
    if re.search(r"who won|result|finish(ed)?|classification", q) and rid and not calls:
        calls.append(("race_results", {"race_id": rid}))
    if not calls and ent.drivers and re.search(r"season|stats|statistics|how (did|has)|perform", q):
        calls.append(("driver_stats", {"driver_id": ent.drivers[0], "season": ent.seasons[0] if ent.seasons else None}))
    if (re.search(r"explain|what is|what's|how does|why", q) or not calls) and \
            not any(c[0] == "search_documents" for c in calls):
        calls.append(("search_documents", {"query": question}))
    seen, uniq = set(), []
    for name, args in calls:
        key = (name, json.dumps(args, sort_keys=True, default=str))
        if key not in seen:
            seen.add(key)
            uniq.append((name, args))
    return uniq[:4]


# ------------------------------------------------------------------ grounding
_NUM = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?%?")


def grounding_check(answer: str, tool_texts: list[str], question: str) -> dict[str, Any]:
    """Flag numbers in the answer that do not appear in tool outputs or the question (ignores 1-digit ints)."""
    corpus = " ".join(tool_texts) + " " + question
    corpus_nums = {n.rstrip("%") for n in _NUM.findall(corpus)}
    corpus_vals = []
    for n in corpus_nums:
        try:
            corpus_vals.append(float(n))
        except ValueError:
            pass
    unverified = []
    for n in _NUM.findall(answer):
        raw = n.rstrip("%")
        try:
            v = float(raw)
        except ValueError:
            continue
        if abs(v) < 10 and "." not in raw:
            continue  # small integers (ordinals, counts) are too ambiguous to check
        if raw in corpus_nums or any(abs(v - c) <= max(0.051, abs(c) * 0.005) for c in corpus_vals):
            continue
        unverified.append(n)
    return {"checked": True, "unverified_numbers": unverified, "grounded": not unverified}


# ------------------------------------------------------------------ engineer
class RaceEngineer:
    def __init__(self, cat: DataCatalog, use_llm: bool | None = None) -> None:
        self.cat = cat
        st = ollama_status()
        self.llm_ready = st["available"] and st["model_installed"] if use_llm is None else use_llm
        self.status = st

    def answer(self, question: str, history: list[dict[str, str]] | None = None) -> Answer:
        ent = resolve(question, self.cat)
        ents = describe(ent, self.cat)
        if self.llm_ready:
            try:
                return self._answer_llm(question, ent, ents, history or [])
            except Exception as exc:  # fall back but say so
                ans = self._answer_deterministic(question, ent, ents)
                ans.answer = f"(LLM unavailable: {type(exc).__name__}; deterministic answer)\n\n" + ans.answer
                return ans
        return self._answer_deterministic(question, ent, ents)

    def _answer_deterministic(self, question: str, ent: Entities, ents: dict[str, Any]) -> Answer:
        results = [T.call_tool(self.cat, name, args) for name, args in route(question, self.cat, ent)]
        ok = [r for r in results if r.ok]
        body = []
        for r in results:
            prefix = "" if r.ok else "⚠ "
            body.append(f"{prefix}**{r.tool.replace('_', ' ').title()}** - {r.summary}")
        if not ok:
            body.append("I could not answer this from the available data. Try naming a race (e.g. '2024 British GP'), "
                        "drivers (codes like VER, HAM) or a lap number.")
        sources = list(dict.fromkeys(s for r in results for s in r.sources))
        text = "\n\n".join(body) + ("\n\nSources: " + "; ".join(sources) if sources else "")
        return Answer(question, text, "deterministic", [r.as_dict() for r in results], sources, ents,
                      {"checked": False, "note": "All numbers are tool outputs (no LLM)."})

    def _answer_llm(self, question: str, ent: Entities, ents: dict[str, Any], history: list[dict[str, str]]) -> Answer:
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT.format(
            dataset_label=self.cat.label, entities=json.dumps(ents, default=str))}]
        messages += history[-6:]
        messages.append({"role": "user", "content": question})
        tools = T.ollama_tool_schemas()
        executed: list[T.ToolResult] = []
        for _ in range(4):
            msg = chat(messages, tools)
            calls = msg.get("tool_calls") or []
            if not calls:
                break
            messages.append(msg)
            for c in calls:
                fn = c.get("function", {})
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                res = T.call_tool(self.cat, fn.get("name", ""), args)
                executed.append(res)
                messages.append({"role": "tool", "content": res.summary[:3000]})
        else:
            msg = chat(messages)
        if not executed:
            # model answered without tools: run the deterministic router and ask it to explain those results
            executed = [T.call_tool(self.cat, n, a) for n, a in route(question, self.cat, ent)]
            context = "\n\n".join(f"[{r.tool}] {r.summary}" for r in executed)
            messages.append({"role": "user", "content": "Use ONLY these tool results to answer:\n" + context})
            msg = chat(messages)
        text = msg.get("content", "").strip()
        sources = list(dict.fromkeys(s for r in executed for s in r.sources))
        g = grounding_check(text, [r.summary for r in executed], question)
        if not g["grounded"]:
            text += ("\n\n⚠ Grounding check: these numbers were not found in tool outputs and may be unreliable: "
                     + ", ".join(g["unverified_numbers"]))
        return Answer(question, text, f"llm ({self.status.get('model')})", [r.as_dict() for r in executed], sources,
                      ents, g)
