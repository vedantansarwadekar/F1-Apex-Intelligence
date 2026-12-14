"""Entity resolution for natural-language questions: seasons, drivers, races/circuits, laps, compounds."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from apex.data.catalog import DataCatalog

STOP = {"the", "and", "for", "with", "what", "why", "who", "how", "lap", "laps", "race", "grand", "prix", "gp",
        "did", "does", "was", "is", "are", "at", "in", "on", "of", "to", "a", "an", "vs", "versus", "compare",
        "should", "pit", "now", "stay", "out", "car", "safety", "tyre", "tire", "time", "second", "stint"}


@dataclass
class Entities:
    seasons: list[int] = field(default_factory=list)
    drivers: list[str] = field(default_factory=list)       # driver_id
    codes: list[str] = field(default_factory=list)         # 3-letter codes aligned with drivers
    race_id: str | None = None
    circuit_id: str | None = None
    lap: int | None = None
    compound: str | None = None
    tyre_age: int | None = None
    gap_s: float | None = None
    session: str = "R"
    wants_next_race: bool = False


def resolve(question: str, cat: DataCatalog) -> Entities:
    q = question.strip()
    ql = q.lower()
    ent = Entities()
    ent.seasons = [int(x) for x in re.findall(r"\b(19[5-9]\d|20\d\d)\b", q)]
    m = re.search(r"\blap\s*(\d{1,3})\b", ql)
    ent.lap = int(m.group(1)) if m else None
    m = re.search(r"\b(\d{1,2})[- ]lap[- ]old\b|\btyre age\s*(\d{1,2})|\b(\d{1,2}) laps? old\b", ql)
    if m:
        ent.tyre_age = int(next(g for g in m.groups() if g))
    m = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:s|sec|seconds)\b", ql)
    ent.gap_s = float(m.group(1)) if m else None
    for c in ("soft", "medium", "hard", "intermediate"):
        if re.search(rf"\b{c}s?\b", ql):
            ent.compound = c.upper()
            break
    if re.search(r"\bqualifying|\bquali\b|\bpole lap\b", ql):
        ent.session = "Q"
    ent.wants_next_race = bool(re.search(r"\bnext (race|grand prix|gp)\b|\bupcoming\b", ql))

    # ---------------- drivers
    drivers = cat.drivers()
    res = cat.results()
    if not drivers.empty:
        recent = set(res.sort_values("date").tail(2000)["driver_id"]) if not res.empty else set(drivers["driver_id"])
        found: list[tuple[int, str]] = []
        tokens = re.findall(r"[A-Za-zÀ-ÿ'-]+", q)
        for d in drivers.itertuples():
            fam = str(d.family_name or "").lower()
            code = str(d.code or "")
            pos = -1
            if fam and len(fam) > 2 and re.search(rf"\b{re.escape(fam)}\b", ql):
                pos = ql.find(fam)
            elif code and len(code) == 3 and re.search(rf"\b{re.escape(code)}\b", q):
                pos = q.find(code)
            elif d.full_name and str(d.full_name).lower() in ql:
                pos = ql.find(str(d.full_name).lower())
            if pos >= 0:
                found.append((pos, d.driver_id))
        if not found:
            try:
                from rapidfuzz import fuzz, process

                fams = {str(r.family_name).lower(): r.driver_id for r in drivers.itertuples() if r.driver_id in recent}
                for t in tokens:
                    if len(t) < 4 or t.lower() in STOP:
                        continue
                    hit = process.extractOne(t.lower(), list(fams), scorer=fuzz.ratio)
                    if hit and hit[1] >= 88:
                        found.append((ql.find(t.lower()), fams[hit[0]]))
            except ImportError:
                pass
        # prefer recently active drivers when ambiguous (e.g. family name shared across eras)
        found.sort(key=lambda x: (x[0], x[1] not in recent))
        seen = []
        for _, did in found:
            if did not in seen:
                seen.append(did)
        code_of = dict(zip(drivers["driver_id"], drivers["code"], strict=False))
        ent.drivers = seen[:2]
        ent.codes = [str(code_of.get(d) or "") for d in ent.drivers]

    # ---------------- races / circuits
    races = cat.races()
    if not races.empty:
        best_score, best_circuit = 0, None
        for r in races.drop_duplicates("circuit_id").itertuples():
            names = [str(r.race_name).lower().replace(" grand prix", ""), str(r.circuit_name or "").lower(),
                     str(r.locality or "").lower(), str(r.country or "").lower(), str(r.circuit_id).replace("_", " ")]
            score = 0
            for n in names:
                if n and len(n) > 3 and re.search(rf"\b{re.escape(n)}\b", ql):
                    score = max(score, len(n))
            if score > best_score:
                best_score, best_circuit = score, r.circuit_id
        if best_circuit:
            ent.circuit_id = best_circuit
            cand = races[races["circuit_id"] == best_circuit]
            if ent.seasons:
                cand = cand[cand["season"].isin(ent.seasons)]
            done = cand[cand["has_results"].fillna(False).astype(bool)]
            pick = done if not done.empty else cand
            if not pick.empty:
                ent.race_id = str(pick.sort_values("date").iloc[-1]["race_id"])
        if ent.race_id is None and re.search(r"\b(last|latest|most recent|previous) (race|grand prix|gp)\b", ql):
            done = cat.completed_races()
            if not done.empty:
                ent.race_id = str(done.sort_values("date").iloc[-1]["race_id"])
        m = re.search(r"\b(\d{4})[_ ]r?(\d{1,2})\b", ql)
        if ent.race_id is None and m:
            rid = f"{int(m.group(1))}_{int(m.group(2)):02d}"
            if (races["race_id"] == rid).any():
                ent.race_id = rid
        if ent.wants_next_race:
            nxt = cat.next_race()
            if nxt is not None:
                ent.race_id = str(nxt["race_id"])
    return ent


def describe(ent: Entities, cat: DataCatalog) -> dict[str, object]:
    races = cat.races()
    label = None
    if ent.race_id:
        hit = races[races["race_id"] == ent.race_id]
        label = f"{int(hit.iloc[0]['season'])} {hit.iloc[0]['race_name']}" if not hit.empty else ent.race_id
    drivers = cat.drivers().set_index("driver_id")["full_name"] if not cat.drivers().empty else pd.Series(dtype=str)
    return {"race": label, "race_id": ent.race_id, "drivers": [drivers.get(d, d) for d in ent.drivers],
            "codes": ent.codes, "seasons": ent.seasons, "lap": ent.lap, "compound": ent.compound,
            "tyre_age": ent.tyre_age, "session": ent.session}
