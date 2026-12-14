"""Document collection for the RAG corpus.

Sources (each document records ``source_type``, ``source`` and a citation string):
* ``project_doc``   - repository documentation (methodology, model docs, limitations, data sources)
* ``knowledge``     - project-authored explanatory primers in ``docs/knowledge`` (concepts, no statistics)
* ``race_report``   - reports generated *from the warehouse* for every race (numbers come from the data)
* ``wikipedia``     - optional circuit summaries (CC BY-SA 4.0, attribution kept) in data/external/documents
* ``user``          - any .md / .txt / .pdf the user drops into ``data/external/documents``
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from apex.analytics.historical import race_summary
from apex.config import get_settings
from apex.data.catalog import DataCatalog
from apex.utils.paths import get_paths

PROJECT_DOCS = ["README.md", "RESEARCH_METHODOLOGY.md", "MODEL_DOCUMENTATION.md", "LIMITATIONS.md", "DATA_SOURCES.md",
                "ARCHITECTURE.md"]


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    source_type: str
    source: str
    citation: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def _title_of(text: str, fallback: str) -> str:
    m = re.search(r"^#\s+(.+)$", text, re.M)
    return m.group(1).strip() if m else fallback


def file_documents(include_external: bool = True) -> list[Document]:
    """Project docs + knowledge primers; ``include_external`` adds Wikipedia / user documents (real dataset only,
    so the fictional demo world never mixes with real circuit facts)."""
    root = get_settings().project_root
    docs: list[Document] = []
    for name in PROJECT_DOCS:
        p = root / name
        if p.exists():
            t = _read_text(p)
            docs.append(Document(f"project:{name}", _title_of(t, name), t, "project_doc", name, f"[{name}]"))
    kdir = root / "docs" / "knowledge"
    for p in sorted(kdir.glob("*.md")) if kdir.exists() else []:
        t = _read_text(p)
        rel = p.relative_to(root).as_posix()
        docs.append(Document(f"knowledge:{p.stem}", _title_of(t, p.stem), t, "knowledge", rel, f"[{rel}]"))
    udir = get_paths().external / "documents"
    for p in sorted(udir.rglob("*")) if udir.exists() and include_external else []:
        if p.suffix.lower() not in (".md", ".txt", ".pdf") or not p.is_file():
            continue
        t = _read_text(p)
        rel = p.relative_to(get_paths().root).as_posix()
        is_wiki = "wikipedia" in p.parts
        cite = f"[Wikipedia: {p.stem.replace('_', ' ')} (CC BY-SA 4.0)]" if is_wiki else f"[{rel}]"
        docs.append(Document(f"{'wiki' if is_wiki else 'user'}:{p.stem}", _title_of(t, p.stem), t,
                             "wikipedia" if is_wiki else "user", rel, cite))
    return docs


def race_report_text(cat: DataCatalog, race_id: str) -> str | None:
    res, q = cat.results(), cat.qualifying()
    s = race_summary(res, q, cat.pit_stops(), cat.race_events(), race_id, events_known=race_id in set(cat.lap_race_ids()))
    if not s:
        return None
    r = res[res["race_id"] == race_id].sort_values("position_order")
    lines = [f"# {s['season']} {s['race_name']} - race report",
             f"Round {s['round']} of the {s['season']} season, held on {pd.Timestamp(s['date']).date()} at "
             f"{r['circuit_id'].iloc[0]}. Data label: {cat.label}.", ""]
    lines.append(f"Winner: {s['winner']} ({s['winner_team']}) from grid position {s['winner_grid']}.")
    if s.get("pole"):
        lines.append(f"Pole position: {s['pole']} ({s['pole_time_s']:.3f} s best qualifying lap).")
    if s.get("fastest_lap_driver"):
        lines.append(f"Fastest lap: {s['fastest_lap_driver']} - {s['fastest_lap_s']:.3f} s on lap "
                     f"{int(s['fastest_lap_number']) if s['fastest_lap_number'] == s['fastest_lap_number'] else '?'}.")
    lines.append(f"Starters: {s['starters']}; retirements (DNF): {s['dnfs']}; pit stops recorded: {s['pit_stops']}.")
    if s["events_available"]:
        lines.append(f"Neutralisations from race control: {s['safety_cars']} Safety Car period(s), {s['vscs']} Virtual "
                     f"Safety Car period(s), {s['red_flags']} red flag(s).")
    lines += ["", "## Classification (top 10)"]
    for x in r.head(10).itertuples():
        lines.append(f"P{x.position_order}: {x.full_name} ({x.constructor_name}), grid {x.grid}, {x.points:g} points, {x.status}.")
    dnf = r[r["is_dnf"]]
    if not dnf.empty:
        lines += ["", "## Retirements"]
        for x in dnf.itertuples():
            lines.append(f"{x.full_name} ({x.constructor_name}) retired after {x.laps} laps - status '{x.status}'.")
    gains = r[(r["grid"] > 0) & r["position"].notna()].assign(g=lambda d: d["grid"] - d["position"]).sort_values("g", ascending=False)
    if not gains.empty:
        top = gains.iloc[0]
        lines.append("")
        lines.append(f"Biggest climber: {top['full_name']} gained {int(top['g'])} places (grid {top['grid']} to P{int(top['position'])}).")
    laps = cat.laps(race_id)
    if not laps.empty:
        st = laps.groupby("driver_code")["stint"].max()
        lines += ["", "## Strategy", f"Lap timing available for {laps['driver_code'].nunique()} drivers. "
                  f"Median number of stints: {st.median():.0f}."]
        comp = laps[laps["lap_number"] == 1]["compound"].value_counts()
        if not comp.empty:
            lines.append("Starting compounds: " + ", ".join(f"{k} x{v}" for k, v in comp.items()) + ".")
    return "\n".join(lines)


def race_report_documents(cat: DataCatalog) -> list[Document]:
    docs = []
    for rid in cat.completed_races()["race_id"]:
        t = race_report_text(cat, rid)
        if t:
            docs.append(Document(f"race:{rid}", _title_of(t, rid), t, "race_report", f"warehouse:{cat.dataset}:{rid}",
                                 f"[Race report {rid}, generated from {cat.dataset} data: Jolpica results"
                                 + (", OpenF1 timing]" if rid in set(cat.lap_race_ids()) else "]"),
                                 {"race_id": rid}))
    return docs


def chunk_document(doc: Document, size: int = 900, overlap: int = 150) -> list[dict[str, Any]]:
    """Heading-aware chunking: split on markdown headings, then window long sections with overlap."""
    sections, current, heading = [], [], doc.title
    for line in doc.text.splitlines():
        m = re.match(r"^(#{1,4})\s+(.+)$", line)
        if m and current:
            sections.append((heading, "\n".join(current).strip()))
            current = []
        if m:
            heading = m.group(2).strip()
        current.append(line)
    if current:
        sections.append((heading, "\n".join(current).strip()))
    chunks = []
    for heading, body in sections:
        if not body:
            continue
        start = 0
        while start < len(body):
            piece = body[start:start + size]
            chunks.append({"doc_id": doc.doc_id, "title": doc.title, "heading": heading, "text": piece,
                           "source_type": doc.source_type, "source": doc.source, "citation": doc.citation,
                           **{f"meta_{k}": v for k, v in doc.metadata.items()}})
            if start + size >= len(body):
                break
            start += size - overlap
    for i, c in enumerate(chunks):
        c["chunk_id"] = f"{doc.doc_id}#{i}"
    return chunks
