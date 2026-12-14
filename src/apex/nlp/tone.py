"""Communication-tone estimation for radio transcripts.

Tone categories: calm, frustrated, concerned, urgent, confident. These are *imperfect language-derived
signals* computed from transparent lexical cues (word lists, punctuation, repetition) - not measurements of
a driver's emotional or psychological state. ASR errors and missing prosody (we only see text) limit them.
"""

from __future__ import annotations

import re
from typing import Any

TONE_CUES: dict[str, list[str]] = {
    "frustrated": [r"\bwhat (are you|the|is he) doing\b", r"\bunbelievable\b", r"\bridiculous\b", r"\bseriously\b",
                   r"\bcome on\b", r"\bidiot\b", r"\bstupid\b", r"\bf\*+|\bfuck|\bshit|\bdamn\b", r"\bjoke\b",
                   r"\bwhy\b", r"\bnot again\b", r"\bterrible\b", r"\bdisaster\b"],
    "concerned": [r"\bworried\b", r"\bproblem\b", r"\bissue\b", r"\bsomething('s| is) wrong\b", r"\bstrange\b",
                  r"\bnot sure\b", r"\bcareful\b", r"\bdamage\b", r"\bvibration\b", r"\bgone\b", r"\bno grip\b",
                  r"\bcan'?t\b", r"\blosing\b"],
    "urgent": [r"\bnow\b", r"\bbox,? box\b", r"\bimmediately\b", r"\bquick(ly)?\b", r"\bhurry\b", r"\bstop the car\b",
               r"\bthis lap\b", r"\bpush,? push\b", r"\bgo,? go\b", r"\bstay out,? stay out\b"],
    "confident": [r"\bgood job\b", r"\bwell done\b", r"\bgreat\b", r"\bmega\b", r"\blovely\b", r"\bbrilliant\b",
                  r"\bfastest\b", r"\bpurple\b", r"\bperfect\b", r"\bfeels good\b", r"\bunder control\b",
                  r"\bwe('ve| have) got (this|it)\b", r"\bget in\b", r"\byes+\b"],
}
_COMPILED = {k: [re.compile(p, re.I) for p in v] for k, v in TONE_CUES.items()}


def tone_scores(text: str | None) -> dict[str, Any]:
    t = text or ""
    scores = {k: sum(1 for p in pats if p.search(t)) for k, pats in _COMPILED.items()}
    exclam = t.count("!")
    words = re.findall(r"[a-z']+", t.lower())
    repeated = len(words) - len(set(words)) if len(words) > 3 else 0
    scores["urgent"] += 0.5 * exclam + (0.5 if repeated >= 2 else 0)
    scores["frustrated"] += 0.3 * exclam if scores["frustrated"] else 0
    best = max(scores, key=scores.get)  # type: ignore[arg-type]
    tone = best if scores[best] > 0 else "calm"
    cues = [p.pattern for k in _COMPILED for p in _COMPILED[k] if p.search(t)]
    return {"tone": tone, **{f"score_{k}": float(v) for k, v in scores.items()}, "cues": cues[:6]}
