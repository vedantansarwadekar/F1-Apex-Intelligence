"""Radio-message taxonomy and weak-supervision labelling functions.

No labelled F1 radio corpus is publicly available, so real transcripts receive *weak* (silver) labels from
transparent keyword/regex labelling functions. Classifiers trained on silver labels are evaluated on a
separate hand-annotated gold set when one exists (``data/external/radio_gold_labels.csv``), never only on
agreement with the labelling functions themselves.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

CATEGORIES = ["tyre_degradation", "mechanical", "strategy", "pit_instruction", "traffic", "performance",
              "driver_concern", "safety", "other"]
CATEGORY_LABELS = {
    "tyre_degradation": "Tyre degradation", "mechanical": "Mechanical issue", "strategy": "Strategy",
    "pit_instruction": "Pit-stop instruction", "traffic": "Traffic", "performance": "Performance",
    "driver_concern": "Driver concern", "safety": "Safety concern", "other": "Other",
}


@dataclass(frozen=True)
class LabelingFunction:
    name: str
    category: str
    pattern: re.Pattern[str]


def _lf(name: str, category: str, regex: str) -> LabelingFunction:
    return LabelingFunction(name, category, re.compile(regex, re.I))


# Order = priority when several functions fire (more specific first).
LABELING_FUNCTIONS = [
    _lf("box_now", "pit_instruction", r"\bbox(,|\s)+box\b|\bbox (this|now|for|confirm)|\bpit (now|confirm|this lap)|\bstay out\b|\bbox\b.*\blap\b"),
    _lf("safety_terms", "safety", r"\b(debris|yellow|red flag|safety car|virtual safety|vsc|crash(ed)?|stopped on track|careful|marshal|fire)\b"),
    _lf("mech_terms", "mechanical", r"\b(power|engine|gearbox|gear ?box|hydraulic|brake(s)? (feel|problem|issue|failure)|battery|ers|mgu|vibration|overheat|temperatures?|something('s| is) wrong|lost drive|no drive|throttle|shifting|downshift|upshift|clutch|steering)\b"),
    _lf("tyre_terms", "tyre_degradation", r"\b(tyres?|tires?|rears?|fronts?|grain(ing)?|blister(ing)?|deg(radation)?|graining|no grip|grip|sliding|cliff|wear|worn|falling off|dropping off|gone)\b"),
    _lf("strategy_terms", "strategy", r"\b(plan [a-z]|strategy|undercut|overcut|one[- ]stop|two[- ]stop|target lap|window|we('re| are) (switching|going)|option|prime|extend|pit window|delta)\b"),
    _lf("traffic_terms", "traffic", r"\b(traffic|blue flags?|holding (me )?up|dirty air|backmarker|lapped car|stuck behind|in the way|let (him|me) (by|through))\b"),
    _lf("performance_terms", "performance", r"\b(purple|fastest lap|personal best|good job|great job|well done|pace is good|push(ing)?|gap (is|to)|p\d+\b|position|keep it up|mega|lovely|brilliant|fantastic|nice one)\b"),
    _lf("concern_terms", "driver_concern", r"\b(can'?t see|drink|seat|belt|mirror|visor|hurts?|pain|uncomfortable|why|what('s| is) going on|are you sure|unbelievable|ridiculous|come on)\b"),
    _lf("ack_terms", "other", r"^\s*(copy|copied|understood|ok(ay)?|yes|yeah|no|roger|thanks?( you)?|radio check)[\s\.,!]*$"),
]


def apply_labeling_functions(texts: pd.Series) -> pd.DataFrame:
    """Return a matrix of LF votes (1 if the function fires) plus the priority-resolved weak label."""
    texts = texts.fillna("").astype(str)
    votes = pd.DataFrame({lf.name: texts.map(lambda t, p=lf.pattern: bool(p.search(t))) for lf in LABELING_FUNCTIONS})
    labels = []
    for _, row in votes.iterrows():
        cat = next((lf.category for lf in LABELING_FUNCTIONS if row[lf.name]), None)
        labels.append(cat)
    votes["weak_label"] = labels
    votes["n_votes"] = votes[[lf.name for lf in LABELING_FUNCTIONS]].sum(axis=1)
    return votes


def lf_summary(votes: pd.DataFrame) -> pd.DataFrame:
    """Coverage / overlap statistics per labelling function (Snorkel-style diagnostics)."""
    names = [lf.name for lf in LABELING_FUNCTIONS]
    rows = []
    for lf in LABELING_FUNCTIONS:
        fired = votes[lf.name]
        rows.append({"labeling_function": lf.name, "category": lf.category, "coverage": float(fired.mean()),
                     "overlap": float((fired & (votes[names].sum(axis=1) > 1)).mean())})
    return pd.DataFrame(rows)


def normalise_text(t: str | None) -> str:
    if not t:
        return ""
    t = t.strip().lower()
    t = re.sub(r"\s+", " ", t)
    return t
