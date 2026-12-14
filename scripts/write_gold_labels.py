"""Write the hand-annotated radio gold set (data/external/radio_gold_labels.csv).

Annotation: 150 stratified real transcripts (scripts/sample_radio_for_gold.py, seed 7) labelled once by the
development agent (Claude, AI) reading only the transcript text - the rule-based weak labels were not shown.
Single annotator, no inter-annotator agreement: treat gold-set metrics as indicative. Conventions:
car-setting instructions (modes, switches, brake balance) and acknowledgements -> other; gap/position
updates -> performance; handling complaints -> driver_concern; comments on a rival's tyres -> tyre_degradation.
"""

from __future__ import annotations

import pandas as pd

from apex.utils.paths import get_paths

T, M, S, P, TR, PF, DC, SF, O = (  # noqa: E741 - compact label aliases
    "tyre_degradation", "mechanical", "strategy", "pit_instruction", "traffic",
    "performance", "driver_concern", "safety", "other")
LABELS = [
    O, S, TR, S, S, S, PF, TR, O, PF,          # 0-9
    S, P, O, T, O, SF, T, S, PF, O,            # 10-19
    S, O, O, O, O, PF, TR, S, T, O,            # 20-29
    O, S, O, O, SF, P, TR, DC, O, T,           # 30-39
    O, SF, O, PF, TR, PF, O, O, T, M,          # 40-49
    O, M, O, O, T, S, P, O, S, O,              # 50-59
    O, S, T, T, S, M, O, M, PF, DC,            # 60-69
    PF, S, O, PF, PF, O, PF, O, PF, DC,        # 70-79
    O, T, PF, O, O, S, P, O, M, S,             # 80-89
    TR, M, TR, DC, PF, T, T, DC, SF, S,        # 90-99
    O, T, O, M, O, O, O, O, S, T,              # 100-109
    O, O, S, O, PF, DC, O, S, O, O,            # 110-119
    S, O, P, O, T, O, PF, M, PF, SF,           # 120-129
    DC, T, DC, PF, O, O, O, T, S, DC,          # 130-139
    O, PF, S, PF, M, S, TR, T, SF, M,          # 140-149
]


def main() -> None:
    cand = pd.read_csv(get_paths().external / "radio_gold_candidates.csv")
    if len(cand) != len(LABELS):
        raise SystemExit(f"candidate file has {len(cand)} rows, labels {len(LABELS)}")
    out = pd.DataFrame({"recording_url": cand["recording_url"], "label": LABELS,
                        "annotator": "claude-dev-agent (single annotator, transcript text only)",
                        "notes": "see scripts/write_gold_labels.py for conventions"})
    path = get_paths().external / "radio_gold_labels.csv"
    out.to_csv(path, index=False)
    print(f"wrote {len(out)} gold labels to {path}; distribution: {out['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
