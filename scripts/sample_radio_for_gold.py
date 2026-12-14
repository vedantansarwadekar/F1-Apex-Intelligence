"""Draw a stratified sample of real radio transcripts for manual gold-label annotation.

Writes data/external/radio_gold_candidates.csv (recording_url, race_id, driver_code, transcript, weak_label).
Annotate a `label` column with one of apex.nlp.labeling.CATEGORIES and save as
data/external/radio_gold_labels.csv (columns: recording_url, label, annotator, notes).
"""

from __future__ import annotations

import argparse

import pandas as pd

from apex.data.catalog import get_catalog
from apex.models.radio_nlp.trainer import radio_frame
from apex.utils.paths import get_paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    df = radio_frame(get_catalog("real"))
    if df.empty:
        raise SystemExit("no transcribed radio")
    df["weak_label"] = df["weak_label"].fillna("none")
    per = max(1, args.n // df["weak_label"].nunique())
    parts = [g.sample(min(len(g), per), random_state=args.seed) for _, g in df.groupby("weak_label")]
    sample = pd.concat(parts)
    if len(sample) < args.n:
        rest = df.drop(sample.index)
        sample = pd.concat([sample, rest.sample(min(len(rest), args.n - len(sample)), random_state=args.seed)])
    sample = sample.sample(frac=1, random_state=args.seed)  # shuffle so the annotator does not see rule groups
    out = get_paths().external / "radio_gold_candidates.csv"
    sample[["recording_url", "race_id", "driver_code", "transcript", "weak_label"]].to_csv(out, index=False)
    print(f"wrote {len(sample)} rows to {out}")


if __name__ == "__main__":
    main()
