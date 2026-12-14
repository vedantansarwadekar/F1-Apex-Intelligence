"""Write docs/MODEL_RESULTS.md from the trained model cards (no hand-typed numbers).

Usage: python scripts/export_model_report.py [--dataset real|synthetic]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from apex.models.common import load_cards


def _fmt(v: object) -> str:
    if isinstance(v, float):
        return f"{v:.4f}"
    return "" if v is None else str(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="real", choices=["real", "synthetic"])
    args = ap.parse_args()
    cards = load_cards(args.dataset)
    out = [f"# Model results ({args.dataset} dataset)", "",
           "Generated from model cards by `scripts/export_model_report.py`. All metrics are out-of-sample under "
           "time-ordered validation.", ""]
    if not cards:
        out.append("No trained models for this dataset.")
    for c in sorted(cards, key=lambda x: (x["group"], x["name"])):
        out += [f"## {c['title']}  (`{c['group']}/{c['name']}`)", "",
                f"*Research question:* {c['research_question']}  ", f"*Target:* {c['target']}  ",
                f"*Architecture:* {c['architecture']}  ", f"*Baseline:* {c['baseline']}  ",
                f"*Validation:* {c['validation']}  ", f"*Data:* {c.get('data_summary')}  ", f"*Trained:* {c['trained_at']}", ""]
        m = c.get("metrics", {})
        table = m.get("pooled") or m.get("comparison")
        if isinstance(table, list) and table:
            df = pd.DataFrame(table)
            df = df[[k for k in df.columns if not isinstance(df[k].iloc[0], (dict, list))]]
            out.append("| " + " | ".join(df.columns) + " |")
            out.append("|" + "---|" * len(df.columns))
            for _, r in df.iterrows():
                out.append("| " + " | ".join(_fmt(v) for v in r.to_numpy()) + " |")
            out.append("")
        else:
            flat = {k: v for k, v in m.items() if not isinstance(v, (list, dict))}
            nested = {k: v for k, v in m.items() if isinstance(v, dict)}
            for k, v in {**flat, **nested}.items():
                out.append(f"* **{k}**: `{str(v)[:600]}`")
            out.append("")
        if c.get("limitations"):
            out += ["Limitations:"] + [f"* {x}" for x in c["limitations"]] + [""]
    path = Path(__file__).resolve().parents[1] / "docs" / "MODEL_RESULTS.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {path} ({len(cards)} model cards)")


if __name__ == "__main__":
    main()
