"""Model Evaluation - research question, data, features, validation, metrics and limitations per model."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from dash import Input, Output, callback, dcc, html

from apex.dashboard import components as C
from apex.dashboard import data as D
from apex.data.storage import MetadataStore
from apex.models.common import load_cards
from apex.utils.paths import get_paths

EXPECTED = [  # (group, name, title, command) - shown as "unavailable" until trained
    ("race_prediction", "win_pre", "Race winner (pre-qualifying)", "python -m apex train race"),
    ("race_prediction", "win_post", "Race winner (post-qualifying)", "python -m apex train race"),
    ("race_prediction", "podium_post", "Podium (post-qualifying)", "python -m apex train race"),
    ("race_prediction", "position_post", "Finishing position (post-qualifying)", "python -m apex train race"),
    ("race_prediction", "pole_pre", "Pole position", "python -m apex train race"),
    ("race_prediction", "quali_gap_pre", "Qualifying lap-time gap", "python -m apex train race"),
    ("race_prediction", "dnf_post", "Driver DNF (race-level)", "python -m apex train race"),
    ("lap_time", "next_lap", "Lap-time forecasting", "python -m apex train laptime"),
    ("safety_car", "y_any_base", "SC/VSC within 5 laps", "python -m apex train risk"),
    ("dnf", "cox_any", "DNF survival (Cox)", "python -m apex train risk"),
    ("radio_nlp", "classifier", "Team-radio classifier", "python -m apex train radio"),
    ("strategy", "rl_ppo", "RL pit-strategy agent", "python -m apex train rl"),
]


def _key_metric(card: dict[str, Any]) -> tuple[str, str]:
    m = card.get("metrics", {})
    b, base = m.get("best", {}) or {}, m.get("baseline", {}) or {}
    g = card["group"]
    if g == "race_prediction":
        if "top1_accuracy" in b:
            return f"top-1 {b['top1_accuracy']:.0%} · logloss {b.get('log_loss', float('nan')):.3f}", \
                f"top-1 {base.get('top1_accuracy', float('nan')):.0%} · logloss {base.get('log_loss', float('nan')):.3f}"
        if "mae" in b:
            return f"MAE {b['mae']:.3f}", f"MAE {base.get('mae', float('nan')):.3f}"
        return f"ROC-AUC {b.get('roc_auc', float('nan')):.3f} · Brier skill {b.get('brier_skill', float('nan')):+.3f}", \
            f"ROC-AUC {base.get('roc_auc', float('nan')):.3f}"
    if g == "lap_time":
        comp = {r["model"]: r for r in m.get("comparison", [])}
        return f"test MAE {b.get('test_mae', float('nan')):.3f} s", f"naive {comp.get('naive_last_lap', {}).get('test_mae', float('nan')):.3f} s"
    if g == "safety_car":
        return f"PR-AUC {b.get('pr_auc', float('nan')):.3f} · event recall {b.get('event_recall', float('nan')):.0%}", \
            f"prevalence {b.get('base_rate', float('nan')):.3f} · base-rate PR-AUC {base.get('pr_auc', float('nan')):.3f}"
    if g == "dnf":
        return f"c-index {m.get('any_dnf', {}).get('c_index_test', float('nan')):.3f}", "random 0.500"
    if g == "radio_nlp":
        gs = m.get("gold_set")
        if gs:
            best = max((v["macro_f1"] for k, v in gs.items() if isinstance(v, dict) and k != "labeling_functions"), default=float("nan"))
            return f"gold macro-F1 {best:.3f}", f"rules {gs.get('labeling_functions', {}).get('macro_f1', float('nan')):.3f}"
        r = m.get("tfidf_logreg", {}).get("test_vs_labels", {})
        return f"macro-F1 vs labels {r.get('macro_f1', float('nan')):.3f}", m.get("label_source", "")
    if g == "strategy":
        rg = m.get("mean_regret_vs_dp_s", {})
        return f"RL regret {rg.get('rl_ppo', float('nan')):+.1f} s", f"rule-based {rg.get('rule_based', float('nan')):+.1f} s"
    return "", ""


def layout() -> Any:
    c = D.cat()
    cards = load_cards(c.dataset)
    by_key = {(x["group"], x["name"]): x for x in cards}
    rows = []
    for g, n, title, cmd in EXPECTED:
        card = by_key.get((g, n))
        if card:
            km, ref = _key_metric(card)
            rows.append({"model": title, "status": "trained", "selected": card["metrics"].get("best", {}).get("model", "")
                         if isinstance(card["metrics"].get("best"), dict) else "", "out_of_sample": km, "reference": ref,
                         "trained_at": card["trained_at"][:16]})
        else:
            rows.append({"model": title, "status": "unavailable", "selected": "", "out_of_sample": "—",
                         "reference": f"train: {cmd}", "trained_at": ""})
    options = [{"label": f"{x['title']}  [{x['group']}/{x['name']}]", "value": f"{x['group']}|{x['name']}"} for x in
               sorted(cards, key=lambda x: (x["group"], x["name"]))]
    return html.Div([
        C.note(html.B(f"{c.label}: "), "all metrics are out-of-sample under time-ordered validation. Untrained models are "
               "labelled 'unavailable' - no numbers are shown for them.", kind="warn" if c.is_synthetic else "note"),
        C.card("Model registry", C.table(pd.DataFrame(rows), page_size=20, sort=False)),
        html.Div([C.field("Model card", C.dropdown("ev-card", options, options[0]["value"] if options else None), "wide")],
                 className="filters"),
        html.Div(id="ev-detail"),
        C.card("Experiment runs (SQLite tracker)", C.loading(html.Div(id="ev-runs"))),
    ])


@callback(Output("ev-detail", "children"), Output("ev-runs", "children"), Input("ev-card", "value"))
def detail(key: str | None) -> Any:
    c = D.cat()
    runs = MetadataStore(get_paths().metadata_db).runs(dataset=c.dataset)
    rdf = pd.DataFrame([{"run_id": r["run_id"], "model": r["model_name"], "started": r["started_at"][:16],
                         "finished": (r["finished_at"] or "")[:16], "notes": r.get("notes") or "",
                         "metrics": json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                for k, v in list(r["metrics"].items())[:5]}, default=str)[:160]}
                        for r in runs[:60]])
    runs_tbl = C.table(rdf, page_size=10) if not rdf.empty else C.empty_state("No runs", "Train a model to log runs.")
    if not key:
        return C.empty_state("No trained models", "Train models from the CLI or the Settings page.", "python -m apex train all"), runs_tbl
    g, n = key.split("|")
    card = next((x for x in load_cards(c.dataset) if x["group"] == g and x["name"] == n), None)
    if not card:
        return C.empty_state("Card not found", key), runs_tbl
    feats = card.get("features", [])
    desc = card.get("extra", {}).get("feature_descriptions", {})
    m = card.get("metrics", {})
    metric_blocks: list[Any] = []
    for k in ("pooled", "comparison"):
        if isinstance(m.get(k), list) and m[k]:
            df = pd.DataFrame(m[k])
            df = df[[col for col in df.columns if col not in ("report", "threshold") and not isinstance(df[col].iloc[0], (dict, list))]]
            metric_blocks.append(C.table(df.round(4), page_size=15, sort=False))
    other = {k: v for k, v in m.items() if k not in ("pooled", "comparison", "per_season", "calibration", "global_importance",
                                                     "importance")}
    metric_blocks.append(html.Details([html.Summary("All metrics (JSON)"), html.Pre(json.dumps(other, indent=1, default=str)[:12000])]))
    return html.Div([
        html.Div([
            C.card("Research question", html.P(card["research_question"]),
                   html.H4("Target"), html.P(card["target"]), html.H4("Model / architecture"), html.P(card["architecture"]),
                   html.H4("Baseline"), html.P(card["baseline"]), meta=card["trained_at"][:16]),
            C.card("Data, training & validation", html.H4("Dataset"), html.P(f"{card['dataset']} · {json.dumps(card.get('data_summary', {}), default=str)[:400]}"),
                   html.H4("Training procedure"), html.P(card["training_procedure"]),
                   html.H4("Validation"), html.P(card["validation"])),
            C.card("Limitations", html.Ul([html.Li(x) for x in card.get("limitations", [])], className="md")),
        ], className="grid g3"),
        C.card("Results", *metric_blocks),
        C.card("Features", html.Ul([html.Li([html.Code(f), f" - {desc[f]}" if desc.get(f) else ""]) for f in feats], className="md")),
    ], style={"display": "flex", "flexDirection": "column", "gap": "16px"}), runs_tbl


_ = dcc
