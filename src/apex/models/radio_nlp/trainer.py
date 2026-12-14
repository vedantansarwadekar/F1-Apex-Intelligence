"""Team-radio NLP: classification, tone, temporal alignment and predictive-value experiments.

Labels
* synthetic dataset: generator ground truth (``synthetic_label``)
* real dataset: weak labels from labelling functions; independent evaluation on the hand-annotated gold set
  ``data/external/radio_gold_labels.csv`` (columns: recording_url, label) when present.

Models: TF-IDF (word 1-2 grams + char 3-5 grams) + Logistic Regression / Linear SVM; optional DistilBERT
fine-tuning (``train_transformer=True``; CPU, a few minutes). Splits are chronological by race.

Research experiments
1. Temporal alignment: tyre age / laps-to-next-pit when each category is spoken.
2. Do radio features improve pit-stop prediction (pit within next 3 laps)? LightGBM with vs without radio
   features, chronological race split, PR-AUC compared.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.svm import LinearSVC

from apex.config import get_settings
from apex.data.catalog import DataCatalog
from apex.models.common import (
    ModelCard,
    RunTracker,
    classification_metrics,
    save_artifact,
    save_card,
    save_frame,
)
from apex.nlp.labeling import CATEGORIES, apply_labeling_functions, lf_summary, normalise_text
from apex.nlp.tone import tone_scores
from apex.utils.logging import get_logger

log = get_logger(__name__)
GROUP = "radio_nlp"


class TfidfText:
    """Word + character TF-IDF featuriser."""

    def __init__(self) -> None:
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)

    def fit_transform(self, texts: pd.Series) -> Any:
        return hstack([self.word.fit_transform(texts), self.char.fit_transform(texts)]).tocsr()

    def transform(self, texts: pd.Series) -> Any:
        return hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()


def radio_frame(cat: DataCatalog) -> pd.DataFrame:
    r = cat.radio()
    if r.empty or "transcript" not in r:
        return pd.DataFrame()
    r = r[r["transcript"].notna() & (r["transcript"].astype(str).str.strip() != "")].copy()
    if "asr_no_speech_prob" in r:
        r = r[~(r["asr_no_speech_prob"] > 0.8)]
    r["text"] = r["transcript"].map(normalise_text)
    r = r[r["text"].str.len() > 1]
    votes = apply_labeling_functions(r["text"])
    r["weak_label"] = votes["weak_label"].to_numpy()
    r["lf_votes"] = votes["n_votes"].to_numpy()
    tones = r["text"].map(tone_scores)
    r["tone"] = tones.map(lambda d: d["tone"])
    races = cat.races()[["race_id", "date"]]
    return r.merge(races, on="race_id", how="left").sort_values("date_utc").reset_index(drop=True)


def load_gold(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["recording_url", "label"])
    g = pd.read_csv(path)
    return g[g["label"].isin(CATEGORIES)]


def _split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    races = df.drop_duplicates("race_id").sort_values("date")["race_id"].tolist()
    cut = max(1, int(len(races) * 0.75))
    return df[df["race_id"].isin(races[:cut])], df[df["race_id"].isin(races[cut:])]


def _eval(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    return {"n": int(len(y_true)), "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "report": classification_report(y_true, y_pred, output_dict=True, zero_division=0)}


def fine_tune_distilbert(train_texts: list[str], train_labels: list[str], eval_texts: list[str],
                         seed: int, epochs: int = 3) -> tuple[Any, Any, list[str]]:
    """Fine-tune distilbert-base-uncased on CPU (small: max_len 48). Returns (model, tokenizer, label list)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    labels = sorted(set(train_labels))
    lid = {lab: i for i, lab in enumerate(labels)}
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=len(labels))
    enc = tok(train_texts, truncation=True, padding=True, max_length=48, return_tensors="pt")
    y = torch.tensor([lid[lab] for lab in train_labels])
    opt = torch.optim.AdamW(model.parameters(), lr=4e-5, weight_decay=0.01)
    model.train()
    n = len(train_texts)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for k in range(0, n, 32):
            idx = perm[k:k + 32]
            out = model(input_ids=enc["input_ids"][idx], attention_mask=enc["attention_mask"][idx], labels=y[idx])
            out.loss.backward()
            opt.step()
            opt.zero_grad()
    model.eval()
    return model, tok, labels


def predict_distilbert(model: Any, tok: Any, labels: list[str], texts: list[str]) -> np.ndarray:
    import torch

    preds = []
    with torch.no_grad():
        for k in range(0, len(texts), 64):
            enc = tok(texts[k:k + 64], truncation=True, padding=True, max_length=48, return_tensors="pt")
            preds.extend(model(**enc).logits.argmax(-1).tolist())
    return np.array([labels[i] for i in preds])


# ------------------------------------------------------------------ research experiments
def temporal_alignment(radio: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    """Per category: tyre age at message, laps until the driver's next pit stop, share followed by a stop <=3 laps."""
    if radio.empty or laps.empty or "lap_number" not in radio:
        return pd.DataFrame()
    lr = laps[laps["session_type"] == "R"][["race_id", "driver_code", "lap_number", "tyre_life", "is_pit_in_lap"]]
    pits = lr[lr["is_pit_in_lap"].astype(bool)]
    rows = []
    for r in radio.dropna(subset=["lap_number"]).itertuples():
        lap = int(r.lap_number)
        here = lr[(lr["race_id"] == r.race_id) & (lr["driver_code"] == r.driver_code) & (lr["lap_number"] == lap)]
        nxt = pits[(pits["race_id"] == r.race_id) & (pits["driver_code"] == r.driver_code) & (pits["lap_number"] >= lap)]
        rows.append({"label": getattr(r, "label", None), "tyre_life": float(here["tyre_life"].iloc[0]) if not here.empty else np.nan,
                     "laps_to_pit": float(nxt["lap_number"].min() - lap) if not nxt.empty else np.nan})
    d = pd.DataFrame(rows)
    out = d.groupby("label").agg(messages=("label", "size"), median_tyre_life=("tyre_life", "median"),
                                 median_laps_to_pit=("laps_to_pit", "median"),
                                 pit_within_3=("laps_to_pit", lambda s: float((s <= 3).mean()))).reset_index()
    out["pit_within_3_all_messages"] = float((d["laps_to_pit"] <= 3).mean())
    return out


def pit_prediction_experiment(radio: pd.DataFrame, laps: pd.DataFrame, races: pd.DataFrame, seed: int) -> dict[str, Any]:
    """Does adding radio-derived features improve 'pit within the next 3 laps' prediction?"""
    from lightgbm import LGBMClassifier

    L = laps[laps["session_type"] == "R"].copy()
    if L.empty or radio.empty:
        return {"status": "unavailable", "reason": "needs lap data and labelled radio for the same races"}
    radio_races = set(radio["race_id"])
    L = L[L["race_id"].isin(radio_races)].sort_values(["race_id", "driver_code", "lap_number"])
    if L["race_id"].nunique() < 6:
        return {"status": "unavailable", "reason": "fewer than 6 races with both radio and lap data"}
    g = L.groupby(["race_id", "driver_code"])
    L["pit_lap_future"] = L["lap_number"].where(L["is_pit_in_lap"].astype(bool))
    L["next_pit"] = g["pit_lap_future"].transform(lambda s: s[::-1].cummin()[::-1].bfill())
    L["y"] = ((L["next_pit"] - L["lap_number"]).between(1, 3)).astype(float)
    total = L.groupby("race_id")["lap_number"].transform("max")
    L["laps_remaining"] = total - L["lap_number"]
    L["stint_best"] = g["lap_time_s"].cummin()
    L["delta_best"] = L["lap_time_s"] - L["stint_best"]
    for c in ("SOFT", "MEDIUM", "HARD"):
        L[f"is_{c.lower()}"] = (L["compound"] == c).astype(float)
    base = ["lap_number", "laps_remaining", "tyre_life", "position", "delta_best", "is_soft", "is_medium", "is_hard"]
    rr = radio.dropna(subset=["lap_number"])
    for cat_name, col in (("tyre_degradation", "radio_tyre_last5"), ("pit_instruction", "radio_pit_last2"),
                          ("strategy", "radio_strategy_last5"), (None, "radio_any_last3")):
        sub = rr if cat_name is None else rr[rr["label"] == cat_name]
        win = 3 if cat_name is None else (2 if cat_name == "pit_instruction" else 5)
        counts = sub.groupby(["race_id", "driver_code", "lap_number"]).size()
        vals = []
        for r in L[["race_id", "driver_code", "lap_number"]].itertuples(index=False):
            vals.append(sum(counts.get((r.race_id, r.driver_code, float(x)), 0) for x in range(r.lap_number - win + 1, r.lap_number + 1)))
        L[col] = vals
    radio_feats = ["radio_tyre_last5", "radio_pit_last2", "radio_strategy_last5", "radio_any_last3"]
    L = L.merge(races[["race_id", "date"]], on="race_id")
    order = L.drop_duplicates("race_id").sort_values("date")["race_id"].tolist()
    cut = order[int(len(order) * 0.7)]
    idx = L["race_id"].map({r: i for i, r in enumerate(order)})
    tr, te = L[idx < order.index(cut)], L[idx >= order.index(cut)]
    res = {}
    for name, feats in (("without_radio", base), ("with_radio", base + radio_feats)):
        m = LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30, random_state=seed,
                           verbose=-1).fit(tr[feats], tr["y"])
        p = m.predict_proba(te[feats])[:, 1]
        res[name] = classification_metrics(te["y"].to_numpy(), p)
    res["pr_auc_gain"] = res["with_radio"]["pr_auc"] - res["without_radio"]["pr_auc"]
    # bootstrap over test races for the PR-AUC difference
    rng = np.random.default_rng(seed)
    test_races = te["race_id"].unique()
    diffs = []
    m0 = LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30, random_state=seed,
                        verbose=-1).fit(tr[base], tr["y"])
    m1 = LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30, random_state=seed,
                        verbose=-1).fit(tr[base + radio_feats], tr["y"])
    te = te.assign(p0=m0.predict_proba(te[base])[:, 1], p1=m1.predict_proba(te[base + radio_feats])[:, 1])
    from sklearn.metrics import average_precision_score

    for _ in range(300):
        pick = rng.choice(test_races, size=len(test_races), replace=True)
        s = pd.concat([te[te["race_id"] == r] for r in pick])
        if s["y"].sum() == 0:
            continue
        diffs.append(average_precision_score(s["y"], s["p1"]) - average_precision_score(s["y"], s["p0"]))
    res["pr_auc_gain_ci95"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))] if diffs else None
    res["train_races"], res["test_races"] = int(tr["race_id"].nunique()), int(te["race_id"].nunique())
    res["radio_coverage"] = float((L[radio_feats].sum(axis=1) > 0).mean())
    return res


def train_radio_models(cat: DataCatalog, train_transformer: bool | None = None) -> dict[str, Any]:
    seed = get_settings().seed
    if train_transformer is None:
        train_transformer = bool(get_settings().get("models.radio.train_transformer", False))
    df = radio_frame(cat)
    if df.empty or len(df) < 80:
        raise RuntimeError("not enough transcribed radio messages (run `python -m apex ingest radio`)")
    synthetic = cat.is_synthetic and "synthetic_label" in df
    # Weak supervision: rows where no labelling function fires are ABSTAINS (not "other") and are excluded from
    # training; the classifier then labels them.
    df["label"] = df["synthetic_label"] if synthetic else df["weak_label"]
    gold = load_gold(Path(get_settings().project_root) / str(get_settings().get("models.radio.gold_set")))
    if not synthetic and not gold.empty:
        df = df.merge(gold.rename(columns={"label": "gold_label"}), on="recording_url", how="left")
    else:
        df["gold_label"] = np.nan
    tracker = RunTracker(f"{GROUP}.classifier", cat.dataset, {"n": len(df), "label_source":
                                                               "synthetic ground truth" if synthetic else "weak labels"})
    train_pool = df[df["gold_label"].isna() & df["label"].notna()]
    tr, te = _split(train_pool)
    feat = TfidfText()
    Xtr, Xte = feat.fit_transform(tr["text"]), feat.transform(te["text"])
    models = {"tfidf_logreg": LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced"),
              "tfidf_linear_svm": LinearSVC(C=0.5, class_weight="balanced")}
    results: dict[str, Any] = {"label_source": "synthetic ground truth" if synthetic else "weak (labelling functions)"}
    fitted = {}
    for name, m in models.items():
        m.fit(Xtr, tr["label"])
        fitted[name] = m
        results[name] = {"test_vs_labels": _eval(te["label"], m.predict(Xte))}
    if not synthetic:
        results["labeling_functions"] = {"coverage": float(df["weak_label"].notna().mean()),
                                         "per_function": lf_summary(apply_labeling_functions(df["text"])).to_dict(orient="records")}
    gold_rows = df[df["gold_label"].notna()]
    if not gold_rows.empty:
        Xg = feat.transform(gold_rows["text"])
        rules = gold_rows["weak_label"]
        results["gold_set"] = {"n": int(len(gold_rows)),
                               "labeling_functions": _eval(gold_rows["gold_label"], rules.fillna("other").to_numpy())}
        for name, m in fitted.items():
            pred = m.predict(Xg)
            results["gold_set"][name] = _eval(gold_rows["gold_label"], pred)
            # hybrid: rule label where a labelling function fires, classifier otherwise
            results["gold_set"][f"hybrid_{name}"] = _eval(gold_rows["gold_label"], np.where(rules.notna(), rules, pred))
    if train_transformer:
        try:
            model, tok, labels = fine_tune_distilbert(tr["text"].tolist(), tr["label"].tolist(), te["text"].tolist(), seed)
            results["distilbert"] = {"test_vs_labels": _eval(te["label"], predict_distilbert(model, tok, labels, te["text"].tolist()))}
            if not gold_rows.empty:
                results["gold_set"]["distilbert"] = _eval(gold_rows["gold_label"],
                                                          predict_distilbert(model, tok, labels, gold_rows["text"].tolist()))
            out_dir = cat.paths.model_dir(cat.dataset) / GROUP / "distilbert"
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
        except Exception as exc:
            results["distilbert"] = {"status": "failed", "error": repr(exc)}
    else:
        results["distilbert"] = {"status": "not trained",
                                 "how": "set models.radio.train_transformer: true (or APEX_MODELS__RADIO__TRAIN_TRANSFORMER=true) "
                                        "and run python -m apex train radio"}
    # Deployed predictor: chosen on the gold set when available (rules / classifier / hybrid), else by test agreement
    if "gold_set" in results:
        cands = {k: v["macro_f1"] for k, v in results["gold_set"].items()
                 if isinstance(v, dict) and k != "distilbert" and not k.startswith("hybrid_distil")}
        choice = max(cands, key=cands.get)  # type: ignore[arg-type]
    else:
        choice = max(fitted, key=lambda n: results[n]["test_vs_labels"]["macro_f1"])
    base_name = choice.replace("hybrid_", "") if choice != "labeling_functions" else \
        max(fitted, key=lambda n: results[n]["test_vs_labels"]["macro_f1"])
    mode = "rules" if choice == "labeling_functions" else ("hybrid" if choice.startswith("hybrid_") else "model")
    final_pool = df[df["gold_label"].isna() & df["label"].notna()]
    final_feat = TfidfText()
    final = type(fitted[base_name])(**fitted[base_name].get_params()).fit(final_feat.fit_transform(final_pool["text"]),
                                                                          final_pool["label"])
    save_artifact(cat.dataset, GROUP, "classifier", {"featuriser": final_feat, "model": final, "name": base_name,
                                                     "mode": mode, "selected": choice})
    model_pred = final.predict(final_feat.transform(df["text"]))
    if mode == "rules":
        df["predicted_label"] = df["weak_label"].fillna("other")
    elif mode == "hybrid":
        df["predicted_label"] = np.where(df["weak_label"].notna(), df["weak_label"], model_pred)
    else:
        df["predicted_label"] = model_pred
    best = choice
    results["deployed"] = {"selected": choice, "mode": mode, "classifier": base_name}
    laps = cat.laps()
    alignment = temporal_alignment(df.assign(label=df["predicted_label"]), laps)
    pit_exp = pit_prediction_experiment(df.assign(label=df["predicted_label"]), laps, cat.races(), seed)
    results["temporal_alignment"] = alignment.to_dict(orient="records")
    results["pit_prediction_experiment"] = pit_exp
    results["tone_distribution"] = df["tone"].value_counts(normalize=True).round(4).to_dict()
    results["label_distribution"] = df["label"].value_counts().to_dict()
    keep = [c for c in ("race_id", "driver_code", "driver_number", "date_utc", "lap_number", "transcript", "text",
                        "weak_label", "label", "predicted_label", "gold_label", "tone", "recording_url", "source",
                        "asr_avg_logprob") if c in df]
    save_frame(cat.dataset, GROUP, "messages", df[keep])
    card = ModelCard(
        name="classifier", group=GROUP, title="Team-radio message classifier",
        research_question="Can team radio reveal tyre degradation and strategic intent, and does it improve "
                          "pit-stop prediction?",
        dataset=cat.dataset, target="Message category (" + ", ".join(CATEGORIES) + ")",
        features=["TF-IDF word 1-2 grams", "TF-IDF char 3-5 grams"],
        architecture=f"Deployed: {best} (mode '{mode}'); compared labelling functions, TF-IDF+LogReg, TF-IDF+LinearSVM, "
                     "rule/classifier hybrids" + (", DistilBERT" if train_transformer else " (DistilBERT optional)"),
        baseline="Labelling functions (keyword rules; abstain -> 'other')",
        training_procedure=("Synthetic ground-truth labels" if synthetic else
                            "Weak labels from labelling functions on rows where a function fires (abstains excluded); "
                            "gold-set rows excluded from training. Deployed predictor chosen by gold-set macro-F1."),
        validation="Chronological race split (75/25)" + ("; independent gold set" if not gold_rows.empty else ""),
        metrics=results,
        limitations=[
            "Only clips selected for broadcast are published, so radio is a biased sample of team communication.",
            "Transcripts are automatic (Whisper) and contain recognition errors, especially with engine noise.",
            "Weak labels encode the keyword rules; agreement with them is not accuracy. Gold-set scores are the "
            "meaningful estimate (single annotator, small sample).",
            "Tone labels are lexical heuristics, not psychological measurements.",
        ] + (["SYNTHETIC radio messages generated from templates."] if synthetic else []),
        data_summary={"messages": int(len(df)), "races": int(df["race_id"].nunique()),
                      "gold_labelled": int(len(gold_rows))},
    )
    save_card(card)
    tracker.finish({"best": best})
    return {"best": best, "messages": len(df), "gold": int(len(gold_rows)),
            "pit_experiment": {k: v for k, v in pit_exp.items() if k in ("pr_auc_gain", "pr_auc_gain_ci95", "status")}}
