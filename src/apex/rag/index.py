"""Embedding, FAISS indexing, hybrid retrieval and retrieval evaluation.

Embeddings: sentence-transformers ``all-MiniLM-L6-v2`` (local, CPU). If it cannot be loaded (offline, not
installed) a TF-IDF + truncated-SVD (LSA) embedder is used instead; the manifest records which one.
Retrieval: dense cosine similarity (FAISS inner product on normalised vectors) fused with a TF-IDF keyword
ranking by reciprocal-rank fusion - entity-heavy queries ("2024 British Grand Prix") benefit from keywords.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from apex.config import get_settings
from apex.data.catalog import DataCatalog, get_catalog
from apex.rag.documents import chunk_document, file_documents, race_report_documents
from apex.utils.logging import get_logger
from apex.utils.paths import get_paths

log = get_logger(__name__)


def index_dir(dataset: str) -> Path:
    p = get_paths().rag / dataset
    p.mkdir(parents=True, exist_ok=True)
    return p


class Embedder:
    def __init__(self, kind: str, model: Any) -> None:
        self.kind, self.model = kind, model

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.kind == "sentence-transformers":
            v = self.model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
            return np.asarray(v, dtype=np.float32)
        tfidf, svd = self.model
        v = svd.transform(tfidf.transform(texts))
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        return v.astype(np.float32)


def load_sentence_transformer() -> Any | None:
    try:
        from sentence_transformers import SentenceTransformer

        name = get_settings().get("rag.embedding_model")
        try:  # cached copy first: avoids slow online checks against the Hugging Face Hub
            return SentenceTransformer(name, device="cpu", local_files_only=True)
        except Exception:
            return SentenceTransformer(name, device="cpu")
    except Exception as exc:  # offline / not installed
        log.warning("sentence-transformers unavailable (%s); using TF-IDF/LSA fallback", exc)
        return None


def build_index(dataset: str = "auto") -> dict[str, Any]:
    import faiss
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    cat = get_catalog(None if dataset == "auto" else dataset)
    s = get_settings()
    docs = file_documents(include_external=not cat.is_synthetic) + (race_report_documents(cat) if cat.available() else [])
    chunks = [c for d in docs for c in chunk_document(d, int(s.get("rag.chunk_size", 900)), int(s.get("rag.chunk_overlap", 150)))]
    if not chunks:
        raise RuntimeError("no documents to index")
    df = pd.DataFrame(chunks)
    texts = (df["title"] + " | " + df["heading"] + "\n" + df["text"]).tolist()
    keyword = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, stop_words="english").fit(texts)
    st = load_sentence_transformer()
    if st is not None:
        emb = Embedder("sentence-transformers", st)
        name = s.get("rag.embedding_model")
    else:
        tf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit(texts)
        svd = TruncatedSVD(n_components=min(256, len(texts) - 1), random_state=0).fit(tf.transform(texts))
        emb = Embedder("lsa", (tf, svd))
        name = "tfidf-lsa-fallback"
    vecs = emb.encode(texts)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    out = index_dir(cat.dataset)
    faiss.write_index(index, str(out / "index.faiss"))
    df.to_parquet(out / "chunks.parquet", index=False)
    joblib.dump(keyword, out / "keyword.joblib")
    if emb.kind == "lsa":
        joblib.dump(emb.model, out / "lsa.joblib")
    manifest = {"dataset": cat.dataset, "embedder": emb.kind, "embedding_model": name, "dims": int(vecs.shape[1]),
                "documents": len(docs), "chunks": len(df), "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source_types": df["source_type"].value_counts().to_dict()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    get_retriever.cache_clear()
    ev = evaluate_retrieval(cat)
    manifest["evaluation"] = ev
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=float), encoding="utf-8")
    log.info("RAG index built: %s", {k: v for k, v in manifest.items() if k != "evaluation"})
    return manifest


class Retriever:
    def __init__(self, dataset: str) -> None:
        import faiss

        d = index_dir(dataset)
        self.manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        self.index = faiss.read_index(str(d / "index.faiss"))
        self.chunks = pd.read_parquet(d / "chunks.parquet")
        self.keyword = joblib.load(d / "keyword.joblib")
        texts = (self.chunks["title"] + " | " + self.chunks["heading"] + "\n" + self.chunks["text"]).tolist()
        self.kw_matrix = self.keyword.transform(texts)
        if self.manifest["embedder"] == "sentence-transformers":
            st = load_sentence_transformer()
            self.embedder = Embedder("sentence-transformers", st) if st is not None else None
        else:
            self.embedder = Embedder("lsa", joblib.load(d / "lsa.joblib"))

    def search(self, query: str, k: int = 5, source_types: list[str] | None = None) -> pd.DataFrame:
        n = len(self.chunks)
        pool = min(n, max(k * 8, 40))
        ranks: dict[int, float] = {}
        if self.embedder is not None:
            qv = self.embedder.encode([query])
            sims, idx = self.index.search(qv, pool)
            for r, (i, _s) in enumerate(zip(idx[0], sims[0], strict=False)):
                if i >= 0:
                    ranks[int(i)] = ranks.get(int(i), 0) + 1 / (60 + r)
        kw = (self.kw_matrix @ self.keyword.transform([query]).T).toarray().ravel()
        for r, i in enumerate(np.argsort(-kw)[:pool]):
            if kw[i] > 0:
                ranks[int(i)] = ranks.get(int(i), 0) + 1 / (60 + r)
        if not ranks:
            return self.chunks.head(0)
        order = sorted(ranks, key=ranks.get, reverse=True)  # type: ignore[arg-type]
        res = self.chunks.iloc[order].copy()
        res["score"] = [ranks[i] for i in order]
        if source_types:
            res = res[res["source_type"].isin(source_types)]
        return res.head(k).reset_index(drop=True)


def index_manifest(dataset: str) -> dict[str, Any] | None:
    p = index_dir(dataset) / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@lru_cache(maxsize=2)
def get_retriever(dataset: str) -> Retriever | None:
    d = index_dir(dataset)
    if not (d / "manifest.json").exists():
        return None
    try:
        return Retriever(dataset)
    except Exception as exc:
        log.warning("could not load RAG index: %s", exc)
        return None


def evaluation_set(cat: DataCatalog, n_races: int = 40, seed: int = 0) -> list[dict[str, str]]:
    """(question, expected doc id) pairs: generated for race reports + fixed ones for knowledge docs."""
    items = [
        {"q": "What is an undercut and when does it work?", "doc": "knowledge:strategy_concepts"},
        {"q": "How does a Safety Car change pit-stop cost?", "doc": "knowledge:safety_car_and_neutralisations"},
        {"q": "Which tyre compounds exist and how do they differ?", "doc": "knowledge:tyres"},
        {"q": "How is tyre degradation confounded by fuel load?", "doc": "knowledge:tyres"},
        {"q": "How does qualifying knockout format work?", "doc": "knowledge:race_weekend_format"},
        {"q": "How are race prediction models validated without leakage?", "doc": "project:RESEARCH_METHODOLOGY.md"},
        {"q": "What are the limitations of the telemetry analysis?", "doc": "project:LIMITATIONS.md"},
        {"q": "Where does the lap timing data come from?", "doc": "project:DATA_SOURCES.md"},
    ]
    races = cat.completed_races()
    if not races.empty:
        sample = races.sample(min(n_races, len(races)), random_state=seed)
        for r in sample.itertuples():
            items.append({"q": f"Who won the {r.season} {r.race_name}?", "doc": f"race:{r.race_id}"})
    return items


def evaluate_retrieval(cat: DataCatalog, k: int = 5) -> dict[str, Any]:
    ret = get_retriever(cat.dataset)
    if ret is None:
        return {"status": "no index"}
    known = set(ret.chunks["doc_id"])
    items = [it for it in evaluation_set(cat) if it["doc"] in known]
    if not items:
        return {"status": "no evaluable questions"}
    hits, rr = [], []
    by_type: dict[str, list[int]] = {}
    for it in items:
        res = ret.search(it["q"], k=k)
        docs = list(res["doc_id"])
        hit = it["doc"] in docs
        hits.append(hit)
        rr.append(1 / (docs.index(it["doc"]) + 1) if hit else 0.0)
        by_type.setdefault(it["doc"].split(":")[0], []).append(int(hit))
    return {"questions": len(items), f"recall_at_{k}": float(np.mean(hits)), "mrr": float(np.mean(rr)),
            "recall_by_type": {t: float(np.mean(v)) for t, v in by_type.items()},
            "note": "Race-report questions are auto-generated; knowledge questions hand-written."}
