"""Semantic similarity matching for medical evidence passages."""

from __future__ import annotations

import os
import re
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

if __package__ and __package__.startswith("backend."):
    from ..evidence_retrieval.pubmed import keywords
else:
    from evidence_retrieval.pubmed import keywords

_embedder = None


def load_embedder():
    """Lazily load SentenceTransformer if installed, preferring local cache first."""
    global _embedder
    if _embedder is None:
        try:
            from sentence_transformers import SentenceTransformer

            model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
            try:
                _embedder = SentenceTransformer(model_name, local_files_only=True)
            except Exception:
                _embedder = SentenceTransformer(model_name)
        except Exception:
            _embedder = False
    return _embedder


def _tfidf_scores(claim: str, sentences: list[str]) -> list[float]:
    if not sentences:
        return []
    try:
        vec = TfidfVectorizer(stop_words="english")
        mat = vec.fit_transform([claim] + sentences)
        sims = cosine_similarity(mat[0:1], mat[1:]).ravel()
        return [float(s) for s in sims]
    except Exception:
        return [0.0 for _ in sentences]


def _dense_scores(claim: str, sentences: list[str]) -> list[float] | None:
    embedder = load_embedder()
    if not embedder or not sentences:
        return None
    try:
        embs = embedder.encode([claim] + sentences, normalize_embeddings=True)
        sims = (embs[0:1] @ embs[1:].T).ravel()
        return [max(0.0, float(s)) for s in sims]
    except Exception:
        return None


def rank_evidence_passages(
    claim: str,
    articles: list[dict[str, Any]],
    who_passages: list[dict[str, Any]] | None = None,
    top: int = 3,
) -> list[tuple[float, str, dict[str, Any]]]:
    """Rank candidate sentences from PubMed abstracts and WHO guidelines."""
    candidates: list[tuple[str, dict[str, Any], float]] = []
    cw = set(keywords(claim, 30).split())

    for art in articles:
        for sent in re.split(r"(?<=[.!?])\s+", art.get("abstract", "")):
            sent = sent.strip()
            sw = set(keywords(sent, 60).split())
            if sw:
                lex = len(cw & sw) / (len(cw) or 1)
                candidates.append((sent, art, lex))

    for passage in who_passages or []:
        sent = (passage.get("sentence") or "").strip()
        sw = set(keywords(sent, 60).split())
        if sw:
            lex = len(cw & sw) / (len(cw) or 1)
            candidates.append((sent, passage, lex))

    if not candidates:
        return []

    sentences = [c[0] for c in candidates]
    sim_scores = _dense_scores(claim, sentences) or _tfidf_scores(claim, sentences)

    scored: list[tuple[float, str, dict[str, Any]]] = []
    for (sent, meta, lex), sim in zip(candidates, sim_scores):
        combined = max(lex, sim)
        scored.append((round(float(combined), 4), sent, meta))

    return sorted(scored, key=lambda x: -x[0])[:top]
