"""Claim extraction using non-destructive medical normalization and sentence segmentation."""

from __future__ import annotations

if __package__ and __package__.startswith("backend."):
    from ..preprocessing.normalizer import normalize_medical_text, segment_sentences
else:
    from preprocessing.normalizer import normalize_medical_text, segment_sentences


def split_claims(text: str) -> list[str]:
    """Split an LLM-generated medical answer into individual verifiable claims."""
    normalized = normalize_medical_text(text)
    if not normalized:
        return []
    return segment_sentences(normalized, min_words=4)
