"""Claim verification package (semantic similarity + NLI + grounded correction)."""

from .nli import load_nli
from .similarity import rank_evidence_passages
from .verifier import corrected_answer, verify_claim

__all__ = [
    "corrected_answer",
    "load_nli",
    "rank_evidence_passages",
    "verify_claim",
]
