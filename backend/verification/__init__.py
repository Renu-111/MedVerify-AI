"""Claim verification package (semantic similarity + NLI + grounded correction)."""

from .nli import load_nli
from .similarity import rank_evidence_passages
from .verifier import (
    compute_verification_status,
    corrected_answer,
    plain_language_corrected_answer,
    simplify_medical_text,
    verify_claim,
)

__all__ = [
    "compute_verification_status",
    "corrected_answer",
    "load_nli",
    "plain_language_corrected_answer",
    "rank_evidence_passages",
    "simplify_medical_text",
    "verify_claim",
]
