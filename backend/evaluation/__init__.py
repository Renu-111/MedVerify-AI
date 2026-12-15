"""Evaluation metrics and visualization utilities for MedVerify AI."""

from .llm_comparison import (
    compute_provider_stats,
    verify_and_compare_llm_answers,
    verify_single_answer,
)
from .metrics import (
    compute_binary_metrics,
    compute_group_metrics,
    generate_evaluation_plots,
    map_claims_to_answer_hallucination,
)

__all__ = [
    "compute_binary_metrics",
    "compute_group_metrics",
    "compute_provider_stats",
    "generate_evaluation_plots",
    "map_claims_to_answer_hallucination",
    "verify_and_compare_llm_answers",
    "verify_single_answer",
]
