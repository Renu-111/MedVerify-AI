"""Record-level preprocessing pipeline producing claim/evidence/model-ready structures."""

from __future__ import annotations

from typing import Any

from .normalizer import (
    extract_negation_cues,
    extract_numeric_unit_tokens,
    normalize_medical_text,
    normalize_text_list,
    segment_sentences,
)
from .tokenizer_prep import DualModelTokenizer


def preprocess_record(
    record: dict[str, Any],
    tokenizer: DualModelTokenizer | None = None,
    include_tokens: bool = True,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate, normalize, segment, and prepare a single dataset record.

    Returns `(processed_record, skip_reason)`. If `processed_record` is None,
    the input was missing/malformed and safely skipped with `skip_reason`.
    """
    if not isinstance(record, dict):
        return None, "non_dict_record"

    source = normalize_medical_text(str(record.get("source", ""))).lower()
    raw_question = record.get("question") or (record.get("title", "") if source == "who" else "")
    question = normalize_medical_text(raw_question)

    # Identify candidate answer and evidence passages based on dataset schema
    raw_answer = ""
    if "candidate_answer" in record:
        raw_answer = record.get("candidate_answer")
    elif "long_answer" in record:
        raw_answer = record.get("long_answer")
    elif "answer" in record:
        raw_answer = record.get("answer")
    elif "extracted_text" in record:
        raw_answer = record.get("extracted_text")

    answer_text = normalize_medical_text(raw_answer, deduplicate_lines=(source == "who"))
    if not question and source != "who":
        return None, "missing_question"
    if not answer_text:
        return None, "missing_or_empty_answer"

    raw_evidence = (
        record.get("reference_knowledge")
        or record.get("contexts")
        or ([] if source != "who" else [answer_text])
    )
    if isinstance(raw_evidence, str):
        evidence_passages = normalize_text_list([raw_evidence], deduplicate=True)
    elif isinstance(raw_evidence, list):
        evidence_passages = normalize_text_list(raw_evidence, deduplicate=True)
    else:
        evidence_passages = []

    claims = segment_sentences(answer_text, min_words=3)
    if not claims:
        # Short single answers (e.g. MedQA option answer like "Nitrofurantoin") kept intact
        claims = [answer_text]

    evidence_sentences: list[str] = []
    for passage in evidence_passages:
        evidence_sentences.extend(segment_sentences(passage, min_words=3))

    negation_cues = extract_negation_cues(answer_text)
    numeric_tokens = extract_numeric_unit_tokens(f"{question} {answer_text}")

    processed: dict[str, Any] = {
        "source": source,
        "subset": record.get("subset") or record.get("split") or "",
        "record_id": record.get("pmid") or record.get("id") or record.get("source_index"),
        "question": question,
        "normalized_answer": answer_text,
        "claims": claims,
        "evidence_passages": evidence_passages,
        "evidence_sentences": evidence_sentences,
        "has_evidence": bool(evidence_sentences),
        "negation_cues": negation_cues,
        "numeric_unit_tokens": numeric_tokens,
    }

    for passthrough_key in (
        "is_hallucinated",
        "expected_claim_label",
        "difficulty_level",
        "hallucination_category",
        "final_decision",
        "options",
        "url",
        "title",
        "publication_date",
        "year",
    ):
        if passthrough_key in record:
            processed[passthrough_key] = record[passthrough_key]

    if include_tokens and tokenizer is not None:
        sbert_claims = [tokenizer.encode_sbert(c) for c in claims]
        nli_pairs = []
        if evidence_sentences:
            first_premise = evidence_sentences[0]
            for c in claims[:3]:
                nli_pairs.append(tokenizer.encode_nli_pair(first_premise, c))
        processed["sbert_inputs"] = sbert_claims
        processed["nli_pair_inputs"] = nli_pairs

    return processed, None
