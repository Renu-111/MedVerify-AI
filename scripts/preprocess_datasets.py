"""Non-destructive medical text preprocessing & model-input preparation pipeline.

Reads prepared evaluation datasets from `datasets/processed/` and WHO guidelines
from `datasets/who_guidelines/guidelines_index.json` (leaving raw datasets
untouched), applies non-destructive medical normalization, claim/evidence
segmentation, negation/unit preservation checks, and prepares tokenized inputs
for Sentence Transformers and NLI models under `datasets/preprocessed/`.

Also generates `reports/preprocessing_report.md` with before-and-after examples.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.preprocessing import (
    DualModelTokenizer,
    extract_negation_cues,
    extract_numeric_unit_tokens,
    normalize_medical_text,
    preprocess_record,
)

PROCESSED_ROOT = PROJECT_ROOT / "datasets" / "processed"
WHO_INDEX = PROJECT_ROOT / "datasets" / "who_guidelines" / "guidelines_index.json"
OUT_ROOT = PROJECT_ROOT / "datasets" / "preprocessed"
REPORT_PATH = PROJECT_ROOT / "reports" / "preprocessing_report.md"


def _load_jsonl_safely(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Read a JSONL file while safely counting and skipping malformed JSON lines."""
    records: list[dict[str, Any]] = []
    malformed = 0
    if not path.exists():
        return records, malformed
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                records.append(obj)
            except json.JSONDecodeError:
                malformed += 1
    return records, malformed


def _process_collection(
    name: str,
    raw_records: list[dict[str, Any]],
    malformed_json: int,
    out_file: Path,
    tokenizer: DualModelTokenizer,
    tokenize_limit: int | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    stats: dict[str, Any] = {
        "input_records": len(raw_records),
        "malformed_json_skipped": malformed_json,
        "processed_records": 0,
        "skipped_records": {},
        "records_without_evidence": 0,
        "records_with_negations": 0,
        "records_with_numeric_units": 0,
        "total_claims_extracted": 0,
        "total_evidence_sentences": 0,
        "tokenized_records": 0,
        "sbert_truncated_claims": 0,
        "nli_truncated_pairs": 0,
        "output_file": str(out_file),
    }
    examples: list[dict[str, Any]] = []

    with out_file.open("w", encoding="utf-8") as out_fh:
        for idx, rec in enumerate(raw_records):
            should_tokenize = tokenize_limit is None or idx < tokenize_limit
            proc, skip_reason = preprocess_record(
                rec,
                tokenizer=tokenizer if should_tokenize else None,
                include_tokens=should_tokenize,
            )
            if proc is None:
                key = skip_reason or "unknown"
                stats["skipped_records"][key] = stats["skipped_records"].get(key, 0) + 1
                continue

            stats["processed_records"] += 1
            stats["total_claims_extracted"] += len(proc["claims"])
            stats["total_evidence_sentences"] += len(proc["evidence_sentences"])
            if not proc["has_evidence"]:
                stats["records_without_evidence"] += 1
            if proc["negation_cues"]:
                stats["records_with_negations"] += 1
            if proc["numeric_unit_tokens"]:
                stats["records_with_numeric_units"] += 1

            if should_tokenize:
                stats["tokenized_records"] += 1
                for sb in proc.get("sbert_inputs", []):
                    if sb.get("truncated"):
                        stats["sbert_truncated_claims"] += 1
                for np_item in proc.get("nli_pair_inputs", []):
                    if np_item.get("truncated"):
                        stats["nli_truncated_pairs"] += 1

            out_fh.write(json.dumps(proc, ensure_ascii=False) + "\n")

            # Collect diverse before/after examples (including negation & numeric cases)
            if len(examples) < 3 and (
                len(examples) == 0
                or (proc["negation_cues"] and not any(e["after"]["negation_cues"] for e in examples))
                or (proc["numeric_unit_tokens"] and not any(e["after"]["numeric_unit_tokens"] for e in examples))
            ):
                raw_ans = (
                    rec.get("candidate_answer")
                    or rec.get("long_answer")
                    or rec.get("answer")
                    or rec.get("extracted_text")
                    or ""
                )
                examples.append(
                    {
                        "collection": name,
                        "before": {
                            "question": rec.get("question", ""),
                            "raw_answer": str(raw_ans)[:320],
                        },
                        "after": {
                            "normalized_answer": proc["normalized_answer"][:320],
                            "claims": proc["claims"][:3],
                            "negation_cues": proc["negation_cues"],
                            "numeric_unit_tokens": proc["numeric_unit_tokens"][:6],
                            "sbert_token_count": (
                                proc["sbert_inputs"][0]["token_count"]
                                if proc.get("sbert_inputs")
                                else None
                            ),
                            "nli_pair_token_count": (
                                proc["nli_pair_inputs"][0]["token_count"]
                                if proc.get("nli_pair_inputs")
                                else None
                            ),
                        },
                    }
                )

    return stats, examples


def _build_synthetic_malformed_audit() -> list[dict[str, Any]]:
    """Run deterministic before/after unit examples proving edge-case preservation."""
    probes = [
        {
            "label": "Negation + dosage + HTML comparison preservation",
            "raw": "<p>Metformin   500 mg/day is <b>not</b> contraindicated when eGFR &ge; 45 mL/min; do never exceed 2,550 mg/day &amp; avoid if lactate &gt; 5 mmol/L.</p>",
        },
        {
            "label": "Unicode symbol + temperature + ratio preservation",
            "raw": "Patient’s temp was 97.7°F (36.5°C), BP 122/77 mmHg, ΔΨm remained unchanged after 2–8 °C storage.",
        },
        {
            "label": "Malformed / missing record safety",
            "raw": None,
        },
    ]
    out = []
    for p in probes:
        norm = normalize_medical_text(p["raw"])
        out.append(
            {
                "label": p["label"],
                "before": p["raw"],
                "after": norm,
                "negation_cues": extract_negation_cues(norm),
                "numeric_unit_tokens": extract_numeric_unit_tokens(norm),
            }
        )
    return out


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# MedVerify AI — NLP Preprocessing Audit & Report",
        "",
        f"Generated: `{summary['generated_at']}`",
        "",
        "## 1. Audit: Existing vs. Newly Implemented Preprocessing",
        "",
        "### Already Completed Previously",
        "- Raw datasets downloaded and preserved unchanged (`datasets/medhallu`, `datasets/pubmedqa`, `datasets/medqa`, `datasets/who_guidelines`).",
        "- Initial schema flattening from Arrow/JSON into evaluation JSONL (`datasets/processed/{medhallu,pubmedqa,medqa}_eval.jsonl`).",
        "- Basic sentence splitting (`split_claims`) with bullet stripping in `backend/claim_extraction/extractor.py`.",
        "",
        "### Gaps Identified & Newly Implemented (`backend/preprocessing/` + `scripts/preprocess_datasets.py`)",
        "- **Non-destructive medical normalization** (`normalize_medical_text`): NFC Unicode normalization, HTML entity decoding (`&ge;`, `&amp;`), safe HTML markup tag removal (preserving clinical `<`/`>` comparisons), quote/dash normalization, whitespace cleanup, and duplicate-paragraph removal (fixing repeated summaries in WHO extracted HTML).",
        "- **Negation, stop-word, and unit preservation**: Explicitly preserves negation cues (`no`, `not`, `never`, `without`, `absent`, `negative`, contractions), stop words, acronyms/casing (`ΔΨm`, `PCD`, `PT/PTT`), dosages, temperatures, and ratios (`500 mg/day`, `122/77 mmHg`, `36.5°C`).",
        "- **Full-corpus claim & evidence sentence segmentation**: Extracts `claims` and `evidence_sentences` across MedHallu, PubMedQA, MedQA, and WHO guidelines without altering raw files.",
        "- **Missing & malformed record handling**: Safely skips/counts malformed JSON lines, `None` values, missing questions, and empty answers without crashing.",
        "- **Model-ready tokenization (`DualModelTokenizer`)**: Generates `input_ids`, `attention_mask`, token counts, and truncation flags for Sentence Transformers (`" + summary["tokenizer_config"]["sbert_model"] + "`) and NLI (`" + summary["tokenizer_config"]["nli_model"] + "`).",
        "",
        "## 2. Tokenizer Status",
        f"- Sentence Transformer tokenizer: `{summary['tokenizer_status'].get('sbert_tokenizer')}`",
        f"- NLI Cross-Encoder tokenizer: `{summary['tokenizer_status'].get('nli_tokenizer')}`",
        "",
        "## 3. Dataset Preprocessing Summary",
        "",
        "| Collection | Input | Processed | Skipped | No Evidence | With Negations | With Numeric/Units | Claims Extracted | Evidence Sentences | Tokenized Records |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for cname, st in summary["collections"].items():
        skipped_total = sum(st["skipped_records"].values()) + st["malformed_json_skipped"]
        lines.append(
            f"| {cname} | {st['input_records']} | {st['processed_records']} | {skipped_total} | "
            f"{st['records_without_evidence']} | {st['records_with_negations']} | {st['records_with_numeric_units']} | "
            f"{st['total_claims_extracted']} | {st['total_evidence_sentences']} | {st['tokenized_records']} |"
        )

    lines.extend(["", "## 4. Before-and-After Normalization Probes", ""])
    for probe in summary["normalization_probes"]:
        lines.append(f"### {probe['label']}")
        lines.append(f"- **Before**: `{probe['before']}`")
        lines.append(f"- **After**: `{probe['after']}`")
        lines.append(f"- **Preserved negation cues**: `{probe['negation_cues']}`")
        lines.append(f"- **Preserved numeric/unit tokens**: `{probe['numeric_unit_tokens']}`")
        lines.append("")

    lines.extend(["## 5. Before-and-After Dataset Examples", ""])
    for ex in summary["examples"]:
        lines.append(f"### `{ex['collection']}`")
        lines.append("```json")
        lines.append(json.dumps(ex, indent=2, ensure_ascii=False))
        lines.append("```")
        lines.append("")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess MedVerify AI datasets safely.")
    parser.add_argument(
        "--tokenize-limit",
        type=int,
        default=1000,
        help="Max records per collection to attach full token arrays (default: 1000; pass -1 for all).",
    )
    parser.add_argument(
        "--local-tokenizers-only",
        action="store_true",
        help="Only load tokenizers from local Hugging Face cache.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    tok_limit = None if args.tokenize_limit < 0 else args.tokenize_limit
    tokenizer = DualModelTokenizer(local_files_only=args.local_tokenizers_only)

    collections_input: list[tuple[str, list[dict[str, Any]], int, Path]] = []
    for cname, fname in (
        ("medhallu", "medhallu_eval.jsonl"),
        ("pubmedqa", "pubmedqa_eval.jsonl"),
        ("medqa", "medqa_eval.jsonl"),
    ):
        recs, bad = _load_jsonl_safely(PROCESSED_ROOT / fname)
        collections_input.append((cname, recs, bad, OUT_ROOT / f"{cname}_preprocessed.jsonl"))

    who_records: list[dict[str, Any]] = []
    who_bad = 0
    if WHO_INDEX.exists():
        try:
            raw_who = json.loads(WHO_INDEX.read_text(encoding="utf-8"))
            for item in raw_who:
                if isinstance(item, dict):
                    who_records.append({"source": "who", "subset": "who_guidelines", **item})
                else:
                    who_bad += 1
        except json.JSONDecodeError:
            who_bad = 1
    collections_input.append(("who_guidelines", who_records, who_bad, OUT_ROOT / "who_preprocessed.jsonl"))

    summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer_config": {
            "sbert_model": tokenizer.sbert_model,
            "sbert_max_length": tokenizer.sbert_max_length,
            "nli_model": tokenizer.nli_model,
            "nli_max_length": tokenizer.nli_max_length,
        },
        "tokenizer_status": tokenizer.status,
        "collections": {},
        "normalization_probes": _build_synthetic_malformed_audit(),
        "examples": [],
    }

    for cname, recs, bad, out_file in collections_input:
        st, exs = _process_collection(cname, recs, bad, out_file, tokenizer, tokenize_limit=tok_limit)
        summary["collections"][cname] = st
        summary["examples"].extend(exs)

    # Refresh tokenizer_status after lazy load ran
    summary["tokenizer_status"] = tokenizer.status

    (OUT_ROOT / "preprocessing_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    REPORT_PATH.write_text(render_report(summary), encoding="utf-8")
    print(json.dumps({"summary_file": str(OUT_ROOT / "preprocessing_summary.json"), "report": str(REPORT_PATH), "tokenizer_status": summary["tokenizer_status"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
