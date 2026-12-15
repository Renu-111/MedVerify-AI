"""Inspect all downloaded MedVerify AI datasets and WHO guidelines.

For each downloaded dataset, verifies local reloadability, inspects schema and
column types, counts records, missing values, and duplicate records, displays
label/difficulty distributions where applicable, and prints 5 sample records.
Optionally writes a verified Markdown report to `reports/dataset_report.md`.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict, load_from_disk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_ROOT = PROJECT_ROOT / "datasets"
REPORT_PATH = PROJECT_ROOT / "reports" / "dataset_report.md"

MEDHALLU_FOCUS_FIELDS = (
    "Question",
    "Knowledge",
    "Ground Truth",
    "Difficulty Level",
    "Hallucinated Answer",
    "Category of Hallucination",
)


def _normalize(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        return json.dumps(val.tolist(), sort_keys=True, ensure_ascii=False, default=str)
    if isinstance(val, (list, dict, tuple, set)):
        return json.dumps(val, sort_keys=True, ensure_ascii=False, default=str)
    return val


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, np.ndarray):
        return val.size == 0
    if isinstance(val, (list, tuple, dict, set)):
        return len(val) == 0
    if isinstance(val, float) and pd.isna(val):
        return True
    if isinstance(val, str) and value_is_empty(val):
        return True
    return False


def value_is_empty(val: str) -> bool:
    return val.strip() == ""


def _preview(val: Any, limit: int = 160) -> str:
    if isinstance(val, np.ndarray):
        val = val.tolist()
    txt = json.dumps(val, ensure_ascii=False, default=str) if isinstance(val, (dict, list)) else str(val)
    txt = " ".join(txt.split())
    return txt if len(txt) <= limit else txt[: limit - 3] + "..."


def _inspect_hf_split(split_name: str, ds: Dataset, samples: int = 5) -> dict[str, Any]:
    df = ds.to_pandas()
    missing = {col: int(df[col].map(_is_missing).sum()) for col in df.columns}
    hashable = df.apply(lambda s: s.map(_normalize))
    duplicates = int(hashable.duplicated().sum())

    distributions: dict[str, dict[str, int]] = {}
    for col in df.columns:
        lower = col.lower()
        if any(tok in lower for tok in ("label", "difficult", "decision", "category", "class", "level")):
            uniq = hashable[col].nunique(dropna=False)
            if uniq <= 25:
                vc = hashable[col].value_counts(dropna=False)
                distributions[col] = {str(k): int(v) for k, v in vc.items()}

    sample_rows = []
    for i in range(min(samples, len(ds))):
        row = ds[i]
        sample_rows.append({col: _preview(row[col]) for col in ds.column_names})

    return {
        "split": split_name,
        "num_records": len(ds),
        "columns": list(ds.column_names),
        "dtypes": {k: str(v) for k, v in ds.features.items()},
        "missing_values": missing,
        "duplicate_records": duplicates,
        "distributions": distributions,
        "medhallu_key_fields_present": {f: (f in ds.column_names) for f in MEDHALLU_FOCUS_FIELDS},
        "samples": sample_rows,
    }


def inspect_hf_directory(name: str, path: Path, samples: int = 5) -> dict[str, Any]:
    info: dict[str, Any] = {"name": name, "path": str(path), "loaded": False}
    if not path.exists() or not any(path.iterdir()):
        info["error"] = "Directory missing or empty."
        return info
    if not ((path / "dataset_info.json").exists() or (path / "dataset_dict.json").exists()):
        info["error"] = "No Hugging Face dataset_info.json or dataset_dict.json found."
        return info

    try:
        obj = load_from_disk(str(path))
        if isinstance(obj, DatasetDict):
            info["splits"] = [_inspect_hf_split(s, d, samples=samples) for s, d in obj.items()]
            info["total_records"] = sum(s["num_records"] for s in info["splits"])
            info["loaded"] = True
        elif isinstance(obj, Dataset):
            info["splits"] = [_inspect_hf_split("default", obj, samples=samples)]
            info["total_records"] = len(obj)
            info["loaded"] = True
        else:
            info["loaded"] = False
            info["error"] = f"Unexpected type: {type(obj)}"
    except Exception as exc:
        info["loaded"] = False
        info["error"] = str(exc)
    return info


def inspect_pubmedqa_json(path: Path, samples: int = 5) -> dict[str, Any]:
    info: dict[str, Any] = {"name": "pubmedqa/github_official/ori_pqal.json", "path": str(path), "loaded": False}
    if not path.exists():
        info["error"] = "File not found."
        return info
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        info["loaded"] = True
        info["total_records"] = len(raw)
        keys = list(raw.keys())
        all_fields: list[str] = []
        if keys and isinstance(raw[keys[0]], dict):
            all_fields = list(raw[keys[0]].keys())
        info["columns"] = all_fields
        df = pd.DataFrame.from_dict(raw, orient="index")
        info["missing_values"] = {col: int(df[col].map(_is_missing).sum()) for col in df.columns}
        if "final_decision" in df.columns:
            info["final_decision_distribution"] = {str(k): int(v) for k, v in df["final_decision"].value_counts(dropna=False).items()}
        info["samples"] = [
            {"pmid": k, **{f: _preview(raw[k].get(f)) for f in all_fields}}
            for k in keys[:samples]
        ]
    except Exception as exc:
        info["error"] = str(exc)
    return info


def inspect_who_guidelines(path: Path, samples: int = 5) -> dict[str, Any]:
    index_file = path / "guidelines_index.json"
    info: dict[str, Any] = {"name": "who_guidelines", "path": str(index_file), "loaded": False}
    if not index_file.exists():
        info["error"] = "guidelines_index.json not found."
        return info
    try:
        docs = json.loads(index_file.read_text(encoding="utf-8"))
        info["loaded"] = True
        info["total_documents"] = len(docs)
        info["columns"] = list(docs[0].keys()) if docs else []
        info["samples"] = [
            {
                "id": d.get("id"),
                "title": _preview(d.get("title"), 100),
                "publication_date": d.get("publication_date"),
                "url": d.get("url"),
                "text_chars": len(d.get("extracted_text", "")),
            }
            for d in docs[:samples]
        ]
    except Exception as exc:
        info["error"] = str(exc)
    return info


def _read_status_json(path: Path) -> dict[str, Any] | None:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def print_inspection(results: dict[str, Any]) -> None:
    for section, item in results["datasets"].items():
        print("=" * 80)
        print(f"SECTION: {section}")
        if item.get("source_status"):
            print(f"Official Source: {item['source_status'].get('official_source') or item['source_status'].get('official_url')}")
        for sub in item.get("entries", []):
            print(f"\n  [{sub['name']}] loaded={sub.get('loaded')}")
            if not sub.get("loaded"):
                print(f"    Status/Error: {sub.get('error')}")
                continue
            if "total_records" in sub:
                print(f"    Total Records: {sub['total_records']}")
            if "total_documents" in sub:
                print(f"    Total Documents: {sub['total_documents']}")
            for sp in sub.get("splits", []):
                print(f"    Split '{sp['split']}': {sp['num_records']} records | duplicates={sp['duplicate_records']}")
                print(f"      Columns: {sp['columns']}")
                print(f"      Types:   {sp['dtypes']}")
                print(f"      Missing: {sp['missing_values']}")
                if sp.get("distributions"):
                    print(f"      Distributions: {sp['distributions']}")
                print(f"      Sample {len(sp['samples'])} records:")
                for idx, row in enumerate(sp["samples"], 1):
                    print(f"        #{idx}: {row}")
            if "samples" in sub and "splits" not in sub:
                print(f"    Columns: {sub.get('columns')}")
                for idx, row in enumerate(sub["samples"], 1):
                    print(f"      #{idx}: {row}")


def render_markdown_report(results: dict[str, Any]) -> str:
    lines = [
        "# MedVerify AI — Dataset & Evidence Inspection Report",
        "",
        f"Generated: `{results['inspected_at']}`",
        "",
    ]
    for section, item in results["datasets"].items():
        lines.append(f"## {section}")
        status = item.get("source_status") or {}
        if status.get("official_source"):
            lines.append(f"- **Official Source**: {status['official_source']}")
        if status.get("official_url"):
            lines.append(f"- **Official URL**: {status['official_url']}")
        if status.get("huggingface_source"):
            lines.append(f"- **Hugging Face Mirror**: {status['huggingface_source']}")

        for sub in item.get("entries", []):
            lines.append(f"### `{sub['name']}`")
            if not sub.get("loaded"):
                lines.append(f"- **Status**: Not loaded (`{sub.get('error')}`)")
                lines.append("")
                continue
            if "total_records" in sub:
                lines.append(f"- **Total Records**: `{sub['total_records']}`")
            if "total_documents" in sub:
                lines.append(f"- **Total Documents**: `{sub['total_documents']}`")
            for sp in sub.get("splits", []):
                lines.append(f"- **Split `{sp['split']}`**: `{sp['num_records']}` records, `{sp['duplicate_records']}` duplicates")
                lines.append(f"  - Columns: `{sp['columns']}`")
                lines.append(f"  - Types: `{sp['dtypes']}`")
                lines.append(f"  - Missing values: `{sp['missing_values']}`")
                if sp.get("distributions"):
                    lines.append(f"  - Distributions: `{sp['distributions']}`")
                if sp.get("samples"):
                    lines.append(f"  - Sample records (`{sp['split']}`, up to {len(sp['samples'])}):")
                    lines.append("```json")
                    lines.append(json.dumps(sp["samples"], indent=2, ensure_ascii=False))
                    lines.append("```")
            if sub.get("samples"):
                lines.append("- **Sample records (up to 5)**:")
                lines.append("```json")
                lines.append(json.dumps(sub["samples"], indent=2, ensure_ascii=False))
                lines.append("```")
            lines.append("")
    return "\n".join(lines)


def collect_inspection(samples: int = 5) -> dict[str, Any]:
    medhallu_entries = [
        inspect_hf_directory("medhallu/pqa_artificial", DATASETS_ROOT / "medhallu" / "pqa_artificial", samples=samples),
        inspect_hf_directory("medhallu/pqa_labeled", DATASETS_ROOT / "medhallu" / "pqa_labeled", samples=samples),
    ]

    pubmedqa_entries = [
        inspect_pubmedqa_json(DATASETS_ROOT / "pubmedqa" / "github_official" / "ori_pqal.json", samples=samples),
    ]
    for sub in ("pqa_labeled", "pqa_unlabeled", "pqa_artificial"):
        sub_dir = DATASETS_ROOT / "pubmedqa" / sub
        if sub_dir.exists():
            pubmedqa_entries.append(inspect_hf_directory(f"pubmedqa/{sub}", sub_dir, samples=samples))

    medqa_entries = [
        inspect_hf_directory("medqa/medqa_usmle", DATASETS_ROOT / "medqa" / "medqa_usmle", samples=samples),
    ]
    who_entries = [
        inspect_who_guidelines(DATASETS_ROOT / "who_guidelines", samples=samples),
    ]

    return {
        "inspected_at": datetime.now(timezone.utc).isoformat(),
        "datasets": {
            "MedHallu": {
                "source_status": _read_status_json(DATASETS_ROOT / "medhallu" / "source_status.json"),
                "entries": medhallu_entries,
            },
            "PubMedQA": {
                "source_status": _read_status_json(DATASETS_ROOT / "pubmedqa" / "source_status.json"),
                "entries": pubmedqa_entries,
            },
            "MedQA": {
                "source_status": _read_status_json(DATASETS_ROOT / "medqa" / "source_status.json"),
                "entries": medqa_entries,
            },
            "WHO Guidelines": {
                "source_status": _read_status_json(DATASETS_ROOT / "who_guidelines" / "source_status.json"),
                "entries": who_entries,
            },
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect downloaded MedVerify AI datasets.")
    parser.add_argument("--samples", type=int, default=5, help="Sample records per split (default: 5).")
    parser.add_argument("--write-report", action="store_true", help="Write report to reports/dataset_report.md.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results = collect_inspection(samples=args.samples)
    print_inspection(results)
    if args.write_report:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(render_markdown_report(results), encoding="utf-8")
        print(f"\nReport written to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
