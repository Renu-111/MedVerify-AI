"""Download and verify MedVerify AI datasets and WHO guideline evidence.

Downloads into `datasets/`:
1. MedHallu (`UTAustin-AIHealth/MedHallu`: `pqa_artificial`, `pqa_labeled`)
2. PubMedQA (`https://github.com/pubmedqa/pubmedqa` + Hugging Face `qiaojin/PubMedQA`)
3. MedQA (`https://github.com/jind11/MedQA` official check + accessible mirror check)
4. WHO Guidelines (`https://www.who.int/publications/guidelines`)

Saves original datasets untouched and records source URLs, licenses, and
availability diagnostics for every source.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from datasets import Dataset, DatasetDict, DownloadConfig, get_dataset_config_names, load_dataset, load_dataset_builder, load_from_disk
from huggingface_hub import HfApi
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.evidence_retrieval.who_guidelines import collect_who_guidelines

DATASETS_ROOT = PROJECT_ROOT / "datasets"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("medverify_downloader")


def _summarize_hf_dataset(ds: Dataset | DatasetDict) -> tuple[int, dict[str, int], list[str]]:
    if isinstance(ds, DatasetDict):
        split_counts = {k: len(v) for k, v in ds.items()}
        first = next(iter(ds.values()))
        return sum(split_counts.values()), split_counts, list(first.column_names)
    return len(ds), {"default": len(ds)}, list(ds.column_names)


def _is_valid_hf_disk_dir(target_dir: Path) -> bool:
    if not target_dir.exists() or not any(target_dir.iterdir()):
        return False
    if not ((target_dir / "dataset_info.json").exists() or (target_dir / "dataset_dict.json").exists()):
        return False
    try:
        reloaded = load_from_disk(str(target_dir))
        total, _, _ = _summarize_hf_dataset(reloaded)
        return total > 0
    except Exception:
        return False


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _download_hf_subset(
    repo_id: str,
    config_name: str | None,
    target_dir: Path,
    force: bool = False,
    max_retries: int = 3,
) -> dict[str, Any]:
    target_dir.mkdir(parents=True, exist_ok=True)
    if not force and _is_valid_hf_disk_dir(target_dir):
        reloaded = load_from_disk(str(target_dir))
        total, splits, cols = _summarize_hf_dataset(reloaded)
        logger.info("Skipping %s (%s): already saved at %s (%d rows)", repo_id, config_name, target_dir, total)
        return {"status": "cached", "rows": total, "splits": splits, "columns": cols}

    dl_config = DownloadConfig(resume_download=True, max_retries=max_retries)
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            logger.info("Downloading %s [%s] (attempt %d/%d)...", repo_id, config_name, attempt, max_retries)
            ds = load_dataset(repo_id, name=config_name, download_config=dl_config) if config_name else load_dataset(repo_id, download_config=dl_config)
            ds.save_to_disk(str(target_dir))
            reloaded = load_from_disk(str(target_dir))
            total, splits, cols = _summarize_hf_dataset(reloaded)
            if total == 0:
                raise RuntimeError("Saved dataset reloaded with 0 rows.")
            logger.info("Verified %s [%s]: %d rows, splits=%s", repo_id, config_name, total, splits)
            return {"status": "downloaded", "rows": total, "splits": splits, "columns": cols}
        except Exception as exc:
            last_err = exc
            logger.warning("Attempt %d failed for %s [%s]: %s", attempt, repo_id, config_name, exc)
            if attempt < max_retries:
                time.sleep(3 * attempt)

    return {"status": "failed", "error": str(last_err)}


def _inspect_hf_repo_metadata(repo_id: str) -> dict[str, Any]:
    try:
        info = HfApi().dataset_info(repo_id)
        card_data = getattr(info, "card_data", None)
        license_val = getattr(card_data, "license", None) if card_data else None
        return {
            "repo_id": repo_id,
            "url": f"https://huggingface.co/datasets/{repo_id}",
            "license": license_val,
            "tags": list(getattr(info, "tags", []) or [])[:15],
            "last_modified": str(getattr(info, "last_modified", "")),
        }
    except Exception as exc:
        return {"repo_id": repo_id, "error": str(exc)}


def download_medhallu(force: bool = False) -> dict[str, Any]:
    repo_id = "UTAustin-AIHealth/MedHallu"
    base_dir = DATASETS_ROOT / "medhallu"
    base_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "dataset": "MedHallu",
        "official_source": f"https://huggingface.co/datasets/{repo_id}",
        "metadata": _inspect_hf_repo_metadata(repo_id),
        "subsets": {},
    }

    try:
        available = get_dataset_config_names(repo_id)
        result["available_configs"] = available
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"Failed to inspect MedHallu configs: {exc}"
        _save_json(base_dir / "source_status.json", result)
        return result

    for subset in ("pqa_artificial", "pqa_labeled"):
        if subset not in available:
            result["subsets"][subset] = {"status": "missing_config", "available": available}
            continue
        result["subsets"][subset] = _download_hf_subset(repo_id, subset, base_dir / subset, force=force)

    _save_json(base_dir / "source_status.json", result)
    return result


def download_pubmedqa(force: bool = False, include_artificial: bool = False) -> dict[str, Any]:
    base_dir = DATASETS_ROOT / "pubmedqa"
    raw_gh_dir = base_dir / "github_official"
    raw_gh_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {
        "dataset": "PubMedQA",
        "official_source": "https://github.com/pubmedqa/pubmedqa",
        "huggingface_source": "https://huggingface.co/datasets/qiaojin/PubMedQA",
        "github_files": {},
        "hf_subsets": {},
    }

    # 1. Official GitHub files (PQA-L JSON + test ground truth + LICENSE)
    gh_targets = {
        "LICENSE": "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/LICENSE",
        "ori_pqal.json": "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json",
        "test_ground_truth.json": "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/test_ground_truth.json",
    }
    for fname, url in gh_targets.items():
        dest = raw_gh_dir / fname
        if dest.exists() and dest.stat().st_size > 0 and not force:
            result["github_files"][fname] = {"status": "cached", "bytes": dest.stat().st_size, "url": url}
            continue
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            result["github_files"][fname] = {"status": "downloaded", "bytes": len(resp.content), "url": url}
        except Exception as exc:
            result["github_files"][fname] = {"status": "failed", "error": str(exc), "url": url}

    # 2. Hugging Face qiaojin/PubMedQA (PQA-L, PQA-U, and optional PQA-A)
    hf_repo = "qiaojin/PubMedQA"
    result["hf_metadata"] = _inspect_hf_repo_metadata(hf_repo)
    try:
        configs = get_dataset_config_names(hf_repo)
        result["available_hf_configs"] = configs
        target_configs = ["pqa_labeled", "pqa_unlabeled"]
        if include_artificial:
            target_configs.append("pqa_artificial")

        for cfg in configs:
            if cfg not in target_configs:
                try:
                    builder = load_dataset_builder(hf_repo, cfg)
                    result["hf_subsets"][cfg] = {
                        "status": "skipped_large_optional",
                        "download_size_bytes": getattr(builder.info, "download_size", None),
                        "splits": {k: v.num_examples for k, v in (builder.info.splits or {}).items()},
                    }
                except Exception as exc:
                    result["hf_subsets"][cfg] = {"status": "skipped", "note": str(exc)}
                continue
            result["hf_subsets"][cfg] = _download_hf_subset(hf_repo, cfg, base_dir / cfg, force=force)
    except Exception as exc:
        result["hf_error"] = str(exc)

    _save_json(base_dir / "source_status.json", result)
    return result


def download_medqa(force: bool = False) -> dict[str, Any]:
    """Check official jind11/MedQA repository and download publicly accessible subset."""
    base_dir = DATASETS_ROOT / "medqa"
    gh_dir = base_dir / "github_official"
    gh_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {
        "dataset": "MedQA",
        "official_source": "https://github.com/jind11/MedQA",
        "github_files": {},
        "download": {},
    }

    # Fetch official GitHub README & LICENSE to verify official links/license
    for fname, url in {
        "LICENSE": "https://raw.githubusercontent.com/jind11/MedQA/master/LICENSE",
        "README.md": "https://raw.githubusercontent.com/jind11/MedQA/master/README.md",
    }.items():
        dest = gh_dir / fname
        try:
            resp = requests.get(url, timeout=20)
            if resp.status_code == 200:
                dest.write_bytes(resp.content)
                result["github_files"][fname] = {"status": "downloaded", "bytes": len(resp.content), "url": url}
            else:
                result["github_files"][fname] = {"status": f"http_{resp.status_code}", "url": url}
        except Exception as exc:
            result["github_files"][fname] = {"status": "failed", "error": str(exc), "url": url}

    # Check publicly accessible Hugging Face releases of MedQA (USMLE)
    candidate_repos = [
        ("bigbio/med_qa", "med_qa_en_4options_source"),
        ("GBaker/MedQA-USMLE-4-options", None),
    ]
    downloaded = False
    attempts: list[dict[str, Any]] = []
    for repo_id, cfg in candidate_repos:
        try:
            meta = _inspect_hf_repo_metadata(repo_id)
            if "error" in meta:
                attempts.append({"repo_id": repo_id, "config": cfg, "error": meta["error"]})
                continue
            dl_info = _download_hf_subset(repo_id, cfg, base_dir / "medqa_usmle", force=force)
            attempts.append({"repo_id": repo_id, "config": cfg, "metadata": meta, "result": dl_info})
            if dl_info.get("status") in {"downloaded", "cached"}:
                result["download"] = {
                    "status": dl_info["status"],
                    "source_repo": repo_id,
                    "config": cfg,
                    "metadata": meta,
                    **dl_info,
                }
                downloaded = True
                break
        except Exception as exc:
            attempts.append({"repo_id": repo_id, "config": cfg, "error": str(exc)})

    if not downloaded:
        result["download"] = {
            "status": "unavailable",
            "reason": (
                "Official jind11/MedQA repository hosts data_clean.zip via Google Drive "
                "(requires manual/interactive Drive download) and candidate Hugging Face "
                "mirrors were unreachable or failed."
            ),
            "attempts": attempts,
        }
    else:
        result["attempts"] = attempts

    _save_json(base_dir / "source_status.json", result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download MedHallu, PubMedQA, MedQA, and WHO guidelines.")
    parser.add_argument("--force", action="store_true", help="Force re-download even if cached locally.")
    parser.add_argument(
        "--include-pqa-artificial",
        action="store_true",
        help="Also download the large PubMedQA PQA-A (~211k rows) subset.",
    )
    parser.add_argument(
        "--who-max-docs",
        type=int,
        default=12,
        help="Maximum WHO guideline items to retrieve (default: 12).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=("medhallu", "pubmedqa", "medqa", "who"),
        default=["medhallu", "pubmedqa", "medqa", "who"],
        help="Select specific sources to download.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources": {},
    }

    steps = []
    if "medhallu" in args.only:
        steps.append(("medhallu", lambda: download_medhallu(force=args.force)))
    if "pubmedqa" in args.only:
        steps.append(("pubmedqa", lambda: download_pubmedqa(force=args.force, include_artificial=args.include_pqa_artificial)))
    if "medqa" in args.only:
        steps.append(("medqa", lambda: download_medqa(force=args.force)))
    if "who" in args.only:
        steps.append(("who_guidelines", lambda: collect_who_guidelines(DATASETS_ROOT / "who_guidelines", max_docs=args.who_max_docs)))

    with tqdm(steps, desc="Downloading Sources", unit="source") as bar:
        for name, fn in bar:
            bar.set_postfix_str(name)
            summary["sources"][name] = fn()

    _save_json(DATASETS_ROOT / "download_summary.json", summary)
    logger.info("Download summary written to %s", DATASETS_ROOT / "download_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
