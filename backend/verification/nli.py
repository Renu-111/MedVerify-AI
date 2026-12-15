"""Pretrained/fine-tuned Natural Language Inference (NLI) model loader."""

from __future__ import annotations

import os
from pathlib import Path

_nli = None
DEFAULT_BASE_NLI = "cross-encoder/nli-deberta-v3-small"
FINETUNED_NLI_DIR = Path(__file__).resolve().parents[2] / "models" / "nli-deberta-v3-small-medverify"


def resolve_nli_model_path() -> str:
    """Return NLI_MODEL env override, else fine-tuned local checkpoint if present, else base model."""
    override = os.getenv("NLI_MODEL", "").strip()
    if override:
        return override
    if (FINETUNED_NLI_DIR / "model.safetensors").exists() and (FINETUNED_NLI_DIR / "config.json").exists():
        return str(FINETUNED_NLI_DIR)
    return DEFAULT_BASE_NLI


def load_nli():
    """Load Hugging Face NLI pipeline if transformers is available, else False."""
    global _nli
    if _nli is None:
        model_path = resolve_nli_model_path()
        try:
            from transformers import pipeline

            try:
                _nli = pipeline(
                    "text-classification",
                    model=model_path,
                    top_k=None,
                    model_kwargs={"local_files_only": True},
                )
            except Exception:
                _nli = pipeline(
                    "text-classification",
                    model=model_path,
                    top_k=None,
                )
        except Exception:
            _nli = False
    return _nli
