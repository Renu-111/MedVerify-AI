"""Tokenizer preparation for Sentence Transformers and NLI models."""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_SBERT_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DEFAULT_NLI_MODEL = os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-small")


class DualModelTokenizer:
    """Prepare tokenized inputs for Sentence Transformers and NLI cross-encoders."""

    def __init__(
        self,
        sbert_model: str = DEFAULT_SBERT_MODEL,
        nli_model: str = DEFAULT_NLI_MODEL,
        sbert_max_length: int = 256,
        nli_max_length: int = 512,
        local_files_only: bool = False,
    ) -> None:
        self.sbert_model = sbert_model
        self.nli_model = nli_model
        self.sbert_max_length = sbert_max_length
        self.nli_max_length = nli_max_length
        self.local_files_only = local_files_only
        self._sbert_tok = None
        self._nli_tok = None
        self.status: dict[str, Any] = {
            "sbert_tokenizer": "unloaded",
            "nli_tokenizer": "unloaded",
        }

    def _load_tokenizer(self, model_name: str, key: str):
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(model_name, local_files_only=self.local_files_only)
            self.status[key] = f"loaded:{tok.__class__.__name__}"
            return tok
        except Exception as exc:
            self.status[key] = f"fallback_whitespace:{exc}"
            logger.warning("Could not load Hugging Face tokenizer '%s': %s", model_name, exc)
            return False

    @property
    def sbert_tokenizer(self):
        if self._sbert_tok is None:
            self._sbert_tok = self._load_tokenizer(self.sbert_model, "sbert_tokenizer")
        return self._sbert_tok

    @property
    def nli_tokenizer(self):
        if self._nli_tok is None:
            self._nli_tok = self._load_tokenizer(self.nli_model, "nli_tokenizer")
        return self._nli_tok

    def encode_sbert(self, text: str) -> dict[str, Any]:
        """Tokenize a claim or evidence passage for Sentence Transformers."""
        tok = self.sbert_tokenizer
        if tok:
            full = tok(text, truncation=False, add_special_tokens=True)
            encoded = tok(
                text,
                truncation=True,
                max_length=self.sbert_max_length,
                padding=False,
                return_attention_mask=True,
            )
            full_len = len(full["input_ids"])
            return {
                "model": self.sbert_model,
                "tokenizer_mode": "huggingface",
                "text": text,
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "token_count": len(encoded["input_ids"]),
                "untruncated_token_count": full_len,
                "truncated": full_len > self.sbert_max_length,
            }

        tokens = text.split()
        return {
            "model": self.sbert_model,
            "tokenizer_mode": "whitespace_fallback",
            "text": text,
            "tokens": tokens[: self.sbert_max_length],
            "token_count": min(len(tokens), self.sbert_max_length),
            "untruncated_token_count": len(tokens),
            "truncated": len(tokens) > self.sbert_max_length,
        }

    def encode_nli_pair(self, premise: str, hypothesis: str) -> dict[str, Any]:
        """Tokenize a (premise=evidence, hypothesis=claim) pair for NLI cross-encoder."""
        tok = self.nli_tokenizer
        if tok:
            full = tok(premise, hypothesis, truncation=False, add_special_tokens=True)
            encoded = tok(
                premise,
                hypothesis,
                truncation=True,
                max_length=self.nli_max_length,
                padding=False,
                return_attention_mask=True,
            )
            full_len = len(full["input_ids"])
            out: dict[str, Any] = {
                "model": self.nli_model,
                "tokenizer_mode": "huggingface",
                "premise": premise,
                "hypothesis": hypothesis,
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "token_count": len(encoded["input_ids"]),
                "untruncated_token_count": full_len,
                "truncated": full_len > self.nli_max_length,
            }
            if "token_type_ids" in encoded:
                out["token_type_ids"] = encoded["token_type_ids"]
            return out

        p_toks = premise.split()
        h_toks = hypothesis.split()
        total = len(p_toks) + len(h_toks)
        return {
            "model": self.nli_model,
            "tokenizer_mode": "whitespace_fallback",
            "premise": premise,
            "hypothesis": hypothesis,
            "token_count": min(total, self.nli_max_length),
            "untruncated_token_count": total,
            "truncated": total > self.nli_max_length,
        }
