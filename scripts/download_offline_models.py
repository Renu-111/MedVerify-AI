"""Download and cache open-source offline multilingual models for MedVerify-AI.

Models:
- Translation: facebook/nllb-200-distilled-600M (MIT license, ~2.46 GB)
- Speech Recognition (ASR): openai/whisper-base (MIT license, ~290 MB)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from transformers import AutoModelForSeq2SeqLM, AutoModelForSpeechSeq2Seq, AutoProcessor, AutoTokenizer

DEFAULT_NLLB = os.getenv("OFFLINE_NLLB_MODEL", "facebook/nllb-200-distilled-600M")
DEFAULT_WHISPER = os.getenv("OFFLINE_WHISPER_MODEL", "openai/whisper-base")


def main() -> int:
    print(f"Downloading / verifying Whisper ASR model: {DEFAULT_WHISPER} ...")
    AutoProcessor.from_pretrained(DEFAULT_WHISPER)
    AutoModelForSpeechSeq2Seq.from_pretrained(DEFAULT_WHISPER)
    print("Whisper ASR ready in local Hugging Face cache.")

    print(f"Downloading / verifying NLLB-200 translation model: {DEFAULT_NLLB} ...")
    AutoTokenizer.from_pretrained(DEFAULT_NLLB)
    AutoModelForSeq2SeqLM.from_pretrained(DEFAULT_NLLB)
    print("NLLB-200 translation model ready in local Hugging Face cache.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
