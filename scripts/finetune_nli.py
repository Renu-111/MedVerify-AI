"""CPU-friendly medical NLI fine-tuning script for cross-encoder/nli-deberta-v3-small.

Reads leakage-free 3-class pairs from `datasets/nli_finetune/{train,val}.jsonl`,
fine-tunes the pretrained `cross-encoder/nli-deberta-v3-small` model with small
micro-batches + gradient accumulation to fit constrained CPU/RAM resources, and
saves the best checkpoint (by validation macro-F1), training config, label
mappings, and training history under `models/nli-deberta-v3-small-medverify/`.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "datasets" / "nli_finetune"
MODEL_OUT_DIR = PROJECT_ROOT / "models" / "nli-deberta-v3-small-medverify"
BASE_MODEL = "cross-encoder/nli-deberta-v3-small"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("finetune_nli")


class NLIPairDataset(Dataset):
    """Lightweight dataset holding tokenized NLI pairs."""

    def __init__(self, rows: list[dict[str, Any]], tokenizer, max_length: int = 256) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        return {
            "premise": r["premise"],
            "hypothesis": r["hypothesis"],
            "label": int(r["label"]),
        }


def make_collate_fn(tokenizer, max_length: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        premises = [b["premise"] for b in batch]
        hypotheses = [b["hypothesis"] for b in batch]
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        enc = tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = labels
        return enc

    return collate


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def evaluate_nli(model, dataloader: DataLoader, device: str, id2label: dict[int, str]) -> dict[str, Any]:
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            total_loss += float(outputs.loss.item())
            n_batches += 1
            preds = torch.argmax(outputs.logits, dim=-1).cpu().tolist()
            labels = batch["labels"].cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels)

    acc = float(accuracy_score(all_labels, all_preds))
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    per_class = classification_report(
        all_labels,
        all_preds,
        labels=[0, 1, 2],
        target_names=[id2label[0], id2label[1], id2label[2]],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2]).tolist()
    return {
        "loss": round(total_loss / max(1, n_batches), 4),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class_f1": {
            id2label[i]: round(float(per_class[id2label[i]]["f1-score"]), 4)
            for i in (0, 1, 2)
        },
        "per_class_precision": {
            id2label[i]: round(float(per_class[id2label[i]]["precision"]), 4)
            for i in (0, 1, 2)
        },
        "per_class_recall": {
            id2label[i]: round(float(per_class[id2label[i]]["recall"]), 4)
            for i in (0, 1, 2)
        },
        "confusion_matrix": cm,
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune cross-encoder/nli-deberta-v3-small on medical NLI.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    os.environ.setdefault("HF_HUB_OFFLINE", "1" if args.local_files_only else "0")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 4))

    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    val_rows = load_jsonl(DATA_DIR / "val.jsonl")
    logger.info("Loaded NLI splits: train=%d, val=%d, device=%s", len(train_rows), len(val_rows), device)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=args.local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, local_files_only=args.local_files_only)

    # Freeze the 128k-vocab embedding table and bottom 2 encoder layers so AdamW fits
    # comfortably within constrained CPU RAM (~0.8 GB free) without disk paging.
    for name, param in model.named_parameters():
        if name.startswith("deberta.embeddings.") or name.startswith("deberta.encoder.layer.0.") or name.startswith("deberta.encoder.layer.1."):
            param.requires_grad = False

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info("Trainable parameters: %d / %d (%.1f%%)", trainable_params, total_params, 100.0 * trainable_params / total_params)
    model.to(device)

    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    label2id = {v: k for k, v in id2label.items()}
    logger.info("Model label mapping: %s", id2label)

    collate_fn = make_collate_fn(tokenizer, args.max_length)
    train_loader = DataLoader(NLIPairDataset(train_rows, tokenizer, args.max_length), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(NLIPairDataset(val_rows, tokenizer, args.max_length), batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_fn, num_workers=0)

    total_opt_steps = (len(train_loader) // args.grad_accum) * args.epochs + args.epochs
    trainable_list = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_list, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_opt_steps)),
        num_training_steps=max(1, total_opt_steps),
    )

    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []

    # Epoch 0 baseline validation metrics (before fine-tuning)
    t_start = time.time()
    val0 = evaluate_nli(model, val_loader, device, id2label)
    logger.info("Epoch 0 (zero-shot) val: acc=%.4f macro_f1=%.4f per_class=%s", val0["accuracy"], val0["macro_f1"], val0["per_class_f1"])
    history.append({"epoch": 0, "train_loss": None, **val0, "elapsed_sec": round(time.time() - t_start, 2)})

    best_macro_f1 = -1.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / args.grad_accum
            loss.backward()
            running_loss += float(outputs.loss.item())

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % 50 == 0 or step == len(train_loader):
                logger.info(
                    "Epoch %d/%d | step %d/%d | avg_train_loss=%.4f",
                    epoch,
                    args.epochs,
                    step,
                    len(train_loader),
                    running_loss / step,
                )

        avg_train_loss = round(running_loss / max(1, len(train_loader)), 4)
        val_metrics = evaluate_nli(model, val_loader, device, id2label)
        ep_time = round(time.time() - ep_start, 2)
        logger.info(
            "Epoch %d/%d done in %.1fs | train_loss=%.4f | val_loss=%.4f | val_acc=%.4f | val_macro_f1=%.4f | per_class=%s",
            epoch,
            args.epochs,
            ep_time,
            avg_train_loss,
            val_metrics["loss"],
            val_metrics["accuracy"],
            val_metrics["macro_f1"],
            val_metrics["per_class_f1"],
        )

        history.append({"epoch": epoch, "train_loss": avg_train_loss, **val_metrics, "elapsed_sec": ep_time})

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            model.save_pretrained(str(MODEL_OUT_DIR))
            tokenizer.save_pretrained(str(MODEL_OUT_DIR))
            logger.info("Saved best checkpoint (epoch=%d, val_macro_f1=%.4f) to %s", epoch, best_macro_f1, MODEL_OUT_DIR)

        gc.collect()

    config_payload = {
        "base_model": BASE_MODEL,
        "output_dir": str(MODEL_OUT_DIR),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "device": device,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "max_length": args.max_length,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "frozen_modules": ["deberta.embeddings", "deberta.encoder.layer.0", "deberta.encoder.layer.1"],
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_macro_f1,
    }
    (MODEL_OUT_DIR / "training_config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    (MODEL_OUT_DIR / "label_mapping.json").write_text(json.dumps({"id2label": id2label, "label2id": label2id}, indent=2), encoding="utf-8")
    (MODEL_OUT_DIR / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    logger.info("Fine-tuning complete. Best epoch=%d, val_macro_f1=%.4f", best_epoch, best_macro_f1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
