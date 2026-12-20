#!/usr/bin/env python3
"""Fine-tune a compact pretrained Transformer for Task 4 meeting-role classification.

The supplied data pack stores the authoritative splits as:
  data/meetings/train.jsonl
  data/meetings/dev.jsonl
  data/meetings/public_eval.jsonl
Each JSONL row contains meeting metadata and offset-annotated spans; the source
transcript is a sibling .txt file referenced by source_file. This script reads
those files directly and preserves meeting-level split boundaries.

Usage:
  pip install -r requirements-pretrained.txt
  export VAIDH_DATA_ROOT=/path/to/Applied_AI_Student_Pack
  python3 scripts/train_pretrained_meeting.py --model prajjwal1/bert-tiny --epochs 6

The public_eval split is evaluated only after model selection on dev. The first
public_eval score is the pretrained encoder with its newly initialized task
classification head; the final score is the same model after fine-tuning.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vaidh.config import MODELS_DIR, OUTPUTS_DIR, get_data_root, load_label_schema  # noqa: E402


def _load_split_spans(data_root: Path, split_name: str, label2id: dict[str, int]) -> list[dict[str, Any]]:
    """Read the provided split JSONL and source text; verify offsets and context."""
    split_path = data_root / "data" / "meetings" / split_name
    if not split_path.is_file():
        raise FileNotFoundError(f"Required split manifest not found: {split_path}")

    rows: list[dict[str, Any]] = []
    seen_meetings: set[str] = set()
    for line_no, line in enumerate(split_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        meeting = json.loads(line)
        meeting_id = meeting["meeting_id"]
        if meeting_id in seen_meetings:
            raise ValueError(f"Duplicate meeting_id {meeting_id!r} in {split_name}:{line_no}")
        seen_meetings.add(meeting_id)
        if meeting.get("split") != split_name.removesuffix(".jsonl"):
            raise ValueError(
                f"Split mismatch for {meeting_id}: manifest={meeting.get('split')!r}, file={split_name!r}"
            )

        source_path = data_root / meeting["source_file"]
        if not source_path.is_file():
            raise FileNotFoundError(f"Transcript missing for {meeting_id}: {source_path}")
        source_text = source_path.read_text(encoding="utf-8")
        spans = meeting.get("spans", [])
        for i, span in enumerate(spans):
            start, end = int(span["offset_start"]), int(span["offset_end"])
            if start < 0 or end < start or end > len(source_text):
                raise ValueError(f"Invalid transcript offsets for {meeting_id}/{span.get('span_id')}")
            if source_text[start:end] != span["text"]:
                raise ValueError(f"Transcript text/offset mismatch for {meeting_id}/{span.get('span_id')}")
            label = span["label"]
            if label not in label2id:
                raise ValueError(f"Unknown role label {label!r} in {meeting_id}/{span.get('span_id')}")

            prev_span = spans[i - 1] if i > 0 else None
            next_span = spans[i + 1] if i + 1 < len(spans) else None
            prev_text = f"{prev_span['speaker']}: {prev_span['text']}" if prev_span else "[START OF MEETING]"
            next_text = f"{next_span['speaker']}: {next_span['text']}" if next_span else "[END OF MEETING]"
            current_text = f"{span['speaker']}: {span['text']}"
            context_text = (
                f"Previous span: {prev_text}\n"
                f"Current span: {current_text}\n"
                f"Next span: {next_text}"
            )
            rows.append({
                "text": context_text,
                "label": label2id[label],
                "gold_label": label,
                "meeting_id": meeting_id,
                "source_file": meeting["source_file"],
                "meeting_date": meeting.get("meeting_date"),
                "span_id": span["span_id"],
                "turn_id": span["turn_id"],
                "speaker": span["speaker"],
                "offset_start": start,
                "offset_end": end,
                "span_text": span["text"],
            })
    return rows


def _metrics(golds: list[int], preds: list[int], labels: list[str]) -> dict[str, Any]:
    per_class = []
    for idx, label in enumerate(labels):
        tp = sum(1 for g, p in zip(golds, preds) if g == idx and p == idx)
        fp = sum(1 for g, p in zip(golds, preds) if g != idx and p == idx)
        fn = sum(1 for g, p in zip(golds, preds) if g == idx and p != idx)
        support = sum(1 for g in golds if g == idx)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({
            "label": label,
            "support": support,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        })
    macro_f1 = float(np.mean([row["f1"] for row in per_class])) if per_class else 0.0
    accuracy = sum(1 for g, p in zip(golds, preds) if g == p) / max(len(golds), 1)
    return {
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(accuracy, 4),
        "total_spans": len(golds),
        "per_class": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="prajjwal1/bert-tiny", help="Hugging Face checkpoint id or local model path")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-files-only", action="store_true", help="Do not attempt a network download")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_len < 32 or args.lr <= 0:
        parser.error("epochs/batch-size must be positive, max-len >= 32, and lr > 0")

    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            f"Missing optional pretrained-training dependency: {exc}. "
            "Install with `pip install -r requirements-pretrained.txt`."
        ) from exc

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data_root = get_data_root()
    labels, label2id = load_label_schema(data_root)
    train_rows = _load_split_spans(data_root, "train.jsonl", label2id)
    dev_rows = _load_split_spans(data_root, "dev.jsonl", label2id)
    eval_rows = _load_split_spans(data_root, "public_eval.jsonl", label2id)

    meeting_counts = {}
    for name, rows in (("train", train_rows), ("dev", dev_rows), ("public_eval", eval_rows)):
        meeting_counts[name] = len({r["meeting_id"] for r in rows})
    if set(r["meeting_id"] for r in train_rows) & set(r["meeting_id"] for r in dev_rows):
        raise RuntimeError("Meeting ID overlap between train and dev splits")
    if set(r["meeting_id"] for r in train_rows) & set(r["meeting_id"] for r in eval_rows):
        raise RuntimeError("Meeting ID overlap between train and public_eval splits")
    if set(r["meeting_id"] for r in dev_rows) & set(r["meeting_id"] for r in eval_rows):
        raise RuntimeError("Meeting ID overlap between dev and public_eval splits")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)

    class SpanDataset(Dataset):
        def __init__(self, items: list[dict[str, Any]]):
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            row = self.items[idx]
            enc = tokenizer(
                row["text"],
                truncation=True,
                max_length=args.max_len,
                padding="max_length",
                return_tensors="pt",
            )
            return {
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "labels": torch.tensor(row["label"], dtype=torch.long),
            }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(labels),
        id2label={i: label for i, label in enumerate(labels)},
        label2id=label2id,
        local_files_only=args.local_files_only,
    ).to(device)

    train_gen = torch.Generator()
    train_gen.manual_seed(args.seed)
    train_loader = DataLoader(
        SpanDataset(train_rows), batch_size=args.batch_size, shuffle=True,
        generator=train_gen, num_workers=0,
    )
    dev_loader = DataLoader(SpanDataset(dev_rows), batch_size=args.batch_size, shuffle=False, num_workers=0)
    eval_loader = DataLoader(SpanDataset(eval_rows), batch_size=args.batch_size, shuffle=False, num_workers=0)

    def evaluate(loader: DataLoader, rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[int]]:
        model.eval()
        predictions: list[int] = []
        with torch.no_grad():
            for batch in loader:
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                predictions.extend(outputs.logits.argmax(dim=-1).cpu().tolist())
        golds = [row["label"] for row in rows]
        return _metrics(golds, predictions, labels), predictions

    # Evaluate pretrained backbone + freshly initialized classification head.
    initial_metrics, initial_predictions = evaluate(eval_loader, eval_rows)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_dev_f1 = -1.0
    best_state = None
    history: list[dict[str, Any]] = []
    train_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        batch_count = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            outputs.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(outputs.loss.detach().cpu().item())
            batch_count += 1
        dev_metrics, _ = evaluate(dev_loader, dev_rows)
        entry = {
            "epoch": epoch,
            "train_loss_mean": round(total_loss / max(batch_count, 1), 6),
            "dev_macro_f1": dev_metrics["macro_f1"],
            "dev_accuracy": dev_metrics["accuracy"],
            "batches": batch_count,
        }
        history.append(entry)
        print(
            f"[Epoch {epoch}/{args.epochs}] loss={entry['train_loss_mean']:.4f} "
            f"dev_macro_f1={entry['dev_macro_f1']:.4f} dev_acc={entry['dev_accuracy']:.4f}"
        )
        if dev_metrics["macro_f1"] > best_dev_f1:
            best_dev_f1 = dev_metrics["macro_f1"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training did not produce a selectable checkpoint")
    model.load_state_dict(best_state)

    # Public evaluation is used only once, after dev-based epoch selection.
    fine_metrics, fine_predictions = evaluate(eval_loader, eval_rows)
    elapsed = round(time.perf_counter() - train_start, 2)

    save_dir = MODELS_DIR / "pretrained_meeting_encoder"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    (save_dir / "vaidh_training_metadata.json").write_text(
        json.dumps({
            "base_model": args.model,
            "seed": args.seed,
            "epochs_requested": args.epochs,
            "best_dev_macro_f1": best_dev_f1,
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "max_length": args.max_len,
            "splits": meeting_counts,
            "model_role": "fine-tuned pretrained sequence classifier; backbone and classification head updated",
        }, indent=2), encoding="utf-8",
    )

    report = {
        "model_name": args.model,
        "device": str(device),
        "seed": args.seed,
        "epochs_requested": args.epochs,
        "best_epoch": max(history, key=lambda x: x["dev_macro_f1"])["epoch"],
        "best_dev_macro_f1": round(best_dev_f1, 4),
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "max_length": args.max_len,
        "splits": {
            split: {"meetings": meeting_counts[split], "spans": len(rows)}
            for split, rows in (("train", train_rows), ("dev", dev_rows), ("public_eval", eval_rows))
        },
        "initial_pretrained_encoder_public_eval": initial_metrics,
        "finetuned_pretrained_encoder_public_eval": fine_metrics,
        "macro_f1_gain": round(fine_metrics["macro_f1"] - initial_metrics["macro_f1"], 4),
        "training_seconds": elapsed,
        "public_eval_used_for_model_selection": False,
        "meeting_ids_disjoint": True,
    }
    (OUTPUTS_DIR / "pretrained_meeting_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUTPUTS_DIR / "pretrained_meeting_training_log.jsonl").write_text(
        "\n".join(json.dumps(row) for row in history) + "\n", encoding="utf-8"
    )
    prediction_rows = []
    for row, init_pred, fine_pred in zip(eval_rows, initial_predictions, fine_predictions):
        prediction_rows.append({
            **row,
            "initial_prediction": labels[init_pred],
            "finetuned_prediction": labels[fine_pred],
            "correct_finetuned": labels[fine_pred] == row["gold_label"],
        })
    (OUTPUTS_DIR / "pretrained_meeting_predictions.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in prediction_rows) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
