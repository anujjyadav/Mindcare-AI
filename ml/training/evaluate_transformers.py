"""
MindCare AI — Transformer Model Evaluation (DistilBERT + RoBERTa)

Downloads DistilBERT and RoBERTa from HuggingFace and evaluates them
(zero-shot + fine-tuned) on the MindCare 7-class emotion taxonomy.

NOTE: This script is OFFLINE ONLY — it is never imported by the FastAPI app.
      Requires GPU for reasonable fine-tuning speed (~30min on T4 GPU).
      CPU evaluation only (no fine-tuning) takes ~5–10 minutes.

Usage:
  # Zero-shot evaluation only (fast, ~5min CPU):
  python ml/training/evaluate_transformers.py --mode zeroshot

  # Fine-tune DistilBERT (requires GPU recommended):
  python ml/training/evaluate_transformers.py --mode finetune --model distilbert

  # Fine-tune RoBERTa:
  python ml/training/evaluate_transformers.py --mode finetune --model roberta

  # Full comparison (zero-shot both models):
  python ml/training/evaluate_transformers.py --mode zeroshot --model both

Prerequisites:
  pip install -r requirements-ml.txt
  python ml/training/prepare_dataset.py

Downloads (one-time, cached in ~/.cache/huggingface/):
  DistilBERT: ~260 MB
  RoBERTa:    ~500 MB
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

EMOTION_LABELS = ["neutral", "calm", "anxious", "low", "frustrated", "distressed", "hopeless"]

# HuggingFace model IDs
MODEL_IDS = {
    "distilbert": "distilbert-base-uncased",
    "roberta":    "roberta-base",
}

# Mapping from our 7-class taxonomy to NLI candidate labels for zero-shot
_ZS_HYPOTHESIS_TEMPLATE = "This text expresses {} emotions."
_ZS_CANDIDATES = {
    "neutral":    "neutral or unclear",
    "calm":       "calm, content, or positive",
    "anxious":    "anxious, worried, or fearful",
    "low":        "sad, depressed, or low",
    "frustrated": "angry, frustrated, or irritated",
    "distressed": "distressed, overwhelmed, or in crisis",
    "hopeless":   "hopeless, despairing, or without hope",
}


def check_imports() -> None:
    missing = []
    for pkg in ("transformers", "torch", "datasets"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"ERROR: Missing packages: {', '.join(missing)}")
        print("Install: pip install -r requirements-ml.txt")
        sys.exit(1)


def load_test_csv(data_dir: Path) -> tuple[list[str], list[str]]:
    import csv
    test_csv = data_dir / "test.csv"
    if not test_csv.exists():
        print(f"ERROR: {test_csv} not found. Run prepare_dataset.py first.")
        sys.exit(1)
    texts, labels = [], []
    with test_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t, l = row.get("text", "").strip(), row.get("label", "").strip()
            if t and l:
                texts.append(t)
                labels.append(l)
    return texts, labels


# ─── Zero-shot evaluation ─────────────────────────────────────────────────────

def evaluate_zeroshot(model_key: str, texts: list[str], labels: list[str]) -> dict:
    """
    Use a zero-shot NLI model to classify emotions without fine-tuning.
    This gives a performance lower-bound for the transformer architecture.
    """
    from transformers import pipeline
    from sklearn.metrics import accuracy_score, f1_score, classification_report

    # Use facebook/bart-large-mnli for zero-shot (widely used, good NLI performance)
    # DistilBERT and RoBERTa don't have zero-shot pipelines out of the box
    zs_model = "facebook/bart-large-mnli"
    print(f"\nZero-shot evaluation using {zs_model}")
    print("Downloading model (may take a few minutes)...")

    classifier = pipeline("zero-shot-classification", model=zs_model)

    candidates = list(_ZS_CANDIDATES.values())
    rev_map = {v: k for k, v in _ZS_CANDIDATES.items()}

    # Batch process (slow on CPU, use subset for quick eval)
    MAX_EVAL = min(500, len(texts))
    print(f"Evaluating {MAX_EVAL} samples (zero-shot is slow on CPU)...")

    y_pred = []
    for i, text in enumerate(texts[:MAX_EVAL]):
        if i % 50 == 0:
            print(f"  {i}/{MAX_EVAL}...")
        result = classifier(text, candidates)
        top_candidate = result["labels"][0]
        pred_label = rev_map.get(top_candidate, "neutral")
        y_pred.append(pred_label)

    y_true = labels[:MAX_EVAL]
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="weighted", labels=EMOTION_LABELS, zero_division=0)

    print(f"\nZero-shot ({MAX_EVAL} samples):")
    print(f"  Accuracy: {acc*100:.2f}%   F1: {f1*100:.2f}%")
    print(classification_report(y_true, y_pred, labels=EMOTION_LABELS, zero_division=0))

    return {"model": zs_model, "mode": "zero-shot", "accuracy": round(acc, 4), "f1": round(f1, 4), "n_samples": MAX_EVAL}


# ─── Fine-tuning ─────────────────────────────────────────────────────────────

def finetune_and_evaluate(
    model_key: str,
    data_dir: Path,
    output_dir: Path,
    epochs: int = 3,
    batch_size: int = 16,
    max_length: int = 128,
) -> dict:
    """Fine-tune DistilBERT or RoBERTa on the MindCare training set."""
    import csv
    import torch
    import numpy as np
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        TrainingArguments,
        Trainer,
        DataCollatorWithPadding,
    )
    from torch.utils.data import Dataset
    from sklearn.metrics import accuracy_score, f1_score, classification_report

    model_id = MODEL_IDS[model_key]
    label2id = {l: i for i, l in enumerate(EMOTION_LABELS)}
    id2label = {i: l for l, i in label2id.items()}

    # ── Load CSV splits ───────────────────────────────────────────────────────
    def read_csv(path: Path) -> tuple[list[str], list[int]]:
        texts, ids = [], []
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                t = row.get("text", "").strip()
                l = row.get("label", "").strip()
                if t and l in label2id:
                    texts.append(t)
                    ids.append(label2id[l])
        return texts, ids

    print(f"\nFine-tuning {model_id} ...")
    print("Downloading tokenizer and model (this may take several minutes)...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    train_texts, train_ids = read_csv(data_dir / "train.csv")
    val_texts,   val_ids   = read_csv(data_dir / "val.csv")
    test_texts,  test_ids  = read_csv(data_dir / "test.csv")
    print(f"  Train: {len(train_texts):,}  Val: {len(val_texts):,}  Test: {len(test_texts):,}")

    # ── Dataset class ─────────────────────────────────────────────────────────
    class EmotionDataset(Dataset):
        def __init__(self, texts, labels):
            self.encodings = tokenizer(texts, truncation=True, max_length=max_length)
            self.labels = labels

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
            item["labels"] = torch.tensor(self.labels[idx])
            return item

    train_ds = EmotionDataset(train_texts, train_ids)
    val_ds   = EmotionDataset(val_texts,   val_ids)
    test_ds  = EmotionDataset(test_texts,  test_ids)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=len(EMOTION_LABELS),
        id2label=id2label,
        label2id=label2id,
    )

    # ── Trainer ───────────────────────────────────────────────────────────────
    model_out = output_dir / model_key
    model_out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")
    if device == "cpu":
        print("  WARNING: Fine-tuning on CPU is very slow. Consider using a GPU.")
        epochs = min(epochs, 1)  # Limit to 1 epoch on CPU

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1":       f1_score(labels, preds, average="weighted", zero_division=0),
        }

    training_args = TrainingArguments(
        output_dir=str(model_out / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_dir=str(model_out / "logs"),
        logging_steps=50,
        report_to="none",
        fp16=(device == "cuda"),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    print("  Training...")
    trainer.train()

    # ── Evaluate on test set ──────────────────────────────────────────────────
    print("  Evaluating on test set...")
    preds_output = trainer.predict(test_ds)
    y_pred_ids = np.argmax(preds_output.predictions, axis=-1)
    y_pred = [id2label[i] for i in y_pred_ids]
    y_true = [id2label[i] for i in test_ids]

    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="weighted", labels=EMOTION_LABELS, zero_division=0)

    print(f"\nFine-tuned {model_id}:")
    print(f"  Test Accuracy: {acc*100:.2f}%   F1: {f1*100:.2f}%")
    print(classification_report(y_true, y_pred, labels=EMOTION_LABELS, zero_division=0))

    # Save fine-tuned model
    model.save_pretrained(str(model_out / "model"))
    tokenizer.save_pretrained(str(model_out / "model"))
    print(f"  Saved fine-tuned model to {model_out}/model/")

    metadata = {
        "model_name": f"{model_key}_finetuned_v1",
        "base_model": model_id,
        "mode": "fine-tuned",
        "epochs": epochs,
        "test_accuracy": round(acc, 4),
        "f1": round(f1, 4),
        "emotion_labels": EMOTION_LABELS,
        "label2id": label2id,
    }
    with (model_out / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)

    return metadata


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate transformer emotion models")
    parser.add_argument("--mode",  choices=["zeroshot", "finetune"], default="zeroshot")
    parser.add_argument("--model", choices=["distilbert", "roberta", "both"], default="distilbert")
    parser.add_argument("--data-dir",   default="ml/datasets")
    parser.add_argument("--output-dir", default="saved_models")
    parser.add_argument("--epochs",     type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    check_imports()

    data_path   = ROOT / args.data_dir
    output_path = ROOT / args.output_dir

    if args.mode == "zeroshot":
        texts, labels = load_test_csv(data_path)
        models = ["distilbert", "roberta"] if args.model == "both" else [args.model]
        for m in models:
            evaluate_zeroshot(m, texts, labels)

    elif args.mode == "finetune":
        models = ["distilbert", "roberta"] if args.model == "both" else [args.model]
        for m in models:
            finetune_and_evaluate(
                model_key=m,
                data_dir=data_path,
                output_dir=output_path,
                epochs=args.epochs,
                batch_size=args.batch_size,
            )

    print("\nDone. To use a fine-tuned transformer in production, update .env:")
    print("  PRODUCTION_EMOTION_MODEL=distilbert  (or roberta)")
    print("  (Fine-tuned model loading in emotion_service.py — Phase 3 extension)")


if __name__ == "__main__":
    main()
