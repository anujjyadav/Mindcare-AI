"""
MindCare AI — Baseline Model Evaluation Comparison

Loads all trained sklearn models, evaluates them on the held-out test set,
and produces a side-by-side comparison table.

Usage:
  python ml/training/evaluate_models.py [--data-dir ml/datasets]

Prerequisites:
  python ml/training/prepare_dataset.py
  python ml/training/train_tfidf_lr.py
  python ml/training/train_tfidf_svm.py
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

EMOTION_LABELS = ["neutral", "calm", "anxious", "low", "frustrated", "distressed", "hopeless"]

_CONTRACTIONS = {
    "can't": "cannot", "won't": "will not", "don't": "do not",
    "doesn't": "does not", "didn't": "did not", "i'm": "i am",
    "i've": "i have", "i'd": "i would", "i'll": "i will",
    "it's": "it is", "isn't": "is not", "wasn't": "was not",
    "weren't": "were not", "haven't": "have not",
    "couldn't": "could not", "shouldn't": "should not",
    "wouldn't": "would not",
}
_CONT_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in _CONTRACTIONS) + r")\b",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _CONT_RE.sub(lambda m: _CONTRACTIONS[m.group(0).lower()], text)
    text = text.lower()
    text = re.sub(r"[^\w\s.,!?'\-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_csv(path: Path) -> tuple[list[str], list[str]]:
    import csv
    texts, labels = [], []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t, l = row.get("text", "").strip(), row.get("label", "").strip()
            if t and l:
                texts.append(t)
                labels.append(l)
    return texts, labels


def evaluate_sklearn_model(model_dir: Path, X_test: list, y_test: list) -> dict | None:
    import joblib
    from sklearn.metrics import (
        accuracy_score, f1_score, precision_score, recall_score,
        classification_report, confusion_matrix,
    )

    vec_path = model_dir / "vectorizer.joblib"
    clf_path = model_dir / "classifier.joblib"
    meta_path = model_dir / "metadata.json"

    if not (vec_path.exists() and clf_path.exists()):
        print(f"  SKIP — model files not found in {model_dir}")
        return None

    vectorizer = joblib.load(vec_path)
    clf        = joblib.load(clf_path)

    meta = {}
    if meta_path.exists():
        with meta_path.open() as f:
            meta = json.load(f)

    X_vec = vectorizer.transform(X_test)
    y_pred = clf.predict(X_vec)

    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average="weighted", labels=EMOTION_LABELS, zero_division=0)
    prec = precision_score(y_test, y_pred, average="weighted", labels=EMOTION_LABELS, zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", labels=EMOTION_LABELS, zero_division=0)
    cm   = confusion_matrix(y_test, y_pred, labels=EMOTION_LABELS)
    report = classification_report(y_test, y_pred, labels=EMOTION_LABELS, zero_division=0)

    return {
        "model_name": meta.get("model_name", model_dir.name),
        "model_type": meta.get("model_type", "unknown"),
        "accuracy":  round(acc,  4),
        "f1":        round(f1,   4),
        "precision": round(prec, 4),
        "recall":    round(rec,  4),
        "report":    report,
        "confusion_matrix": cm.tolist(),
    }


def print_comparison_table(results: list[dict]) -> None:
    print(f"\n{'='*70}")
    print(f"{'Model':<30} {'Accuracy':>9} {'F1':>8} {'Precision':>10} {'Recall':>8}")
    print(f"{'-'*70}")
    for r in sorted(results, key=lambda x: -x["accuracy"]):
        print(
            f"{r['model_name']:<30} "
            f"{r['accuracy']*100:>8.2f}% "
            f"{r['f1']*100:>7.2f}% "
            f"{r['precision']*100:>9.2f}% "
            f"{r['recall']*100:>7.2f}%"
        )
    print(f"{'='*70}\n")


def main(data_dir: str = "ml/datasets") -> None:
    data_path = ROOT / data_dir
    test_csv  = data_path / "test.csv"

    if not test_csv.exists():
        print(f"ERROR: {test_csv} not found. Run prepare_dataset.py first.")
        sys.exit(1)

    print("Loading test set...")
    X_test_raw, y_test = load_csv(test_csv)
    X_test = [normalize(t) for t in X_test_raw]
    print(f"  Test set: {len(X_test):,} examples")

    models_root = ROOT / "saved_models"
    model_dirs = [d for d in models_root.iterdir() if d.is_dir()] if models_root.exists() else []

    if not model_dirs:
        print("No saved models found. Run training scripts first.")
        sys.exit(1)

    results = []
    for model_dir in sorted(model_dirs):
        # Skip transformer model dirs (they have a different structure)
        if (model_dir / "config.json").exists():
            print(f"  SKIP {model_dir.name} (transformer model — use evaluate_transformers.py)")
            continue
        print(f"\nEvaluating: {model_dir.name}")
        result = evaluate_sklearn_model(model_dir, X_test, y_test)
        if result:
            results.append(result)
            print(f"  Accuracy: {result['accuracy']*100:.2f}%  F1: {result['f1']*100:.2f}%")

    if not results:
        print("No models could be evaluated.")
        return

    print_comparison_table(results)

    # Detailed reports
    for r in results:
        print(f"\n--- {r['model_name']} ({'Best' if r == max(results, key=lambda x: x['accuracy']) else ''}) ---")
        print(r["report"])
        print("Confusion Matrix (rows=true, cols=pred):")
        print("Labels:", EMOTION_LABELS)
        import numpy as np
        print(np.array(r["confusion_matrix"]))

    # Save comparison
    out_path = ROOT / "saved_models" / "evaluation_comparison.json"
    with out_path.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"\nComparison saved to {out_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Compare all trained baseline emotion models")
    parser.add_argument("--data-dir", default="ml/datasets")
    args = parser.parse_args()
    main(data_dir=args.data_dir)
