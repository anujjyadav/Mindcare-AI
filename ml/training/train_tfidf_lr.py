"""
MindCare AI — Train TF-IDF + Logistic Regression Emotion Classifier

Usage:
  python ml/training/train_tfidf_lr.py [--data-dir ml/datasets] [--output-dir saved_models/tfidf_lr]

Prerequisites:
  pip install -r requirements-ml.txt
  python ml/training/prepare_dataset.py   (must run first)

Output:
  saved_models/tfidf_lr/vectorizer.joblib
  saved_models/tfidf_lr/classifier.joblib
  saved_models/tfidf_lr/metadata.json
  saved_models/tfidf_lr/training_report.txt
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

EMOTION_LABELS = ["neutral", "calm", "anxious", "low", "frustrated", "distressed", "hopeless"]


def load_csv(path: Path) -> tuple[list[str], list[str]]:
    import csv
    texts, labels = [], []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t = row.get("text", "").strip()
            l = row.get("label", "").strip()
            if t and l:
                texts.append(t)
                labels.append(l)
    return texts, labels


def main(data_dir: str = "ml/datasets", output_dir: str = "saved_models/tfidf_lr") -> None:
    import joblib
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score, classification_report, confusion_matrix,
    )
    from sklearn.preprocessing import LabelEncoder

    data_path = ROOT / data_dir
    out_path = ROOT / output_dir
    out_path.mkdir(parents=True, exist_ok=True)

    train_csv = data_path / "train.csv"
    val_csv   = data_path / "val.csv"
    test_csv  = data_path / "test.csv"

    for p in (train_csv, val_csv, test_csv):
        if not p.exists():
            print(f"ERROR: {p} not found. Run prepare_dataset.py first.")
            sys.exit(1)

    print("Loading datasets...")
    X_train_raw, y_train = load_csv(train_csv)
    X_val_raw,   y_val   = load_csv(val_csv)
    X_test_raw,  y_test  = load_csv(test_csv)

    # Combine train+val for final training (val used for hyperparam selection)
    X_fit = X_train_raw + X_val_raw
    y_fit = y_train + y_val

    print(f"  Train: {len(X_train_raw):,}  Val: {len(X_val_raw):,}  Test: {len(X_test_raw):,}")

    # ── Preprocessing (mirror nlp_service normalization) ──────────────────────
    import re
    import unicodedata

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
        text = re.sub(r"\s+", " ", text).strip()
        return text

    print("Normalizing text...")
    X_fit_norm  = [normalize(t) for t in X_fit]
    X_test_norm = [normalize(t) for t in X_test_raw]
    X_val_norm  = [normalize(t) for t in X_val_raw]
    X_train_norm = [normalize(t) for t in X_train_raw]

    # ── TF-IDF vectorizer ────────────────────────────────────────────────────
    print("Fitting TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),      # unigrams + bigrams + trigrams
        max_features=30_000,
        min_df=2,                # ignore extremely rare terms
        sublinear_tf=True,       # apply log normalization to term frequencies
        strip_accents="unicode",
    )
    X_fit_vec   = vectorizer.fit_transform(X_fit_norm)
    X_train_vec = vectorizer.transform(X_train_norm)
    X_val_vec   = vectorizer.transform(X_val_norm)
    X_test_vec  = vectorizer.transform(X_test_norm)

    # ── Logistic Regression ───────────────────────────────────────────────────
    print("Training Logistic Regression...")
    # class_weight='balanced' compensates for label imbalance
    clf = LogisticRegression(
        C=1.5,
        max_iter=1000,
        solver="lbfgs",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_fit_vec, y_fit)

    # ── Evaluation ───────────────────────────────────────────────────────────
    y_val_pred  = clf.predict(X_val_vec)
    y_test_pred = clf.predict(X_test_vec)

    val_acc  = accuracy_score(y_val, y_val_pred)
    test_acc = accuracy_score(y_test, y_test_pred)

    print(f"\n{'='*60}")
    print(f"Validation Accuracy : {val_acc:.4f} ({val_acc*100:.1f}%)")
    print(f"Test Accuracy       : {test_acc:.4f} ({test_acc*100:.1f}%)")
    print(f"\nClassification Report (Test Set):")
    print(classification_report(y_test, y_test_pred, labels=EMOTION_LABELS, zero_division=0))

    cm = confusion_matrix(y_test, y_test_pred, labels=EMOTION_LABELS)
    print("Confusion Matrix (rows=true, cols=pred):")
    print("Labels:", EMOTION_LABELS)
    print(cm)
    print('='*60)

    # ── Save ─────────────────────────────────────────────────────────────────
    joblib.dump(vectorizer, out_path / "vectorizer.joblib")
    joblib.dump(clf,        out_path / "classifier.joblib")

    label_map = {i: lbl for i, lbl in enumerate(clf.classes_)}
    metadata = {
        "model_name": "tfidf_lr_v1",
        "model_type": "TF-IDF + Logistic Regression",
        "emotion_labels": EMOTION_LABELS,
        "label_map": label_map,
        "classes_": list(clf.classes_),
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "tfidf_features": vectorizer.max_features,
        "ngram_range": list(vectorizer.ngram_range),
        "train_size": len(X_fit),
        "test_size": len(X_test_raw),
    }
    with (out_path / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)

    report_text = (
        f"Model: TF-IDF + Logistic Regression\n"
        f"Validation accuracy: {val_acc:.4f}\n"
        f"Test accuracy:       {test_acc:.4f}\n\n"
        + classification_report(y_test, y_test_pred, labels=EMOTION_LABELS, zero_division=0)
    )
    with (out_path / "training_report.txt").open("w") as f:
        f.write(report_text)

    print(f"\nModel saved to {out_path}/")
    print("  vectorizer.joblib")
    print("  classifier.joblib")
    print("  metadata.json")
    print("  training_report.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TF-IDF + LR emotion classifier")
    parser.add_argument("--data-dir",   default="ml/datasets",     help="Directory with train/val/test CSV files")
    parser.add_argument("--output-dir", default="saved_models/tfidf_lr", help="Output directory for model files")
    args = parser.parse_args()
    main(data_dir=args.data_dir, output_dir=args.output_dir)
