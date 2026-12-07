"""
MindCare AI — Dataset Preparation Script

Downloads the public 'dair-ai/emotion' dataset from HuggingFace Datasets,
maps its 6-class labels to MindCare's 7-class emotion taxonomy, augments
with crisis/distress examples from crisis_supplement.csv, then saves:

  ml/datasets/train.csv
  ml/datasets/val.csv
  ml/datasets/test.csv
  ml/datasets/dataset_stats.json

Label mapping:
  dair-ai/emotion (6 classes)     → MindCare taxonomy (7 classes)
  ─────────────────────────────────────────────────────────────────
  0 sadness                       → low
  1 joy                           → calm
  2 love                          → calm
  3 anger                         → frustrated
  4 fear                          → anxious
  5 surprise                      → neutral
  (crisis_supplement only)        → distressed
  (crisis_supplement only)        → hopeless

Usage:
  python ml/training/prepare_dataset.py
"""
import json
import random
import sys
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = ROOT / "ml" / "datasets"
TRAIN_OUT = DATASETS_DIR / "train.csv"
VAL_OUT   = DATASETS_DIR / "val.csv"
TEST_OUT  = DATASETS_DIR / "test.csv"
STATS_OUT = DATASETS_DIR / "dataset_stats.json"
SUPPLEMENT_PATH = DATASETS_DIR / "crisis_supplement.csv"

# ─── Label mapping ────────────────────────────────────────────────────────────
DAIR_LABEL_MAP = {
    0: "low",
    1: "calm",
    2: "calm",
    3: "frustrated",
    4: "anxious",
    5: "neutral",
}

EMOTION_LABELS = ["neutral", "calm", "anxious", "low", "frustrated", "distressed", "hopeless"]

# ─── Train/val/test split (applied per-class for balance) ─────────────────────
TRAIN_FRAC = 0.75
VAL_FRAC   = 0.10
TEST_FRAC  = 0.15


def download_dair_emotion() -> list[dict]:
    """Download dair-ai/emotion and return list of {text, label} dicts."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: 'datasets' package not installed.")
        print("Install: pip install -r requirements-ml.txt")
        sys.exit(1)

    print("Downloading dair-ai/emotion from HuggingFace...")
    ds = load_dataset("dair-ai/emotion", trust_remote_code=True)

    rows = []
    for split_name in ("train", "validation", "test"):
        split = ds[split_name]
        for example in split:
            label_int = example["label"]
            mapped = DAIR_LABEL_MAP.get(label_int)
            if mapped:
                rows.append({"text": example["text"].strip(), "label": mapped})

    print(f"  Loaded {len(rows):,} examples from dair-ai/emotion")
    return rows


def load_supplement() -> list[dict]:
    """Load the crisis supplement CSV (text, label columns)."""
    if not SUPPLEMENT_PATH.exists():
        print(f"  WARNING: crisis_supplement.csv not found at {SUPPLEMENT_PATH}")
        return []

    import csv
    rows = []
    with SUPPLEMENT_PATH.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = row.get("text", "").strip()
            label = row.get("label", "").strip().lower()
            if text and label in EMOTION_LABELS:
                rows.append({"text": text, "label": label})

    print(f"  Loaded {len(rows):,} examples from crisis_supplement.csv")
    return rows


def stratified_split(rows: list[dict]) -> tuple[list, list, list]:
    """Split data stratified by label."""
    from collections import defaultdict

    by_label: dict[str, list] = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)

    train, val, test = [], [], []
    for label, items in by_label.items():
        random.shuffle(items)
        n = len(items)
        n_train = int(n * TRAIN_FRAC)
        n_val   = int(n * VAL_FRAC)
        train.extend(items[:n_train])
        val.extend(items[n_train:n_train + n_val])
        test.extend(items[n_train + n_val:])

    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)
    return train, val, test


def save_csv(rows: list[dict], path: Path) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(rows)


def count_labels(rows: list[dict]) -> dict[str, int]:
    from collections import Counter
    return dict(Counter(r["label"] for r in rows))


def main() -> None:
    random.seed(42)

    # 1. Download public dataset
    dair_rows = download_dair_emotion()

    # 2. Load crisis supplement
    supplement_rows = load_supplement()

    # 3. Combine
    all_rows = dair_rows + supplement_rows
    print(f"  Total combined: {len(all_rows):,} examples")

    # 4. Label distribution before split
    dist = count_labels(all_rows)
    print("\nLabel distribution (before split):")
    for lbl in EMOTION_LABELS:
        print(f"  {lbl:15s}: {dist.get(lbl, 0):6,}")

    # 5. Stratified split
    train, val, test = stratified_split(all_rows)
    print(f"\nSplit: train={len(train):,}  val={len(val):,}  test={len(test):,}")

    # 6. Save
    save_csv(train, TRAIN_OUT)
    save_csv(val,   VAL_OUT)
    save_csv(test,  TEST_OUT)

    # 7. Save stats
    stats = {
        "total": len(all_rows),
        "train": len(train),
        "val":   len(val),
        "test":  len(test),
        "label_distribution": dist,
        "train_distribution": count_labels(train),
        "val_distribution":   count_labels(val),
        "test_distribution":  count_labels(test),
        "sources": {
            "dair_ai_emotion": len(dair_rows),
            "crisis_supplement": len(supplement_rows),
        },
    }
    with STATS_OUT.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"\nDataset saved to ml/datasets/")
    print(f"  {TRAIN_OUT.name}: {len(train):,}")
    print(f"  {VAL_OUT.name}:   {len(val):,}")
    print(f"  {TEST_OUT.name}:  {len(test):,}")
    print(f"  {STATS_OUT.name}")


if __name__ == "__main__":
    main()
