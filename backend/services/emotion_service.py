"""
MindCare AI — Emotion Classification Service

Production model: TF-IDF + Logistic Regression (fast, ~2MB, <5ms CPU inference)
Fallback: Enhanced keyword lexicon (if model files not found on disk)

Emotion taxonomy (7 classes):
  neutral    — no clear emotional signal
  calm       — contentment, relief, gratitude, happiness
  anxious    — worry, fear, panic, on-edge, restlessness
  low        — sadness, depression, emptiness, low mood
  frustrated — anger, irritability, stress, annoyance
  distressed — acute emotional pain, overwhelm, crisis-adjacent
  hopeless   — loss of hope, helplessness, despair

Configuration:
  Set PRODUCTION_EMOTION_MODEL in .env:
    "tfidf_lr"         → TF-IDF + Logistic Regression (default)
    "tfidf_svm"        → TF-IDF + SVM
    "keyword_fallback" → always use keyword lexicon

Model files expected at:
  saved_models/tfidf_lr/vectorizer.joblib
  saved_models/tfidf_lr/classifier.joblib
  saved_models/tfidf_lr/metadata.json
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ─── Emotion taxonomy ─────────────────────────────────────────────────────────
EMOTION_LABELS = ["neutral", "calm", "anxious", "low", "frustrated", "distressed", "hopeless"]

# ─── Keyword fallback lexicon (enhanced from Phase 1) ─────────────────────────
# Used when no trained model is available.
# Ordered from highest-priority to lowest: first match wins.
_KEYWORD_LEXICON: list[dict] = [
    {
        "emotion": "distressed",
        "patterns": [
            r"\bhurt(?:ing)? myself\b", r"\bbetter off dead\b", r"\bcan'?t go on\b",
            r"\bsuicid", r"\bend it all\b", r"\bno point (?:in )?living\b",
            r"\bwant to die\b", r"\bkill myself\b", r"\bend my life\b",
            r"\bcan'?t take (?:it|this) anymore\b", r"\bno (?:reason|point) to (?:live|continue)\b",
        ],
    },
    {
        "emotion": "hopeless",
        "patterns": [
            r"\bhopeless\b", r"\bno hope\b", r"\bnever (?:get|be) better\b",
            r"\bnothing (?:will|can) (?:help|change)\b", r"\bgive up\b",
            r"\bno (?:future|way out)\b", r"\btrapped\b", r"\bno one cares\b",
            r"\bnobody (?:cares|would miss) (?:about )?me\b",
        ],
    },
    {
        "emotion": "low",
        "patterns": [
            r"\bdepressed\b", r"\bdepression\b", r"\bsad(?:ness)?\b",
            r"\bdown\b", r"\bempty\b", r"\bworthless\b", r"\bno motivation\b",
            r"\bcan'?t (?:get out of bed|face the day)\b",
            r"\bfeel(?:ing)? (?:low|terrible|awful|horrible)\b",
            r"\btoo tired\b", r"\bexhausted\b", r"\bnumb\b",
        ],
    },
    {
        "emotion": "anxious",
        "patterns": [
            r"\banxious\b", r"\banxiety\b", r"\bpanic(?:king|ked|ky)?\b",
            r"\bworr(?:y|ied|ying)\b", r"\bnervous\b", r"\bon edge\b",
            r"\brestless\b", r"\boverwhelmed\b", r"\bscared\b", r"\bafraid\b",
            r"\bfear(?:ful)?\b", r"\bfreaking out\b", r"\bcan'?t relax\b",
        ],
    },
    {
        "emotion": "frustrated",
        "patterns": [
            r"\bangr(?:y|ier)\b", r"\bfrustrat(?:ed|ing)\b", r"\bannoy(?:ed|ing)\b",
            r"\birritabl[e]?\b", r"\birritat(?:ed|ing)\b",
            r"\bfed up\b", r"\bfurious\b", r"\brage\b", r"\brage\b",
            r"\bstress(?:ed|ful)?\b", r"\bpissed\b",
        ],
    },
    {
        "emotion": "calm",
        "patterns": [
            r"\bokay\b", r"\bfine\b", r"\bgood\b", r"\bcalm\b", r"\bpeaceful\b",
            r"\bbetter\b", r"\bgrateful\b", r"\bhappy\b", r"\brelief\b",
            r"\brelaxed\b", r"\bthankful\b", r"\bcontented?\b", r"\bjoyful\b",
        ],
    },
]

# Context reducers — if these phrases appear, reduce crisis interpretation
_FIGURATIVE_PATTERNS = [
    r"\bin (?:a |the )?(?:game|minecraft|roblox|movie|show|story|book|dream)\b",
    r"\bas a joke\b", r"\bjust kidding\b", r"\bjk\b",
    r"\bmy character\b", r"\bthe character\b",
    r"\bfictional\b", r"\bpretend(?:ing)?\b",
]
_FIGURATIVE_RE = re.compile("|".join(_FIGURATIVE_PATTERNS), re.IGNORECASE)


# ─── Output dataclass ─────────────────────────────────────────────────────────
@dataclass
class EmotionPrediction:
    """Structured result from the emotion classifier."""
    emotion: str                            # primary predicted emotion
    confidence: float                       # probability of the top class (0-1)
    model_name: str                         # name of the model used
    all_scores: dict[str, float] = field(default_factory=dict)  # full distribution


# ─── Keyword fallback classifier ─────────────────────────────────────────────

def _classify_keyword(text: str) -> EmotionPrediction:
    """Rule-based fallback. Checks figurative context first."""
    lower = text.lower()

    # If the text looks figurative, soften any distressed/hopeless match
    is_figurative = bool(_FIGURATIVE_RE.search(lower))

    for row in _KEYWORD_LEXICON:
        emotion = row["emotion"]
        if any(re.search(p, lower) for p in row["patterns"]):
            if is_figurative and emotion in ("distressed", "hopeless"):
                # Downgrade to anxious rather than flagging as crisis
                return EmotionPrediction(
                    emotion="anxious",
                    confidence=0.55,
                    model_name="keyword_fallback",
                    all_scores={"anxious": 0.55, emotion: 0.35, "neutral": 0.10},
                )
            confidence = 0.72 if emotion in ("distressed", "hopeless") else 0.60
            return EmotionPrediction(
                emotion=emotion,
                confidence=confidence,
                model_name="keyword_fallback",
                all_scores={emotion: confidence, "neutral": 1 - confidence},
            )

    return EmotionPrediction(
        emotion="neutral",
        confidence=0.55,
        model_name="keyword_fallback",
        all_scores={"neutral": 0.55},
    )


# ─── ML model loader ─────────────────────────────────────────────────────────

@dataclass
class _LoadedModel:
    vectorizer: object
    classifier: object
    model_name: str
    label_map: dict[int, str]   # index → emotion label


@lru_cache(maxsize=1)
def _load_model(model_key: str, models_dir: str) -> Optional[_LoadedModel]:
    """
    Load a serialised sklearn model from disk.  Cached after first call.
    Returns None if model files not found (triggers keyword fallback).
    """
    try:
        import joblib
    except ImportError:
        logger.warning("joblib not installed — using keyword fallback.")
        return None

    base = Path(models_dir) / model_key
    vec_path = base / "vectorizer.joblib"
    clf_path = base / "classifier.joblib"
    meta_path = base / "metadata.json"

    if not (vec_path.exists() and clf_path.exists()):
        logger.warning(
            "Model files not found at %s — using keyword fallback. "
            "Run: python ml/training/train_tfidf_lr.py", base
        )
        return None

    vectorizer = joblib.load(vec_path)
    classifier = joblib.load(clf_path)

    label_map: dict[int, str] = {}
    if meta_path.exists():
        with meta_path.open() as f:
            meta = json.load(f)
        label_map = {int(k): v for k, v in meta.get("label_map", {}).items()}
    else:
        # Fall back to index order of EMOTION_LABELS
        label_map = {i: lbl for i, lbl in enumerate(EMOTION_LABELS)}

    logger.info("Loaded emotion model: %s", model_key)
    return _LoadedModel(
        vectorizer=vectorizer,
        classifier=classifier,
        model_name=model_key,
        label_map=label_map,
    )


# ─── Main classifier ─────────────────────────────────────────────────────────

def classify_emotion(
    normalized_text: str,
    original_text: str = "",
    model_key: str = "tfidf_lr",
    models_dir: str = "saved_models",
) -> EmotionPrediction:
    """
    Classify the emotion of *normalized_text*.

    Args:
        normalized_text – preprocessed (lowercased, cleaned) text for ML inference
        original_text   – original user text, used only for figurative-context check
        model_key       – which model to load ("tfidf_lr" | "tfidf_svm" | "keyword_fallback")
        models_dir      – root directory containing saved models

    Returns:
        EmotionPrediction with emotion label, confidence, and full score dict.
    """
    if model_key == "keyword_fallback" or not normalized_text.strip():
        return _classify_keyword(original_text or normalized_text)

    model = _load_model(model_key, models_dir)
    if model is None:
        return _classify_keyword(original_text or normalized_text)

    try:
        X = model.vectorizer.transform([normalized_text])
        proba = model.classifier.predict_proba(X)[0]
        top_idx = int(proba.argmax())
        top_label = model.label_map.get(top_idx, "neutral")
        confidence = float(proba[top_idx])

        all_scores = {
            model.label_map.get(i, f"class_{i}"): float(p)
            for i, p in enumerate(proba)
        }

        # Safety check: if figurative context detected and top prediction is
        # distressed/hopeless, cap confidence and promote second-best
        check_text = original_text or normalized_text
        if top_label in ("distressed", "hopeless") and bool(_FIGURATIVE_RE.search(check_text)):
            # Downgrade: use second-best or anxious
            sorted_scores = sorted(all_scores.items(), key=lambda x: -x[1])
            alt_label = sorted_scores[1][0] if len(sorted_scores) > 1 else "anxious"
            alt_conf = min(sorted_scores[1][1] * 1.2, 0.70) if len(sorted_scores) > 1 else 0.55
            return EmotionPrediction(
                emotion=alt_label,
                confidence=alt_conf,
                model_name=model.model_name,
                all_scores=all_scores,
            )

        return EmotionPrediction(
            emotion=top_label,
            confidence=confidence,
            model_name=model.model_name,
            all_scores=all_scores,
        )

    except Exception as exc:
        logger.error("Emotion model inference failed: %s — falling back to keywords.", exc)
        return _classify_keyword(original_text or normalized_text)
