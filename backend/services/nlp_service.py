"""
MindCare AI — NLP Preprocessing Service
Prepares raw user text for ML models.

Design principles:
  • Preserve original text for database storage and human readability
  • Never destroy safety-critical context (negations, risk phrases)
  • Produce a normalized form suitable for TF-IDF vectorization
  • Produce a cleaned form suitable for transformer tokenizers
  • Validate input (length, non-empty, printable)
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Optional


# ─── Configuration ────────────────────────────────────────────────────────────
MAX_CHARS = 1000          # Hard limit — longer text is truncated (not rejected)
MIN_CHARS = 1             # Must contain at least one visible character
MAX_TOKENS = 200          # Rough token cap for logging/downstream hints

# Contractions that matter for mental health context — expand before lowercasing
_CONTRACTIONS: dict[str, str] = {
    "can't": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "shouldn't": "should not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "i'm": "i am",
    "i've": "i have",
    "i'd": "i would",
    "i'll": "i will",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "they're": "they are",
    "we're": "we are",
    "you're": "you are",
    "he's": "he is",
    "she's": "she is",
    "isn't": "is not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hadn't": "had not",
    "let's": "let us",
    "what's": "what is",
    "who's": "who is",
    "it'd": "it would",
}

_CONTRACTION_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in _CONTRACTIONS) + r")\b",
    re.IGNORECASE,
)


# ─── Output dataclass ─────────────────────────────────────────────────────────
@dataclass
class PreprocessedText:
    """
    Container returned by the NLP preprocessing pipeline.

    Attributes:
        original    – The raw user input exactly as typed (stored in DB)
        normalized  – Lowercased, contraction-expanded, cleaned form (for TF-IDF)
        cleaned     – Unicode-normalized, whitespace-cleaned form (for transformers)
        tokens      – Simple whitespace tokens from *normalized* (for feature hints)
        char_count  – Length of original (after length cap)
        is_valid    – False only if the input is completely empty/unprintable
        validation_error – Human-readable reason when is_valid=False
        was_truncated    – True if original exceeded MAX_CHARS
    """
    original: str
    normalized: str
    cleaned: str
    tokens: list[str] = field(default_factory=list)
    char_count: int = 0
    is_valid: bool = True
    validation_error: Optional[str] = None
    was_truncated: bool = False


# ─── Pipeline ────────────────────────────────────────────────────────────────

def preprocess(text: str, max_chars: int = MAX_CHARS) -> PreprocessedText:
    """
    Main entry point.  Accepts raw user text, returns a PreprocessedText.

    Pipeline:
      1. Unicode normalization (NFKC) — fixes unusual spaces, lookalike chars
      2. Length cap (preserve first max_chars chars)
      3. Validation (non-empty, contains printable chars)
      4. Whitespace normalization (collapse runs, strip edges)
      5. Contraction expansion (don't → do not, etc.)
      6. Lowercasing for ML form
      7. Punctuation softening (keep sentence-ending punctuation; remove clutter)
      8. Tokenization
    """
    if not isinstance(text, str):
        text = str(text)

    # Step 1 — Unicode normalization (also converts \xa0 → space, etc.)
    text_nfkc = unicodedata.normalize("NFKC", text)

    # Step 2 — Length cap
    was_truncated = len(text_nfkc) > max_chars
    original = text_nfkc[:max_chars]

    # Step 3 — Validation
    stripped = original.strip()
    if not stripped:
        return PreprocessedText(
            original=original,
            normalized="",
            cleaned="",
            char_count=0,
            is_valid=False,
            validation_error="Input is empty or contains only whitespace.",
            was_truncated=was_truncated,
        )
    printable_chars = [c for c in stripped if not unicodedata.category(c).startswith("C")]
    if len(printable_chars) < MIN_CHARS:
        return PreprocessedText(
            original=original,
            normalized="",
            cleaned="",
            char_count=len(stripped),
            is_valid=False,
            validation_error="Input contains no readable characters.",
            was_truncated=was_truncated,
        )

    # Step 4 — Whitespace normalization for clean form (transformers)
    cleaned = re.sub(r"[ \t]+", " ", stripped)       # collapse horizontal whitespace
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)      # max 2 consecutive newlines
    cleaned = cleaned.strip()

    # Step 5+6 — Expand contractions then lowercase for TF-IDF form
    normalized = _CONTRACTION_RE.sub(
        lambda m: _CONTRACTIONS[m.group(0).lower()], cleaned
    )
    normalized = normalized.lower()

    # Step 7 — Punctuation: keep . ! ? as sentence markers; remove decorative clutter
    # Do NOT strip punctuation that changes meaning (e.g., "i do not" vs "i do not!")
    normalized = re.sub(r"[^\w\s.,!?'\-]", " ", normalized)   # keep core punctuation
    normalized = re.sub(r"\.{2,}", ".", normalized)             # ... → .
    normalized = re.sub(r"!{2,}", "!", normalized)              # !!! → !
    normalized = re.sub(r"\s+", " ", normalized).strip()

    # Step 8 — Tokenize (simple whitespace split; sufficient for TF-IDF)
    tokens = normalized.split()
    # Cap token list length for downstream hints (doesn't truncate text)
    tokens = tokens[:MAX_TOKENS]

    return PreprocessedText(
        original=original,
        normalized=normalized,
        cleaned=cleaned,
        tokens=tokens,
        char_count=len(original),
        is_valid=True,
        was_truncated=was_truncated,
    )


def is_mostly_punctuation(text: str, threshold: float = 0.6) -> bool:
    """Return True if >threshold fraction of chars are punctuation/symbols."""
    if not text:
        return True
    punct_count = sum(1 for c in text if unicodedata.category(c) in ("Po", "Ps", "Pe", "Pi", "Pf", "Pd", "Pc", "So", "Sm"))
    return (punct_count / len(text)) > threshold
