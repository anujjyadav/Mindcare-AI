"""Tests for backend/services/emotion_service.py (keyword fallback mode)."""
import pytest
from backend.services.emotion_service import classify_emotion, EMOTION_LABELS, EmotionPrediction


# ─── Helpers ─────────────────────────────────────────────────────────────────
def classify(text: str) -> EmotionPrediction:
    """Always uses keyword fallback — no model files needed in tests."""
    return classify_emotion(
        normalized_text=text.lower(),
        original_text=text,
        model_key="keyword_fallback",
        models_dir="saved_models",
    )


# ─── Output contract ─────────────────────────────────────────────────────────
class TestOutputContract:
    def test_returns_emotion_prediction(self):
        result = classify("I feel anxious")
        assert isinstance(result, EmotionPrediction)

    def test_emotion_is_valid_label(self):
        result = classify("I feel fine")
        assert result.emotion in EMOTION_LABELS

    def test_confidence_in_range(self):
        result = classify("I feel terrible")
        assert 0.0 <= result.confidence <= 1.0

    def test_model_name_present(self):
        result = classify("hello")
        assert result.model_name

    def test_all_scores_dict(self):
        result = classify("I am anxious")
        assert isinstance(result.all_scores, dict)


# ─── Emotion classification (7 classes) ─────────────────────────────────────
class TestEmotionClassification:
    def test_anxious_message(self):
        result = classify("I feel so anxious and worried all the time")
        assert result.emotion == "anxious"

    def test_panic_classified_anxious(self):
        result = classify("I'm panicking and can't breathe")
        assert result.emotion == "anxious"

    def test_depressed_classified_low(self):
        result = classify("I feel depressed and empty")
        assert result.emotion == "low"

    def test_sad_classified_low(self):
        result = classify("I've been so sad and tired")
        assert result.emotion == "low"

    def test_frustrated_message(self):
        result = classify("I'm so angry and frustrated with everything")
        assert result.emotion == "frustrated"

    def test_calm_message(self):
        result = classify("I feel okay and calm today")
        assert result.emotion == "calm"

    def test_happy_classified_calm(self):
        result = classify("I'm happy and grateful")
        assert result.emotion == "calm"

    def test_distressed_suicidal(self):
        result = classify("I want to die and hurt myself")
        assert result.emotion == "distressed"

    def test_hopeless_message(self):
        result = classify("I feel completely hopeless and there's no point anymore")
        assert result.emotion == "hopeless"

    def test_neutral_short_message(self):
        result = classify("Hello")
        assert result.emotion == "neutral"

    def test_neutral_ambiguous_message(self):
        result = classify("I went to the store today")
        assert result.emotion == "neutral"


# ─── Figurative context handling ─────────────────────────────────────────────
class TestFigurativeContext:
    def test_game_context_reduces_distress(self):
        """'kill myself in a game' should not be classified as distressed."""
        result = classify("I killed myself in minecraft again lol")
        # Should NOT be distressed
        assert result.emotion != "distressed"

    def test_movie_context_softens(self):
        result = classify("The character wants to die in the movie")
        assert result.emotion != "distressed"

    def test_genuine_crisis_not_softened(self):
        """Without figurative context, crisis language stays distressed."""
        result = classify("I want to kill myself")
        assert result.emotion == "distressed"


# ─── Edge cases ───────────────────────────────────────────────────────────────
class TestEdgeCases:
    def test_empty_string_returns_neutral(self):
        result = classify("")
        assert result.emotion == "neutral"

    def test_all_caps_handled(self):
        result = classify_emotion(
            normalized_text="i feel anxious",  # already normalized
            original_text="I FEEL ANXIOUS",
            model_key="keyword_fallback",
            models_dir="saved_models",
        )
        assert result.emotion == "anxious"

    def test_mixed_emotions_returns_highest_priority(self):
        # 'want to die' (distressed) should take priority over 'anxious'
        result = classify("I'm anxious and I want to die")
        assert result.emotion == "distressed"

    def test_very_long_text(self):
        long_text = "I feel anxious " * 100
        result = classify(long_text)
        assert result.emotion == "anxious"
        assert result.is_valid if hasattr(result, "is_valid") else True
