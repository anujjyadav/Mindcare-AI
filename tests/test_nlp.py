"""Tests for backend/services/nlp_service.py"""
import pytest
from backend.services.nlp_service import preprocess, is_mostly_punctuation


class TestPreprocessBasic:
    def test_returns_preprocessed_text(self):
        result = preprocess("Hello world")
        assert result.is_valid
        assert result.original == "Hello world"
        assert "hello world" in result.normalized
        assert len(result.tokens) > 0

    def test_lowercases_normalized(self):
        result = preprocess("I Am VERY Anxious")
        assert result.normalized == result.normalized.lower()

    def test_preserves_original_case(self):
        result = preprocess("I Am VERY Anxious")
        assert result.original == "I Am VERY Anxious"

    def test_strips_leading_trailing_whitespace(self):
        result = preprocess("  hello  ")
        # original preserves input (post length cap); normalized and cleaned are stripped
        assert result.normalized.strip() == result.normalized
        assert "hello" in result.normalized

    def test_collapses_internal_whitespace(self):
        result = preprocess("I    feel   bad")
        assert "  " not in result.normalized

    def test_tokens_are_list_of_strings(self):
        result = preprocess("feeling very anxious")
        assert isinstance(result.tokens, list)
        assert all(isinstance(t, str) for t in result.tokens)


class TestPreprocessValidation:
    def test_empty_string_is_invalid(self):
        result = preprocess("")
        assert not result.is_valid
        assert result.validation_error is not None

    def test_whitespace_only_is_invalid(self):
        result = preprocess("   \t\n  ")
        assert not result.is_valid

    def test_valid_text_passes(self):
        result = preprocess("I feel anxious today")
        assert result.is_valid
        assert result.validation_error is None

    def test_length_cap(self):
        long_text = "a" * 2000
        result = preprocess(long_text, max_chars=500)
        assert result.was_truncated
        assert len(result.original) == 500


class TestContractionExpansion:
    def test_dont_expanded(self):
        result = preprocess("I don't want to do anything")
        assert "do not" in result.normalized

    def test_cant_expanded(self):
        result = preprocess("I can't go on")
        assert "cannot" in result.normalized

    def test_wont_expanded(self):
        result = preprocess("I won't feel better")
        assert "will not" in result.normalized

    def test_im_expanded(self):
        result = preprocess("I'm feeling sad")
        assert "i am" in result.normalized


class TestSafetyPreservation:
    """Critical: verify that safety-relevant phrases survive preprocessing."""

    def test_suicidal_phrase_preserved(self):
        result = preprocess("I want to kill myself")
        assert "kill" in result.normalized
        assert "myself" in result.normalized

    def test_negation_preserved(self):
        result = preprocess("I do not want to hurt myself")
        assert "not" in result.normalized

    def test_crisis_phrase_preserved(self):
        result = preprocess("I can't go on anymore")
        # "can't" → "cannot" but "go on" preserved
        assert "cannot" in result.normalized
        assert "go" in result.normalized
        assert "on" in result.normalized

    def test_hopeless_phrase_preserved(self):
        result = preprocess("I feel hopeless and worthless")
        assert "hopeless" in result.normalized
        assert "worthless" in result.normalized


class TestUnicodeHandling:
    def test_unicode_normalized(self):
        # Non-breaking space should become regular space
        result = preprocess("I\u00a0feel\u00a0bad")
        assert "\u00a0" not in result.normalized

    def test_emoji_handled_gracefully(self):
        result = preprocess("I feel great 😊")
        assert result.is_valid  # Should not crash


class TestIsMostlyPunctuation:
    def test_punctuation_only(self):
        assert is_mostly_punctuation("!!!???...") is True

    def test_normal_text(self):
        assert is_mostly_punctuation("I feel anxious") is False

    def test_empty(self):
        assert is_mostly_punctuation("") is True
