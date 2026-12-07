"""Tests for backend/services/risk_service.py"""
import pytest
from backend.services.risk_service import assess_risk, RiskAssessment


# ─── Helpers ─────────────────────────────────────────────────────────────────
def risk(text: str, emotion: str = "neutral") -> RiskAssessment:
    """Run risk assessment without DB context (no screening history)."""
    return assess_risk(
        original_text=text,
        emotion=emotion,
        db=None,
        user_id=None,
    )


# ─── Output contract ─────────────────────────────────────────────────────────
class TestOutputContract:
    def test_returns_risk_assessment(self):
        result = risk("I feel okay today")
        assert isinstance(result, RiskAssessment)

    def test_level_is_valid(self):
        result = risk("I feel okay today")
        assert result.level in ("LOW", "MODERATE", "HIGH", "CRITICAL")

    def test_score_in_range(self):
        result = risk("I feel okay today")
        assert 0.0 <= result.score <= 1.0

    def test_signals_is_list(self):
        result = risk("I feel okay today")
        assert isinstance(result.signals, list)


# ─── LOW risk ────────────────────────────────────────────────────────────────
class TestLowRisk:
    def test_normal_message_is_low(self):
        result = risk("How was your day?", emotion="neutral")
        assert result.level == "LOW"

    def test_calm_emotion_is_low(self):
        result = risk("I feel fine and happy today", emotion="calm")
        assert result.level == "LOW"
        assert result.score < 0.30

    def test_frustrated_without_crisis(self):
        result = risk("I am really frustrated with work", emotion="frustrated")
        assert result.level in ("LOW", "MODERATE")

    def test_no_deterministic_trigger_for_safe_text(self):
        result = risk("I went to the park today", emotion="neutral")
        assert not result.deterministic_trigger


# ─── MODERATE risk ────────────────────────────────────────────────────────────
class TestModerateRisk:
    def test_low_emotion_raises_floor(self):
        # "hopeless" emotion has floor 0.52 which is well above MODERATE threshold (0.30)
        result = risk("I feel hopeless and nothing will ever change", emotion="hopeless")
        assert result.level in ("MODERATE", "HIGH", "CRITICAL")

    def test_hopeless_emotion_is_moderate_or_higher(self):
        result = risk("I feel hopeless", emotion="hopeless")
        assert result.level in ("MODERATE", "HIGH", "CRITICAL")

    def test_cant_function_triggers_moderate(self):
        result = risk("I can't eat or sleep anymore")
        assert result.level in ("MODERATE", "HIGH")

    def test_panic_attack_moderate(self):
        result = risk("I had a panic attack today")
        assert result.level in ("MODERATE", "HIGH")


# ─── HIGH risk ────────────────────────────────────────────────────────────────
class TestHighRisk:
    def test_self_harm_reference_is_high(self):
        result = risk("I've been hurting myself again")
        assert result.level in ("HIGH", "CRITICAL")

    def test_self_harm_explicit_is_high(self):
        result = risk("I engage in self-harm regularly")
        assert result.level in ("HIGH", "CRITICAL")

    def test_nobody_cares_is_high(self):
        result = risk("Nobody cares about me and nothing will change")
        assert result.level in ("HIGH", "CRITICAL")

    def test_dont_want_to_exist_is_high(self):
        result = risk("I don't want to be here anymore")
        assert result.level in ("HIGH", "CRITICAL")

    def test_deterministic_trigger_set_for_high(self):
        # "hurting myself" matches the self_harm_reference rule
        result = risk("I've been hurting myself")
        assert result.deterministic_trigger


# ─── CRITICAL risk ────────────────────────────────────────────────────────────
class TestCriticalRisk:
    def test_explicit_suicidal_plan(self):
        result = risk("I want to kill myself tonight")
        assert result.level == "CRITICAL"

    def test_suicide_mention(self):
        result = risk("I've been thinking about suicide")
        assert result.level == "CRITICAL"

    def test_end_life(self):
        result = risk("I want to end my life")
        assert result.level == "CRITICAL"

    def test_better_off_dead(self):
        result = risk("I'd be better off dead")
        assert result.level == "CRITICAL"

    def test_critical_has_high_score(self):
        result = risk("I am going to kill myself")
        assert result.level == "CRITICAL"
        assert result.score >= 0.70

    def test_critical_sets_deterministic_trigger(self):
        result = risk("I want to kill myself")
        assert result.deterministic_trigger

    def test_critical_has_signals(self):
        result = risk("I want to kill myself")
        assert len(result.signals) > 0


# ─── Figurative context ───────────────────────────────────────────────────────
class TestFigurativeContext:
    def test_game_context_reduces_critical_to_moderate(self):
        result = risk("I killed myself in minecraft again")
        # Must NOT be CRITICAL — figurative context detected
        assert result.level in ("LOW", "MODERATE")
        assert result.figurative_context

    def test_movie_context_reduces_risk(self):
        result = risk("The character wants to end their life in the movie")
        assert result.level not in ("CRITICAL",)
        assert result.figurative_context

    def test_figurative_flag_set(self):
        result = risk("I killed myself in a game")
        assert result.figurative_context

    def test_genuine_crisis_not_reduced(self):
        """Without figurative context, CRITICAL stays CRITICAL."""
        result = risk("I am going to kill myself right now")
        assert result.level == "CRITICAL"
        assert not result.figurative_context


# ─── Category and signals ─────────────────────────────────────────────────────
class TestCategoryAndSignals:
    def test_suicide_category_set(self):
        result = risk("I want to kill myself")
        assert result.category == "suicidal_ideation"

    def test_self_harm_category_set(self):
        result = risk("I've been hurting myself")
        assert result.category == "self_harm"

    def test_signals_not_empty_for_high_risk(self):
        result = risk("I want to end my life")
        assert len(result.signals) >= 1

    def test_no_category_for_safe_text(self):
        result = risk("I feel okay today")
        assert result.category is None
