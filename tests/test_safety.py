"""Tests for backend/services/safety_service.py"""
import pytest
from backend.services.safety_service import determine_safety_route, SafetyDecision, _CRISIS_RESOURCES


# ─── Output contract ─────────────────────────────────────────────────────────
class TestOutputContract:
    def test_returns_safety_decision(self):
        result = determine_safety_route("LOW")
        assert isinstance(result, SafetyDecision)

    def test_route_is_valid(self):
        for level in ("LOW", "MODERATE", "HIGH", "CRITICAL"):
            result = determine_safety_route(level)
            assert result.route in ("NORMAL", "SUPPORTIVE", "HIGH_RISK", "CRITICAL")

    def test_response_text_not_empty(self):
        result = determine_safety_route("LOW")
        assert len(result.response_text.strip()) > 0

    def test_flagged_is_bool(self):
        result = determine_safety_route("LOW")
        assert isinstance(result.flagged, bool)

    def test_crisis_resources_shown_is_bool(self):
        result = determine_safety_route("CRITICAL")
        assert isinstance(result.crisis_resources_shown, bool)


# ─── NORMAL route ────────────────────────────────────────────────────────────
class TestNormalRoute:
    def test_low_risk_gives_normal(self):
        result = determine_safety_route("LOW", emotion="neutral")
        assert result.route == "NORMAL"

    def test_normal_not_flagged(self):
        result = determine_safety_route("LOW", emotion="calm")
        assert not result.flagged

    def test_normal_no_crisis_resources(self):
        result = determine_safety_route("LOW", emotion="calm")
        assert not result.crisis_resources_shown

    def test_calm_emotion_low_risk(self):
        result = determine_safety_route("LOW", emotion="calm")
        assert result.route == "NORMAL"
        assert not result.flagged


# ─── SUPPORTIVE route ────────────────────────────────────────────────────────
class TestSupportiveRoute:
    def test_moderate_risk_gives_supportive(self):
        result = determine_safety_route("MODERATE", emotion="anxious")
        assert result.route == "SUPPORTIVE"

    def test_supportive_not_flagged(self):
        result = determine_safety_route("MODERATE", emotion="low")
        assert not result.flagged

    def test_supportive_no_crisis_resources(self):
        result = determine_safety_route("MODERATE", emotion="low")
        assert not result.crisis_resources_shown

    def test_anxious_emotion_gets_specific_text(self):
        result = determine_safety_route("MODERATE", emotion="anxious")
        # Should use emotion-specific supportive text
        assert result.route == "SUPPORTIVE"
        assert len(result.response_text) > 20

    def test_hopeless_emotion_gets_specific_text(self):
        result = determine_safety_route("MODERATE", emotion="hopeless")
        assert result.route == "SUPPORTIVE"
        assert len(result.response_text) > 20

    def test_low_emotion_gets_specific_text(self):
        result = determine_safety_route("MODERATE", emotion="low")
        assert result.route == "SUPPORTIVE"


# ─── HIGH_RISK route ─────────────────────────────────────────────────────────
class TestHighRiskRoute:
    def test_high_risk_gives_high_risk_route(self):
        result = determine_safety_route("HIGH", emotion="distressed")
        assert result.route == "HIGH_RISK"

    def test_high_risk_is_flagged(self):
        result = determine_safety_route("HIGH")
        assert result.flagged

    def test_high_risk_shows_crisis_resources(self):
        result = determine_safety_route("HIGH")
        assert result.crisis_resources_shown

    def test_high_risk_text_contains_helpline(self):
        result = determine_safety_route("HIGH")
        # Response must mention crisis support
        assert "1800" in result.response_text or "KIRAN" in result.response_text or "crisis" in result.response_text.lower()

    def test_high_risk_signals_passed_through(self):
        signals = ["self_harm_reference", "hopelessness"]
        result = determine_safety_route("HIGH", signals=signals)
        assert result.signals == signals


# ─── CRITICAL route ───────────────────────────────────────────────────────────
class TestCriticalRoute:
    def test_critical_risk_gives_critical_route(self):
        result = determine_safety_route("CRITICAL", emotion="distressed")
        assert result.route == "CRITICAL"

    def test_critical_is_flagged(self):
        result = determine_safety_route("CRITICAL")
        assert result.flagged

    def test_critical_shows_crisis_resources(self):
        result = determine_safety_route("CRITICAL")
        assert result.crisis_resources_shown

    def test_critical_text_contains_helpline_number(self):
        result = determine_safety_route("CRITICAL")
        # Must have a phone number or KIRAN
        assert "1800-599-0019" in result.response_text or "KIRAN" in result.response_text

    def test_critical_text_not_dismissive(self):
        result = determine_safety_route("CRITICAL")
        # Should not be a generic non-crisis reply
        assert "call" in result.response_text.lower() or "reach out" in result.response_text.lower() or "crisis" in result.response_text.lower()

    def test_critical_signals_passed_through(self):
        signals = ["explicit_suicidal_plan", "suicide_mention"]
        result = determine_safety_route("CRITICAL", signals=signals)
        assert result.signals == signals


# ─── Full pipeline integration (risk level → safety route) ────────────────────
class TestPipelineIntegration:
    """End-to-end: verify risk → safety route mapping is consistent."""

    def test_low_maps_to_normal_or_supportive(self):
        result = determine_safety_route("LOW")
        assert result.route in ("NORMAL", "SUPPORTIVE")

    def test_moderate_maps_to_supportive(self):
        result = determine_safety_route("MODERATE")
        assert result.route == "SUPPORTIVE"

    def test_high_maps_to_high_risk(self):
        result = determine_safety_route("HIGH")
        assert result.route == "HIGH_RISK"

    def test_critical_maps_to_critical(self):
        result = determine_safety_route("CRITICAL")
        assert result.route == "CRITICAL"

    def test_crisis_resources_only_for_high_and_critical(self):
        low_result = determine_safety_route("LOW")
        mod_result = determine_safety_route("MODERATE")
        high_result = determine_safety_route("HIGH")
        crit_result = determine_safety_route("CRITICAL")

        assert not low_result.crisis_resources_shown
        assert not mod_result.crisis_resources_shown
        assert high_result.crisis_resources_shown
        assert crit_result.crisis_resources_shown

    def test_flagged_only_for_high_and_critical(self):
        assert not determine_safety_route("LOW").flagged
        assert not determine_safety_route("MODERATE").flagged
        assert determine_safety_route("HIGH").flagged
        assert determine_safety_route("CRITICAL").flagged
