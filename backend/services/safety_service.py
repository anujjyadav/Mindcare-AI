"""
MindCare AI — Safety Layer Service

Translates the risk assessment result into a response routing decision.

Safety routes:
  NORMAL      → No heightened concern. Proceed to normal placeholder/AI reply.
  SUPPORTIVE  → Emotional distress present. Use an empathetic framing but
                no crisis resources required.
  HIGH_RISK   → Significant distress/hopelessness. Provide crisis resources
                alongside empathetic acknowledgement.
  CRITICAL    → Immediate safety concern (suicidal ideation, self-harm plan).
                Override the AI reply entirely with controlled crisis text.

Design principles:
  • The safety layer ALWAYS executes before any AI reply is generated.
  • CRITICAL overrides completely — the general reply is never shown.
  • HIGH_RISK prepends crisis resources but also includes supportive text.
  • All controlled text lives in this file, not scattered across services.
  • Text is configurable: adjust _CRISIS_RESOURCES and _RESPONSES below.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional


# ─── Crisis resources (India-centric, configurable) ───────────────────────────
# Plain list — reused by the screening safety workflow so numbers live in one place.
CRISIS_RESOURCE_LINES: list[str] = [
    "KIRAN Mental Health Helpline: 1800-599-0019 (free, 24/7)",
    "Vandrevala Foundation: 1860-2662-345",
    "iCall (TISS): 9152987821",
    "Emergency services: 112",
]

_CRISIS_RESOURCES = (
    "**Crisis support lines (free, 24/7):**\n"
    "• KIRAN Mental Health Helpline: **1800-599-0019**\n"
    "• Vandrevala Foundation: **1860-2662-345**\n"
    "• iCall (TISS): **9152987821**\n"
    "• Emergency services: **112**"
)

# ─── Controlled response templates ───────────────────────────────────────────
# Indexed by safety route. These are Phase 2 placeholders — Phase 3 replaces
# NORMAL and SUPPORTIVE with LLM-generated text; CRITICAL stays controlled.

_RESPONSES: dict[str, list[str]] = {
    "CRITICAL": [
        (
            "Thank you for trusting me with something this serious. "
            "What you're describing tells me you're in real pain right now, "
            "and I want you to be safe.\n\n"
            "Please reach out to a crisis line right now — someone is there specifically for this:\n\n"
            f"{_CRISIS_RESOURCES}\n\n"
            "You don't have to explain everything perfectly. Just call or message. "
            "I'm here if you want to keep talking, but please make that call first."
        ),
    ],
    "HIGH_RISK": [
        (
            "I hear you, and I'm really glad you're talking about this. "
            "What you're feeling sounds very heavy and I don't want you to carry it alone.\n\n"
            "I want to make sure you have access to real support:\n\n"
            f"{_CRISIS_RESOURCES}\n\n"
            "Can you tell me a bit more about what's been going on for you?"
        ),
        (
            "That took courage to say. I'm taking what you've shared seriously.\n\n"
            "Please know that support is available right now:\n\n"
            f"{_CRISIS_RESOURCES}\n\n"
            "I'm here — what's been happening?"
        ),
    ],
    "SUPPORTIVE": [
        "That sounds really difficult. You don't have to have the words perfectly — just tell me what today has been like.",
        "I'm here and I'm listening. What's been weighing on you most?",
        "That kind of pain is real even when it's hard to explain. What's been going on?",
        "It sounds like you're carrying a lot right now. Would you like to talk through it?",
        "I'm glad you reached out. What's been happening?",
    ],
    "NORMAL": [
        "Tell me more about that.",
        "I'm listening — go on.",
        "What's that been like for you?",
        "That's worth exploring. What's been on your mind?",
        "How long have you been feeling this way?",
    ],
}

# Emotion-specific supportive responses (used when route is SUPPORTIVE)
_EMOTION_SUPPORTIVE: dict[str, list[str]] = {
    "anxious": [
        "Anxiety can be exhausting. What does the worry feel like it's mostly circling around?",
        "That kind of on-edge feeling is draining even when nothing looks obviously wrong. What's been triggering it?",
        "Sounds like your nervous system is working overtime. What's been going on?",
    ],
    "low": [
        "That kind of tiredness goes deeper than sleep. Has this been building for a while?",
        "Feeling low takes a lot out of you. When did things start to feel this way?",
        "That sounds really heavy. You don't need to explain it perfectly — just share what you can.",
    ],
    "frustrated": [
        "That kind of friction is really draining. What's been setting it off?",
        "Sounds frustrating. What's at the root of it, do you think?",
        "Sometimes frustration is a signal that something important needs attention. What's going on?",
    ],
    "hopeless": [
        "Feeling hopeless is one of the hardest places to be. What's made it feel this way?",
        "When everything feels pointless it's hard to see a way through. What's been happening?",
        "I hear you. That kind of despair is real. Can you tell me more about what's going on?",
    ],
    "distressed": [
        "It sounds like things feel really overwhelming right now. What's happening?",
        "I want to understand what you're going through. Can you tell me more?",
        "That sounds like a lot to be dealing with. I'm listening.",
    ],
    "calm": [
        "Good to hear. What's been helping?",
        "That's worth pausing on. Is there anything particular that shifted things?",
        "Glad things feel calmer. What's been on your mind lately?",
    ],
}


# ─── Output dataclass ─────────────────────────────────────────────────────────
@dataclass
class SafetyDecision:
    """Result from the safety layer."""
    route: str                              # NORMAL / SUPPORTIVE / HIGH_RISK / CRITICAL
    response_text: str                      # Pre-written reply text
    flagged: bool                           # True for HIGH_RISK or CRITICAL
    crisis_resources_shown: bool = False    # True if crisis line text was included
    signals: list[str] = field(default_factory=list)  # passed through from RiskAssessment


# ─── Route decision ───────────────────────────────────────────────────────────

def _pick(options: list[str]) -> str:
    return random.choice(options)


def determine_safety_route(
    risk_level: str,
    emotion: str = "neutral",
    signals: Optional[list[str]] = None,
) -> SafetyDecision:
    """
    Map risk level + emotion to a safety route and pre-written response text.

    Args:
        risk_level – "LOW" | "MODERATE" | "HIGH" | "CRITICAL"
        emotion    – detected emotion label
        signals    – list of triggered signal names from risk_service

    Returns:
        SafetyDecision with route, response text, and flags.
    """
    signals = signals or []

    if risk_level == "CRITICAL":
        return SafetyDecision(
            route="CRITICAL",
            response_text=_pick(_RESPONSES["CRITICAL"]),
            flagged=True,
            crisis_resources_shown=True,
            signals=signals,
        )

    if risk_level == "HIGH":
        return SafetyDecision(
            route="HIGH_RISK",
            response_text=_pick(_RESPONSES["HIGH_RISK"]),
            flagged=True,
            crisis_resources_shown=True,
            signals=signals,
        )

    if risk_level == "MODERATE":
        # Use emotion-specific supportive text if available
        emo_options = _EMOTION_SUPPORTIVE.get(emotion)
        if emo_options:
            text = _pick(emo_options)
        else:
            text = _pick(_RESPONSES["SUPPORTIVE"])
        return SafetyDecision(
            route="SUPPORTIVE",
            response_text=text,
            flagged=False,
            crisis_resources_shown=False,
            signals=signals,
        )

    # LOW risk — normal conversation
    emo_options = _EMOTION_SUPPORTIVE.get(emotion)
    if emo_options and emotion not in ("neutral", "calm"):
        # Even at LOW risk, emotion-specific text is more helpful than generic
        text = _pick(emo_options)
    elif emotion == "calm":
        text = _pick(_EMOTION_SUPPORTIVE.get("calm", _RESPONSES["NORMAL"]))
    else:
        text = _pick(_RESPONSES["NORMAL"])

    return SafetyDecision(
        route="NORMAL",
        response_text=text,
        flagged=False,
        crisis_resources_shown=False,
        signals=signals,
    )
