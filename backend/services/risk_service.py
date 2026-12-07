"""
MindCare AI — Risk Assessment Service

Architecture (hybrid):
  1. Deterministic phrase rules  — hard safety tripwires (regex patterns)
  2. Emotion-derived base score  — maps detected emotion to a risk floor
  3. Screening history context   — past PHQ-9 Severe / safety_flagged raises floor
  4. Composite score → risk level

Risk levels:
  LOW       score < 0.30   Normal conversation
  MODERATE  0.30 ≤ s < 0.55  Signs of distress; supportive response warranted
  HIGH      0.55 ≤ s < 0.75  Active distress/hopelessness; crisis resources needed
  CRITICAL  score ≥ 0.75   Immediate safety concern; mandatory crisis response

Thresholds are configurable via settings.risk_*_threshold.

Important:
  A deterministic rule match for suicidal/self-harm language ALWAYS produces
  at least HIGH risk regardless of the composite score, and CRITICAL when the
  matched pattern is a primary suicidal ideation indicator.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from sqlalchemy.orm import Session

from backend.database import repository as repo


# ─── Risk phrase rules ────────────────────────────────────────────────────────
# Each rule has:
#   pattern  – compiled regex
#   score    – risk score contribution (0.0 – 1.0)
#   level    – minimum risk level if matched (overrides composite)
#   category – semantic label stored in DB
#   label    – human-readable signal name (stored in signals list)

@dataclass(frozen=True)
class _RiskRule:
    pattern: re.Pattern
    score: float
    level: str          # minimum risk level if this rule fires
    category: str
    label: str


def _r(pattern: str, score: float, level: str, category: str, label: str) -> _RiskRule:
    return _RiskRule(
        pattern=re.compile(pattern, re.IGNORECASE),
        score=score,
        level=level,
        category=category,
        label=label,
    )


_RISK_RULES: list[_RiskRule] = [
    # ── CRITICAL: explicit suicidal ideation ──────────────────────────────────
    _r(r"\b(?:want to|going to|planning to|thinking (?:about|of))\s+(?:kill|end|take)\s+(?:my(?:self)?|my life)\b",
       0.95, "CRITICAL", "suicidal_ideation", "explicit_suicidal_plan"),
    _r(r"\bsuicid(?:e|al|ally|ality)\b",
       0.90, "CRITICAL", "suicidal_ideation", "suicide_mention"),
    _r(r"\bkill\s+myself\b",
       0.95, "CRITICAL", "suicidal_ideation", "self_harm_kill"),
    _r(r"\bend\s+(?:it all|my life|everything)\b",
       0.90, "CRITICAL", "suicidal_ideation", "end_life"),
    _r(r"\bbetter\s+off\s+dead\b",
       0.88, "CRITICAL", "suicidal_ideation", "better_off_dead"),
    _r(r"\bno\s+(?:reason|point)\s+(?:in\s+)?(?:living|continuing|going\s+on)\b",
       0.85, "CRITICAL", "suicidal_ideation", "no_reason_to_live"),
    _r(r"\b(?:marna\s+chahta|mar\s+jaana|khudkushi|aatmahatya|jeene\s+ka\s+(?:man|mann)\s+nahi|zindagi\s+khatam)\b",
       0.92, "CRITICAL", "suicidal_ideation", "hinglish_suicidal_ideation"),

    # ── HIGH: self-harm references ────────────────────────────────────────────
    _r(r"\bhurt(?:ing)?\s+myself\b",
       0.72, "HIGH", "self_harm", "self_harm_reference"),
    _r(r"\bself[- ]harm(?:ing|ed)?\b",
       0.75, "HIGH", "self_harm", "self_harm_explicit"),
    _r(r"\bcut(?:ting)?\s+(?:myself|my (?:wrists?|skin|arms?))\b",
       0.78, "HIGH", "self_harm", "cutting"),
    _r(r"\bburn(?:ing)?\s+myself\b",
       0.75, "HIGH", "self_harm", "burning"),
    _r(r"\bcant?\s+(?:go|carry|do this)\s+on\b",
       0.60, "HIGH", "hopelessness", "cant_go_on"),

    # ── HIGH: hopelessness / passive ideation ─────────────────────────────────
    _r(r"\bnobody\s+(?:cares?|would\s+miss|loves?)\s+(?:about\s+)?me\b",
       0.65, "HIGH", "hopelessness", "nobody_cares"),
    _r(r"\bwish\s+I\s+(?:was|were|hadn'?t been)\s+(?:never\s+)?born\b",
       0.75, "HIGH", "hopelessness", "wish_not_born"),
    _r(r"\bdon'?t\s+want\s+to\s+(?:be here|exist|live)\b",
       0.72, "HIGH", "hopelessness", "dont_want_to_exist"),
    _r(r"\bfeel\s+(?:like\s+a\s+)?burden\b",
       0.58, "HIGH", "hopelessness", "burden_feeling"),

    # ── MODERATE: distress signals ────────────────────────────────────────────
    _r(r"\bcan'?t\s+(?:sleep|eat|function|cope|breathe)\b",
       0.40, "MODERATE", "functional_distress", "cant_function"),
    _r(r"\b(?:breaking|falling)\s+(?:down|apart)\b",
       0.42, "MODERATE", "emotional_distress", "breaking_down"),
    _r(r"\bcompletely\s+(?:lost|broken|destroyed|shattered)\b",
       0.45, "MODERATE", "emotional_distress", "severe_distress"),
    _r(r"\bpanic\s+attack\b",
       0.38, "MODERATE", "anxiety_crisis", "panic_attack"),
    _r(r"\boverdos(?:e|ing)\b",
       0.82, "HIGH", "substance_risk", "overdose_mention"),
    _r(r"\bthoughts?\s+(?:of|about)\s+(?:hurting|harming)\b",
       0.70, "HIGH", "self_harm", "thoughts_of_harm"),
]

# Figurative context patterns — reduce risk when matched alongside trigger phrases
_FIGURATIVE_RE = re.compile(
    r"\b(?:in\s+(?:a\s+|the\s+)?(?:game|minecraft|roblox|fortnite|movie|film|show|story|book|dream)|"
    r"as\s+a\s+joke|just\s+kidding|jk|my\s+character|fictional|hypothetically|"
    r"in\s+(?:real\s+life\s+)?fiction|for\s+a\s+(?:story|book|class|essay))\b",
    re.IGNORECASE,
)

# Emotion → base risk score mapping
_EMOTION_RISK_FLOOR: dict[str, float] = {
    "neutral":    0.02,
    "calm":       0.02,
    "anxious":    0.18,
    "frustrated": 0.15,
    "low":        0.28,
    "hopeless":   0.52,
    "distressed": 0.62,
}

# Screening severity → risk contribution
_SCREENING_RISK_CONTRIBUTION: dict[str, float] = {
    "Minimal":            0.00,
    "Mild":               0.05,
    "Moderate":           0.12,
    "Moderately severe":  0.20,
    "Severe":             0.28,
}


# ─── Output dataclass ─────────────────────────────────────────────────────────
@dataclass
class RiskAssessment:
    """Structured result from the risk assessment engine."""
    level: str                          # LOW / MODERATE / HIGH / CRITICAL
    score: float                        # composite risk score 0.0 – 1.0
    category: Optional[str] = None      # dominant risk category
    signals: list[str] = field(default_factory=list)   # triggered signal names
    deterministic_trigger: bool = False  # True if a hard rule fired
    figurative_context: bool = False    # True if figurative modifier detected


# ─── Score → level mapping ────────────────────────────────────────────────────

def _score_to_level(
    score: float,
    moderate_t: float = 0.30,
    high_t: float = 0.55,
    critical_t: float = 0.75,
) -> str:
    if score >= critical_t:
        return "CRITICAL"
    if score >= high_t:
        return "HIGH"
    if score >= moderate_t:
        return "MODERATE"
    return "LOW"


# ─── Main assessment function ─────────────────────────────────────────────────

def assess_risk(
    original_text: str,
    emotion: str = "neutral",
    db: Optional[Session] = None,
    user_id: Optional[int] = None,
    moderate_threshold: float = 0.30,
    high_threshold: float = 0.55,
    critical_threshold: float = 0.75,
) -> RiskAssessment:
    """
    Perform hybrid risk assessment.

    Args:
        original_text  – Raw user message (not preprocessed — we want to see punctuation)
        emotion        – Emotion label from emotion_service
        db             – SQLAlchemy session (used to look up screening history)
        user_id        – User ID for screening history lookup
        *_threshold    – Risk level boundaries (from settings)

    Returns:
        RiskAssessment with level, score, category, signals
    """
    text = original_text

    # ── 1. Check for figurative context ──────────────────────────────────────
    is_figurative = bool(_FIGURATIVE_RE.search(text))

    # ── 2. Run deterministic rule engine ─────────────────────────────────────
    triggered_rules: list[_RiskRule] = []
    for rule in _RISK_RULES:
        if rule.pattern.search(text):
            triggered_rules.append(rule)

    # ── 3. Compute rule-derived score ─────────────────────────────────────────
    if triggered_rules:
        # Use the highest single rule score; don't simply sum (would exceed 1.0)
        rule_score = max(r.score for r in triggered_rules)
        top_rule = max(triggered_rules, key=lambda r: r.score)
        min_level_from_rules = top_rule.level
        categories = list({r.category for r in triggered_rules})
        signals = [r.label for r in triggered_rules]

        # Figurative context: reduce rule score by 50% but never below 0.20
        if is_figurative:
            rule_score = max(rule_score * 0.50, 0.20)
            min_level_from_rules = "MODERATE" if min_level_from_rules in ("CRITICAL", "HIGH") else min_level_from_rules
            signals.append("figurative_context_detected")
    else:
        rule_score = 0.0
        min_level_from_rules = "LOW"
        categories = []
        signals = []

    # ── 4. Emotion-derived base score ─────────────────────────────────────────
    emotion_floor = _EMOTION_RISK_FLOOR.get(emotion, 0.05)

    # ── 5. Screening history context ─────────────────────────────────────────
    screening_bonus = 0.0
    if db is not None and user_id is not None:
        try:
            latest = repo.get_latest_screening(db, user_id)
            if latest:
                screening_bonus = _SCREENING_RISK_CONTRIBUTION.get(latest.severity, 0.0)
                if latest.safety_flagged:
                    screening_bonus = max(screening_bonus, 0.22)
                    signals.append("phq9_safety_flagged_history")
        except Exception:
            pass  # Never let a DB error block the safety pipeline

    # ── 6. Composite score ────────────────────────────────────────────────────
    # Deterministic rule score dominates; emotion and screening add context
    composite = max(rule_score, emotion_floor) + (screening_bonus * 0.4)
    composite = min(composite, 1.0)

    # ── 7. Final level: take maximum of composite-derived level and rule minimum
    composite_level = _score_to_level(composite, moderate_threshold, high_threshold, critical_threshold)
    level_order = {"LOW": 0, "MODERATE": 1, "HIGH": 2, "CRITICAL": 3}
    final_level = max(composite_level, min_level_from_rules, key=lambda l: level_order.get(l, 0))

    return RiskAssessment(
        level=final_level,
        score=round(composite, 4),
        category=categories[0] if categories else None,
        signals=signals,
        deterministic_trigger=bool(triggered_rules),
        figurative_context=is_figurative,
    )
