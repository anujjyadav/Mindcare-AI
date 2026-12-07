"""Screening request/response schemas."""
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, field_validator


class ScreeningQuestionOut(BaseModel):
    index: int
    text: str                              # official, validated wording — never altered
    explanation: Optional[str] = None      # simplified helper text (NOT part of the validated instrument)


class ImpactQuestionOut(BaseModel):
    text: str
    options: list[dict]                    # [{value: int, label: str}]
    note: str


class ScreeningInfoOut(BaseModel):
    type: str
    title: str
    questions: list[ScreeningQuestionOut]
    options: list[dict]                    # [{value: int, label: str}]
    prompt: str = ""
    period: str = "Over the last two weeks"
    max_score: int = 0
    bands: list[dict] = []                 # [{min, max, label}]
    impact_question: Optional[ImpactQuestionOut] = None
    safety_item_index: Optional[int] = None
    source: str = ""
    disclaimer: str = ""


class SubmitScreeningRequest(BaseModel):
    answers: list[int]                     # one int per question, 0–3
    functional_impact: Optional[int] = None  # optional impact item, 0–3 — NOT scored

    @field_validator("answers")
    @classmethod
    def validate_answers(cls, v: list[int]) -> list[int]:
        for ans in v:
            if ans not in (0, 1, 2, 3):
                raise ValueError(f"Each answer must be 0, 1, 2, or 3; got {ans}")
        return v

    @field_validator("functional_impact")
    @classmethod
    def validate_impact(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v not in (0, 1, 2, 3):
            raise ValueError(f"functional_impact must be 0, 1, 2, or 3; got {v}")
        return v


class SafetyFollowupQuestionOut(BaseModel):
    id: str
    text: str
    options: list[dict]                    # [{value: str, label: str}]


class ScreeningSafetyOut(BaseModel):
    """Shown when PHQ-9 item 9 is answered above zero."""
    level: str                             # CHECK_IN (item 9 = 1) | ELEVATED (item 9 = 2 or 3)
    message: str
    resources: list[str]
    follow_up_questions: list[SafetyFollowupQuestionOut]


class SafetyFollowupRequest(BaseModel):
    answers: dict[str, str]                # {question_id: "yes" | "no" | "unsure"}

    @field_validator("answers")
    @classmethod
    def validate_followup(cls, v: dict[str, str]) -> dict[str, str]:
        allowed = {"yes", "no", "unsure"}
        for key, val in v.items():
            if val not in allowed:
                raise ValueError(f"Answer for '{key}' must be yes, no or unsure.")
        return v


class SafetyFollowupOut(BaseModel):
    screening_id: int
    route: str                             # CRITICAL | HIGH_RISK | SUPPORTIVE
    message: str
    resources: list[str]
    crisis_resources_shown: bool


class ScreeningResultOut(BaseModel):
    id: int
    screening_type: str
    score: int
    max_score: int
    severity: str
    safety_flagged: bool
    answers: list[int]
    created_at: datetime
    interpretation: str
    functional_impact: Optional[int] = None
    functional_impact_label: Optional[str] = None
    safety: Optional[ScreeningSafetyOut] = None
    safety_followup_route: Optional[str] = None

    model_config = {"from_attributes": True}
