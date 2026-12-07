"""Dashboard response schemas."""
from typing import Optional
from pydantic import BaseModel


class DashboardSummary(BaseModel):
    total_sessions: int
    total_messages: int
    total_screenings: int
    top_emotion: Optional[str]
    latest_risk_level: Optional[str]
    latest_screening_severity: Optional[str]


class EmotionCount(BaseModel):
    emotion: str
    count: int


class EmotionDistribution(BaseModel):
    emotions: list[EmotionCount]


class ScreeningDataPoint(BaseModel):
    id: int
    screening_type: str
    score: int
    max_score: int
    severity: str
    safety_flagged: bool
    created_at: str  # ISO string for Chart.js


class ScreeningHistory(BaseModel):
    screenings: list[ScreeningDataPoint]


class RiskDataPoint(BaseModel):
    risk_level: str
    created_at: str


class RiskHistory(BaseModel):
    risks: list[RiskDataPoint]


# ─── Screening analytics (interactive dashboard) ─────────────────────────────

class ScreeningRecordOut(BaseModel):
    id: int
    screening_type: str            # PHQ9 | GAD7
    label: str                     # PHQ-9 | GAD-7
    score: int
    max_score: int
    percent: float                 # score / max_score * 100 — lets PHQ-9 and GAD-7 share one axis
    severity: str
    created_at: str                # ISO timestamp
    answers: list[int]
    functional_impact: Optional[int] = None
    functional_impact_label: Optional[str] = None
    safety_flagged: bool = False
    previous_score: Optional[int] = None   # previous screening of the same type
    change: Optional[int] = None           # score - previous_score
    change_text: str = ""


class QuestionStat(BaseModel):
    index: int
    label: str                     # official item wording
    average: float                 # mean item score across the filtered screenings (0–3)
    counts: dict[str, int]         # {"0": n, "1": n, "2": n, "3": n}


class TypeAnalytics(BaseModel):
    screening_type: str
    label: str
    max_score: int
    bands: list[dict]              # [{min, max, label}] — standard severity ranges
    count: int
    latest: Optional[ScreeningRecordOut] = None
    overall_change: Optional[int] = None   # latest - first within the filter
    summary_text: Optional[str] = None     # plain-language explanation of the latest score
    question_stats: list[QuestionStat]
    severity_distribution: dict[str, int]


class ScreeningFilters(BaseModel):
    screening_type: str            # ALL | PHQ9 | GAD7
    start: Optional[str] = None
    end: Optional[str] = None


class ScreeningAnalytics(BaseModel):
    filters: ScreeningFilters
    total: int
    records: list[ScreeningRecordOut]      # oldest → newest
    phq9: TypeAnalytics
    gad7: TypeAnalytics
    disclaimer: str
