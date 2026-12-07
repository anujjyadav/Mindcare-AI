"""Chat request/response schemas — Phase 2 expanded with structured analysis."""
from datetime import datetime
from typing import Optional

from pydantic import BaseModel


# ─── Session ─────────────────────────────────────────────────────────────────
class CreateSessionRequest(BaseModel):
    title: Optional[str] = None


class SessionOut(BaseModel):
    id: int
    user_id: int
    title: Optional[str]
    started_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


# ─── Messages ────────────────────────────────────────────────────────────────
class MessageOut(BaseModel):
    id: int
    session_id: int
    role: str
    content: str
    created_at: datetime
    emotion: Optional[str] = None
    emotion_confidence: Optional[float] = None
    risk_level: Optional[str] = None
    safety_route: Optional[str] = None

    model_config = {"from_attributes": True}


class SessionDetailOut(SessionOut):
    messages: list[MessageOut] = []


# ─── Send message ─────────────────────────────────────────────────────────────
class SendMessageRequest(BaseModel):
    session_id: int
    content: str


# ─── Structured analysis (Phase 2) ───────────────────────────────────────────
class EmotionOut(BaseModel):
    label: str
    confidence: float
    model: str


class RiskOut(BaseModel):
    level: str             # LOW / MODERATE / HIGH / CRITICAL
    score: float           # 0.0 – 1.0
    category: Optional[str] = None
    signals: list[str] = []


class SafetyOut(BaseModel):
    route: str             # NORMAL / SUPPORTIVE / HIGH_RISK / CRITICAL
    flagged: bool
    crisis_resources_shown: bool


class AnalysisOut(BaseModel):
    emotion: EmotionOut
    risk: RiskOut
    safety: SafetyOut


class SendMessageResponse(BaseModel):
    user_message: MessageOut
    assistant_message: MessageOut
    analysis: AnalysisOut
