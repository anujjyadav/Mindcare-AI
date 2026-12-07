"""
MindCare AI — Dashboard API Routes
GET /api/dashboard/summary
GET /api/dashboard/emotions
GET /api/dashboard/screenings
GET /api/dashboard/risk
"""
from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.api.auth import get_current_user
from backend.database import repository as repo
from backend.database.database import get_db
from backend.database.models import User
from backend.schemas.dashboard import (
    DashboardSummary,
    EmotionCount,
    EmotionDistribution,
    RiskDataPoint,
    RiskHistory,
    ScreeningAnalytics,
    ScreeningDataPoint,
    ScreeningHistory,
)
from backend.services import dashboard_service

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])

_MAX_SCORES = {"PHQ9": 27, "GAD7": 21}


@router.get("/screening-analytics", response_model=ScreeningAnalytics)
def screening_analytics(
    screening_type: Optional[str] = Query(None, description="PHQ9, GAD7 or omit for both"),
    start: Optional[date] = Query(None, description="Include screenings on/after this date (YYYY-MM-DD)"),
    end: Optional[date] = Query(None, description="Include screenings on/before this date (YYYY-MM-DD)"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Everything the interactive screening dashboard needs, computed from the authenticated
    user's own stored screenings: records, per-question stats, severity distribution, and
    change since the previous screening. Supports type and date-range filters.
    """
    if start and end and start > end:
        raise HTTPException(status_code=422, detail="'start' must not be after 'end'.")
    return dashboard_service.get_screening_analytics(
        db, current_user.id, screening_type=screening_type, start=start, end=end
    )


@router.get("/summary", response_model=DashboardSummary)
def summary(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Stat-card data for the dashboard."""
    total_sessions = repo.count_chat_sessions(db, current_user.id)
    total_messages = repo.count_user_messages(db, current_user.id)
    total_screenings = repo.count_screenings(db, current_user.id)

    emotion_counts = repo.get_emotion_counts_for_user(db, current_user.id)
    top_emotion = max(emotion_counts, key=emotion_counts.get) if emotion_counts else None

    latest_risk = repo.get_latest_risk_for_user(db, current_user.id)
    latest_risk_level = latest_risk.risk_level if latest_risk else None

    latest_screening = repo.get_latest_screening(db, current_user.id)
    latest_severity = latest_screening.severity if latest_screening else None

    return DashboardSummary(
        total_sessions=total_sessions,
        total_messages=total_messages,
        total_screenings=total_screenings,
        top_emotion=top_emotion,
        latest_risk_level=latest_risk_level,
        latest_screening_severity=latest_severity,
    )


@router.get("/emotions", response_model=EmotionDistribution)
def emotions(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Emotion distribution for the doughnut chart."""
    counts = repo.get_emotion_counts_for_user(db, current_user.id)
    return EmotionDistribution(
        emotions=[EmotionCount(emotion=k, count=v) for k, v in counts.items()]
    )


@router.get("/screenings", response_model=ScreeningHistory)
def screenings(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Screening scores over time for the line chart."""
    records = repo.get_screenings_for_user(db, current_user.id)
    return ScreeningHistory(
        screenings=[
            ScreeningDataPoint(
                id=r.id,
                screening_type=r.screening_type.value,
                score=r.score,
                max_score=_MAX_SCORES.get(r.screening_type.value, 27),
                severity=r.severity,
                safety_flagged=r.safety_flagged,
                created_at=r.created_at.isoformat(),
            )
            for r in records
        ]
    )


@router.get("/risk", response_model=RiskHistory)
def risk(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Risk level history (for Phase 2 risk trend chart)."""
    from backend.database.models import RiskResult, Message, ChatSession, MessageRole
    from sqlalchemy import asc

    rows = (
        db.query(RiskResult)
        .join(Message, Message.id == RiskResult.message_id)
        .join(ChatSession, ChatSession.id == Message.session_id)
        .filter(ChatSession.user_id == current_user.id, Message.role == MessageRole.user)
        .order_by(asc(RiskResult.created_at))
        .limit(200)
        .all()
    )
    return RiskHistory(
        risks=[RiskDataPoint(risk_level=r.risk_level, created_at=r.created_at.isoformat()) for r in rows]
    )
