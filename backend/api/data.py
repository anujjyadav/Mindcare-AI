"""
MindCare AI — Data API Routes
GET    /api/data   → return all authenticated user's data
DELETE /api/data   → delete all authenticated user's data
"""
from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from backend.api.auth import get_current_user
from backend.database import repository as repo
from backend.database.database import get_db
from backend.database.models import User

router = APIRouter(prefix="/api/data", tags=["data"])


@router.get("")
def get_data(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """
    Return all data owned by the authenticated user.
    Used by the 'Your Data' page.
    """
    raw = repo.get_all_user_data(db, current_user.id)

    # Serialize manually (avoid circular ORM references)
    sessions = [
        {"id": s.id, "title": s.title, "started_at": s.started_at.isoformat(), "updated_at": s.updated_at.isoformat()}
        for s in raw["sessions"]
    ]
    messages = [
        {
            "id": m.id,
            "session_id": m.session_id,
            "role": m.role.value,
            "content": m.content,
            "created_at": m.created_at.isoformat(),
        }
        for m in raw["messages"]
    ]
    emotions = [
        {
            "id": e.id,
            "message_id": e.message_id,
            "emotion": e.emotion,
            "confidence": e.confidence,
            "model_name": e.model_name,
            "created_at": e.created_at.isoformat(),
        }
        for e in raw["emotions"]
    ]
    risks = [
        {
            "id": r.id,
            "message_id": r.message_id,
            "risk_level": r.risk_level,
            "score": r.score,
            "category": r.category,
            "created_at": r.created_at.isoformat(),
        }
        for r in raw["risks"]
    ]
    screenings = [
        {
            "id": s.id,
            "screening_type": s.screening_type.value,
            "score": s.score,
            "severity": s.severity,
            "safety_flagged": s.safety_flagged,
            "functional_impact": s.functional_impact,
            "answers": s.answers,
            "created_at": s.created_at.isoformat(),
        }
        for s in raw["screenings"]
    ]
    from backend.services import profile_service
    profile = profile_service.get_profile_view(db, current_user.id)

    return {
        "user_id": current_user.id,
        "summary": {
            "sessions": len(sessions),
            "messages": len(messages),
            "emotions": len(emotions),
            "screenings": len(screenings),
        },
        "profile": profile,
        "sessions": sessions,
        "messages": messages,
        "emotions": emotions,
        "risks": risks,
        "screenings": screenings,
    }


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
def delete_data(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """
    Delete ALL data owned by the authenticated user.
    The user account itself is kept. Sessions, messages, screenings, emotion and risk results are removed.
    """
    repo.delete_user_data(db, current_user.id)
    return None
