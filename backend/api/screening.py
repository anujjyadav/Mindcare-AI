"""
MindCare AI — Screening API Routes
GET  /api/screening/phq9                       → questions + options (official wording + helper text)
POST /api/screening/phq9                       → submit answers, get authoritative result
GET  /api/screening/gad7
POST /api/screening/gad7
GET  /api/screening/history                    → all past results
POST /api/screening/{id}/safety-followup       → item-9 safety check-in answers
"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.api.auth import get_current_user
from backend.database.database import get_db
from backend.database.models import User
from backend.schemas.screening import (
    SafetyFollowupOut,
    SafetyFollowupRequest,
    ScreeningInfoOut,
    ScreeningResultOut,
    SubmitScreeningRequest,
)
from backend.services import screening_service

router = APIRouter(prefix="/api/screening", tags=["screening"])


@router.get("/phq9", response_model=ScreeningInfoOut)
def phq9_info():
    """Return PHQ-9 questions and response options."""
    return screening_service.get_screening_info("PHQ9")


@router.post("/phq9", response_model=ScreeningResultOut, status_code=201)
def phq9_submit(
    body: SubmitScreeningRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Submit PHQ-9 answers and receive a scored result."""
    return screening_service.submit_screening(
        db, user_id=current_user.id, instrument_key="PHQ9",
        answers=body.answers, functional_impact=body.functional_impact,
    )


@router.get("/gad7", response_model=ScreeningInfoOut)
def gad7_info():
    """Return GAD-7 questions and response options."""
    return screening_service.get_screening_info("GAD7")


@router.post("/gad7", response_model=ScreeningResultOut, status_code=201)
def gad7_submit(
    body: SubmitScreeningRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Submit GAD-7 answers and receive a scored result."""
    return screening_service.submit_screening(
        db, user_id=current_user.id, instrument_key="GAD7",
        answers=body.answers, functional_impact=body.functional_impact,
    )


@router.get("/history", response_model=list[ScreeningResultOut])
def screening_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return all past screening results for the authenticated user."""
    return screening_service.get_screening_history(db, user_id=current_user.id)


@router.post("/{screening_id}/safety-followup", response_model=SafetyFollowupOut)
def screening_safety_followup(
    screening_id: int,
    body: SafetyFollowupRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Answer the safety check-in shown after PHQ-9 item 9 > 0.
    Ownership is enforced: a user can only follow up on their own screening.
    """
    return screening_service.submit_safety_followup(
        db, user_id=current_user.id, screening_id=screening_id, answers=body.answers
    )
