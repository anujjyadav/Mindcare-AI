"""
MindCare AI — Chat API Routes (Phase 3)

POST   /api/chat/sessions
GET    /api/chat/sessions
GET    /api/chat/sessions/{session_id}
DELETE /api/chat/sessions/{session_id}
POST   /api/chat/message       — blocking; full reply in JSON
POST   /api/chat/stream        — Server-Sent Events; streams LLM chunks
"""
import logging

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from backend.api.auth import get_current_user
from backend.database.database import get_db
from backend.database.models import User
from backend.schemas.chat import (
    AnalysisOut,
    CreateSessionRequest,
    EmotionOut,
    MessageOut,
    RiskOut,
    SafetyOut,
    SendMessageRequest,
    SendMessageResponse,
    SessionDetailOut,
    SessionOut,
)
from backend.services import chat_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/chat", tags=["chat"])


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _message_out(msg) -> MessageOut:
    """Convert a Message ORM row → MessageOut schema."""
    emotion      = msg.emotion_result.emotion     if msg.emotion_result else None
    emotion_conf = msg.emotion_result.confidence  if msg.emotion_result else None
    risk         = msg.risk_result.risk_level     if msg.risk_result    else None
    safety_route = msg.risk_result.safety_route   if msg.risk_result    else None
    return MessageOut(
        id=msg.id,
        session_id=msg.session_id,
        role=msg.role.value,
        content=msg.content,
        created_at=msg.created_at,
        emotion=emotion,
        emotion_confidence=emotion_conf,
        risk_level=risk,
        safety_route=safety_route,
    )


# ─── Session endpoints ────────────────────────────────────────────────────────

@router.post("/sessions", response_model=SessionOut, status_code=status.HTTP_201_CREATED)
def create_session(
    body: CreateSessionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Create a new chat session."""
    session = chat_service.create_session(db, user_id=current_user.id, title=body.title)
    return SessionOut.model_validate(session)


@router.get("/sessions", response_model=list[SessionOut])
def list_sessions(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List all chat sessions for the authenticated user."""
    sessions = chat_service.list_sessions(db, user_id=current_user.id)
    return [SessionOut.model_validate(s) for s in sessions]


@router.get("/sessions/{session_id}", response_model=SessionDetailOut)
def get_session(
    session_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return a session and all its messages. Enforces ownership."""
    session = chat_service.get_session_detail(db, session_id=session_id, user_id=current_user.id)
    messages = [_message_out(m) for m in session.messages]
    return SessionDetailOut(
        id=session.id,
        user_id=session.user_id,
        title=session.title,
        started_at=session.started_at,
        updated_at=session.updated_at,
        messages=messages,
    )


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(
    session_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete a session and all its messages. Enforces ownership."""
    chat_service.delete_session(db, session_id=session_id, user_id=current_user.id)
    return None


# ─── Blocking message endpoint ────────────────────────────────────────────────

@router.post("/message", response_model=SendMessageResponse)
async def send_message(
    body: SendMessageRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Send a message and receive the full AI reply in a single JSON response.
    Runs the complete pipeline:
      preprocess → emotion → risk → safety → context → LLM → DB → response

    The streaming endpoint (/api/chat/stream) provides a better UX for the
    frontend — this endpoint is kept for testing and non-streaming clients.
    """
    user_msg, assistant_msg, emotion_pred, risk, safety = await chat_service.send_message(
        db,
        session_id=body.session_id,
        user_id=current_user.id,
        content=body.content,
    )

    analysis = AnalysisOut(
        emotion=EmotionOut(
            label=emotion_pred.emotion,
            confidence=round(emotion_pred.confidence, 4),
            model=emotion_pred.model_name,
        ),
        risk=RiskOut(
            level=risk.level,
            score=risk.score,
            category=risk.category,
            signals=risk.signals,
        ),
        safety=SafetyOut(
            route=safety.route,
            flagged=safety.flagged,
            crisis_resources_shown=safety.crisis_resources_shown,
        ),
    )

    return SendMessageResponse(
        user_message=_message_out(user_msg),
        assistant_message=_message_out(assistant_msg),
        analysis=analysis,
    )


# ─── Streaming endpoint (SSE) ─────────────────────────────────────────────────

@router.post("/stream")
async def stream_message(
    body: SendMessageRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Send a message and stream the AI reply via Server-Sent Events.

    Event types emitted (in order):
      {"type": "analysis", "emotion": {...}, "risk": {...}, "safety": {...}}
      {"type": "chunk",    "text": "partial text..."}   ← repeated
      {"type": "done",     "message_id": N, "session_id": N}

    On error a {"type": "error", "detail": "..."} event is sent.

    The frontend reads the EventSource stream and appends chunks to the
    message bubble as they arrive, creating the typewriter effect.
    """
    async def event_generator():
        import json
        try:
            async for sse_line in chat_service.stream_message(
                db=db,
                session_id=body.session_id,
                user_id=current_user.id,
                content=body.content,
            ):
                yield sse_line
        except Exception as exc:
            logger.error("Streaming error: %s", exc, exc_info=True)
            error_payload = {"type": "error", "detail": "I'm having trouble responding right now. Please try again."}
            yield f"data: {json.dumps(error_payload)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",       # disable nginx buffering
            "Connection": "keep-alive",
        },
    )
