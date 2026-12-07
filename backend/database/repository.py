"""
MindCare AI — Database Repository
All database queries live here. Routes/services never touch SQLAlchemy directly.
"""
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

from backend.database.models import (
    ChatSession,
    EmotionResult,
    Message,
    MessageRole,
    RiskResult,
    Screening,
    ScreeningType,
    User,
    UserProfile,
)


# ══════════════════════════════════════════════════════════════════════════════
# Users
# ══════════════════════════════════════════════════════════════════════════════

def get_user_by_id(db: Session, user_id: int) -> Optional[User]:
    return db.get(User, user_id)


def get_user_by_email(db: Session, email: str) -> Optional[User]:
    return db.query(User).filter(User.email == email).first()


def create_user(db: Session, name: str, email: str, password_hash: str, is_guest: bool = False) -> User:
    user = User(name=name, email=email, password_hash=password_hash, is_guest=is_guest)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def delete_user_data(db: Session, user_id: int) -> None:
    """
    Delete all data owned by *user_id* but keep the user record itself.
    The remembered profile details (name, facts) are erased; the user's
    memory on/off preference is kept.
    """
    # Cascade handles messages/emotions/risks via chat_sessions
    db.query(ChatSession).filter(ChatSession.user_id == user_id).delete(synchronize_session=False)
    db.query(Screening).filter(Screening.user_id == user_id).delete(synchronize_session=False)
    db.query(UserProfile).filter(UserProfile.user_id == user_id).update(
        {"preferred_name": None, "facts": None}, synchronize_session=False
    )
    db.commit()


# ══════════════════════════════════════════════════════════════════════════════
# User profile (remembered details — user-controlled)
# ══════════════════════════════════════════════════════════════════════════════

def get_profile(db: Session, user_id: int) -> Optional[UserProfile]:
    return db.query(UserProfile).filter(UserProfile.user_id == user_id).first()


def get_or_create_profile(db: Session, user_id: int) -> UserProfile:
    profile = get_profile(db, user_id)
    if profile is None:
        profile = UserProfile(user_id=user_id, memory_enabled=True)
        db.add(profile)
        db.commit()
        db.refresh(profile)
    return profile


def update_profile(
    db: Session,
    profile: UserProfile,
    *,
    preferred_name: Optional[str] = None,
    clear_name: bool = False,
    facts: Optional[dict] = None,
    clear_facts: bool = False,
    memory_enabled: Optional[bool] = None,
) -> UserProfile:
    if clear_name:
        profile.preferred_name = None
    elif preferred_name is not None:
        profile.preferred_name = preferred_name
    if clear_facts:
        profile.facts = None
    elif facts is not None:
        profile.facts = facts
    if memory_enabled is not None:
        profile.memory_enabled = memory_enabled
    profile.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(profile)
    return profile


# ══════════════════════════════════════════════════════════════════════════════
# Chat Sessions
# ══════════════════════════════════════════════════════════════════════════════

def create_chat_session(db: Session, user_id: int, title: Optional[str] = None) -> ChatSession:
    session = ChatSession(user_id=user_id, title=title)
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def get_chat_sessions(db: Session, user_id: int) -> list[ChatSession]:
    return (
        db.query(ChatSession)
        .filter(ChatSession.user_id == user_id)
        .order_by(ChatSession.updated_at.desc())
        .all()
    )


def get_chat_session(db: Session, session_id: int, user_id: int) -> Optional[ChatSession]:
    return (
        db.query(ChatSession)
        .options(joinedload(ChatSession.messages))
        .filter(ChatSession.id == session_id, ChatSession.user_id == user_id)
        .first()
    )


def get_chat_session_by_id(db: Session, session_id: int) -> Optional[ChatSession]:
    """Used internally — does NOT enforce ownership."""
    return db.get(ChatSession, session_id)


def update_session_title(db: Session, session: ChatSession, title: str) -> ChatSession:
    session.title = title
    session.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(session)
    return session


def touch_session(db: Session, session: ChatSession) -> None:
    session.updated_at = datetime.now(timezone.utc)
    db.commit()


def delete_chat_session(db: Session, session_id: int, user_id: int) -> bool:
    session = db.query(ChatSession).filter(
        ChatSession.id == session_id, ChatSession.user_id == user_id
    ).first()
    if not session:
        return False
    db.delete(session)
    db.commit()
    return True


# ══════════════════════════════════════════════════════════════════════════════
# Messages
# ══════════════════════════════════════════════════════════════════════════════

def create_message(db: Session, session_id: int, role: MessageRole, content: str) -> Message:
    msg = Message(session_id=session_id, role=role, content=content)
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return msg


def get_messages_for_session(db: Session, session_id: int) -> list[Message]:
    return (
        db.query(Message)
        .filter(Message.session_id == session_id)
        .order_by(Message.created_at.asc())
        .all()
    )


# ══════════════════════════════════════════════════════════════════════════════
# Emotion Results
# ══════════════════════════════════════════════════════════════════════════════

def create_emotion_result(
    db: Session,
    message_id: int,
    emotion: str,
    confidence: Optional[float] = None,
    model_name: str = "lexicon_v1",
) -> EmotionResult:
    er = EmotionResult(
        message_id=message_id,
        emotion=emotion,
        confidence=confidence,
        model_name=model_name,
    )
    db.add(er)
    db.commit()
    db.refresh(er)
    return er


def get_emotion_counts_for_user(db: Session, user_id: int) -> dict[str, int]:
    """Returns {emotion: count} aggregated across all user messages."""
    rows = (
        db.query(EmotionResult.emotion, func.count(EmotionResult.id))
        .join(Message, Message.id == EmotionResult.message_id)
        .join(ChatSession, ChatSession.id == Message.session_id)
        .filter(ChatSession.user_id == user_id, Message.role == MessageRole.user)
        .group_by(EmotionResult.emotion)
        .all()
    )
    return {emo: cnt for emo, cnt in rows}


# ══════════════════════════════════════════════════════════════════════════════
# Risk Results
# ══════════════════════════════════════════════════════════════════════════════

def create_risk_result(
    db: Session,
    message_id: int,
    risk_level: str,
    score: Optional[float] = None,
    category: Optional[str] = None,
    model_name: str = "hybrid_v2",
    safety_route: Optional[str] = None,
    signals: Optional[list] = None,
) -> RiskResult:
    rr = RiskResult(
        message_id=message_id,
        risk_level=risk_level,
        score=score,
        category=category,
        model_name=model_name,
        safety_route=safety_route,
        signals=signals,
    )
    db.add(rr)
    db.commit()
    db.refresh(rr)
    return rr



def get_latest_risk_for_user(db: Session, user_id: int) -> Optional[RiskResult]:
    return (
        db.query(RiskResult)
        .join(Message, Message.id == RiskResult.message_id)
        .join(ChatSession, ChatSession.id == Message.session_id)
        .filter(ChatSession.user_id == user_id)
        .order_by(RiskResult.created_at.desc())
        .first()
    )


# ══════════════════════════════════════════════════════════════════════════════
# Screenings
# ══════════════════════════════════════════════════════════════════════════════

def create_screening(
    db: Session,
    user_id: int,
    screening_type: ScreeningType,
    score: int,
    severity: str,
    answers: list[int],
    safety_flagged: bool,
    functional_impact: Optional[int] = None,
) -> Screening:
    s = Screening(
        user_id=user_id,
        screening_type=screening_type,
        score=score,
        severity=severity,
        answers=answers,
        safety_flagged=safety_flagged,
        functional_impact=functional_impact,
    )
    db.add(s)
    db.commit()
    db.refresh(s)
    return s


def get_screening_for_user(db: Session, screening_id: int, user_id: int) -> Optional[Screening]:
    """Owner-scoped lookup — returns None if the screening belongs to someone else."""
    return (
        db.query(Screening)
        .filter(Screening.id == screening_id, Screening.user_id == user_id)
        .first()
    )


def save_safety_followup(db: Session, screening: Screening, followup: dict) -> Screening:
    screening.safety_followup = followup
    db.commit()
    db.refresh(screening)
    return screening


def get_screenings_for_user(db: Session, user_id: int) -> list[Screening]:
    return (
        db.query(Screening)
        .filter(Screening.user_id == user_id)
        .order_by(Screening.created_at.asc())
        .all()
    )


def get_latest_screening(db: Session, user_id: int) -> Optional[Screening]:
    return (
        db.query(Screening)
        .filter(Screening.user_id == user_id)
        .order_by(Screening.created_at.desc())
        .first()
    )


# ══════════════════════════════════════════════════════════════════════════════
# Dashboard aggregations
# ══════════════════════════════════════════════════════════════════════════════

def count_chat_sessions(db: Session, user_id: int) -> int:
    return db.query(func.count(ChatSession.id)).filter(ChatSession.user_id == user_id).scalar() or 0


def count_user_messages(db: Session, user_id: int) -> int:
    return (
        db.query(func.count(Message.id))
        .join(ChatSession, ChatSession.id == Message.session_id)
        .filter(ChatSession.user_id == user_id, Message.role == MessageRole.user)
        .scalar()
        or 0
    )


def count_screenings(db: Session, user_id: int) -> int:
    return db.query(func.count(Screening.id)).filter(Screening.user_id == user_id).scalar() or 0


def get_all_user_data(db: Session, user_id: int) -> dict:
    """Bulk fetch for the Data page."""
    sessions = get_chat_sessions(db, user_id)
    session_ids = [s.id for s in sessions]

    messages = (
        db.query(Message)
        .filter(Message.session_id.in_(session_ids))
        .order_by(Message.created_at.desc())
        .all()
        if session_ids else []
    )
    message_ids = [m.id for m in messages]

    emotions = (
        db.query(EmotionResult)
        .filter(EmotionResult.message_id.in_(message_ids))
        .all()
        if message_ids else []
    )
    risks = (
        db.query(RiskResult)
        .filter(RiskResult.message_id.in_(message_ids))
        .all()
        if message_ids else []
    )
    screenings = get_screenings_for_user(db, user_id)

    return {
        "sessions": sessions,
        "messages": messages,
        "emotions": emotions,
        "risks": risks,
        "screenings": screenings,
    }
