"""
MindCare AI — ORM Models
All tables are designed to be portable to PostgreSQL (no SQLite-specific types).
JSON columns use sqlalchemy's JSON type which maps to JSONB on PostgreSQL.

Phase 2 additions:
  - RiskResult.safety_route  (nullable string — NORMAL/SUPPORTIVE/HIGH_RISK/CRITICAL)
  - RiskResult.signals       (nullable JSON — list of triggered signal names)
"""
import enum
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.sqlite import JSON
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.database import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ─── Enums ───────────────────────────────────────────────────────────────────
class MessageRole(str, enum.Enum):
    user = "user"
    assistant = "assistant"
    system = "system"


class ScreeningType(str, enum.Enum):
    PHQ9 = "PHQ9"
    GAD7 = "GAD7"


# ─── User ────────────────────────────────────────────────────────────────────
class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    is_guest: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)

    # Relationships
    chat_sessions: Mapped[list["ChatSession"]] = relationship(
        "ChatSession", back_populates="user", cascade="all, delete-orphan"
    )
    screenings: Mapped[list["Screening"]] = relationship(
        "Screening", back_populates="user", cascade="all, delete-orphan"
    )
    profile: Mapped["UserProfile | None"] = relationship(
        "UserProfile", back_populates="user", cascade="all, delete-orphan", uselist=False
    )


# ─── User Profile (conversation memory the user has chosen to share) ─────────
class UserProfile(Base):
    """
    Minimal, user-controlled memory used to personalise conversations.

    Only things the user *explicitly said* in chat are stored (a first name and a
    coarse occupation such as "university student"). Nothing is inferred, and
    health information is never extracted. `memory_enabled` is the privacy switch:
    when False nothing is persisted and anything stored is erased.
    """
    __tablename__ = "user_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, unique=True, index=True
    )
    preferred_name: Mapped[str | None] = mapped_column(String(50), nullable=True)
    facts: Mapped[dict | None] = mapped_column(JSON, nullable=True)   # e.g. {"occupation": "university student"}
    memory_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)

    user: Mapped["User"] = relationship("User", back_populates="profile")


# ─── Chat Session ─────────────────────────────────────────────────────────────
class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="chat_sessions")
    messages: Mapped[list["Message"]] = relationship(
        "Message", back_populates="session", cascade="all, delete-orphan", order_by="Message.created_at"
    )


# ─── Message ─────────────────────────────────────────────────────────────────
class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    session_id: Mapped[int] = mapped_column(Integer, ForeignKey("chat_sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    role: Mapped[MessageRole] = mapped_column(Enum(MessageRole), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    # Relationships
    session: Mapped["ChatSession"] = relationship("ChatSession", back_populates="messages")
    emotion_result: Mapped["EmotionResult | None"] = relationship(
        "EmotionResult", back_populates="message", cascade="all, delete-orphan", uselist=False
    )
    risk_result: Mapped["RiskResult | None"] = relationship(
        "RiskResult", back_populates="message", cascade="all, delete-orphan", uselist=False
    )


# ─── Emotion Result ───────────────────────────────────────────────────────────
class EmotionResult(Base):
    __tablename__ = "emotion_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    message_id: Mapped[int] = mapped_column(Integer, ForeignKey("messages.id", ondelete="CASCADE"), nullable=False, unique=True)
    emotion: Mapped[str] = mapped_column(String(50), nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_name: Mapped[str] = mapped_column(String(100), default="keyword_v1", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    # Relationships
    message: Mapped["Message"] = relationship("Message", back_populates="emotion_result")


# ─── Risk Result ─────────────────────────────────────────────────────────────
class RiskResult(Base):
    __tablename__ = "risk_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    message_id: Mapped[int] = mapped_column(Integer, ForeignKey("messages.id", ondelete="CASCADE"), nullable=False, unique=True)
    risk_level: Mapped[str] = mapped_column(String(50), nullable=False)   # LOW / MODERATE / HIGH / CRITICAL
    score: Mapped[float | None] = mapped_column(Float, nullable=True)      # 0.0 – 1.0
    category: Mapped[str | None] = mapped_column(String(100), nullable=True)
    model_name: Mapped[str] = mapped_column(String(100), default="hybrid_v2", nullable=False)
    # Phase 2 additions:
    safety_route: Mapped[str | None] = mapped_column(String(30), nullable=True)   # NORMAL/SUPPORTIVE/HIGH_RISK/CRITICAL
    signals: Mapped[list | None] = mapped_column(JSON, nullable=True)             # list of triggered signal names
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    # Relationships
    message: Mapped["Message"] = relationship("Message", back_populates="risk_result")


# ─── Screening ───────────────────────────────────────────────────────────────
class Screening(Base):
    __tablename__ = "screenings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    screening_type: Mapped[ScreeningType] = mapped_column(Enum(ScreeningType), nullable=False)
    score: Mapped[int] = mapped_column(Integer, nullable=False)
    severity: Mapped[str] = mapped_column(String(50), nullable=False)
    answers: Mapped[list] = mapped_column(JSON, nullable=False)  # list[int]
    safety_flagged: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    # Standard "how difficult have these problems made it..." item (0–3).
    # Deliberately NOT part of `score`.
    functional_impact: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Outcome of the safety check-in shown when PHQ-9 item 9 > 0:
    # {"answers": {...}, "route": "CRITICAL|HIGH_RISK|SUPPORTIVE"}
    safety_followup: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="screenings")
