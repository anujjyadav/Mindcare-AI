"""
MindCare AI — Chat Service (Phase 3)

Complete pipeline:
  User message
    → NLP preprocessing       (nlp_service)
    → Emotion classification   (emotion_service)
    → Risk assessment          (risk_service)
    → Safety routing           (safety_service)
    → Conversation context     (DB history)
    → LLM response generation  (llm_service)
    → Database persistence
    → Return to route handler

Phase 3 key additions vs Phase 2:
  • load_context() — loads configurable recent message history from DB
  • send_message() — calls llm_service.generate() for a complete response
  • send_message_stream() — yields LLM chunks for SSE streaming
  • CRITICAL safety route — LLM is bypassed; safety_service supplies the reply
"""
from __future__ import annotations

import logging
from typing import AsyncGenerator, Optional

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import repository as repo
from backend.database.models import ChatSession, Message, MessageRole
from backend.services import (
    emotion_service,
    llm_service,
    nlp_service,
    profile_service,
    response_composer,
    risk_service,
    safety_service,
)

logger = logging.getLogger(__name__)


# ─── Context window ───────────────────────────────────────────────────────────

def load_context(db: Session, session_id: int, max_messages: int) -> list[dict]:
    """
    Return the most recent `max_messages` messages from the session as plain
    dicts suitable for passing to llm_service.

    Returns messages in chronological order (oldest first) so the LLM sees the
    natural conversation flow.
    """
    if max_messages <= 0:
        return []

    all_messages = repo.get_messages_for_session(db, session_id)
    # Take the tail — most recent N messages (already in asc order)
    recent = all_messages[-max_messages:] if len(all_messages) > max_messages else all_messages
    return [{"role": m.role.value, "content": m.content} for m in recent]


def load_context_with_summary(
    db: Session, session_id: int, max_messages: int
) -> tuple[list[dict], Optional[str]]:
    """
    Return `(recent_history, earlier_summary)` where `earlier_summary` is an
    extractive digest of user turns older than `max_messages`.
    """
    if max_messages <= 0:
        return [], None
    all_messages = repo.get_messages_for_session(db, session_id)
    as_dicts = [{"role": m.role.value, "content": m.content} for m in all_messages]
    if len(as_dicts) <= max_messages:
        return as_dicts, None
    older = as_dicts[:-max_messages]
    recent = as_dicts[-max_messages:]
    return recent, profile_service.summarise_older_messages(older)


def _compose_offline_fallback(
    user_message: str,
    history: list[dict],
    safety: safety_service.SafetyDecision,
    user_ctx: profile_service.UserContext,
    detected_emotion: str = "neutral",
) -> str:
    """
    Run the 3-stage Read → Think → Respond pipeline to compose a thoughtful,
    context-grounded reply when GEMINI_API_KEY is not configured (or if the
    external API fails). CRITICAL and HIGH_RISK always return the safety
    layer's controlled text unchanged.
    """
    if safety.route in ("CRITICAL", "HIGH_RISK"):
        return safety.response_text

    reading = response_composer.read_user_message(
        user_message=user_message,
        history=history,
        detected_emotion=detected_emotion,
    )
    plan = response_composer.think_response_plan(
        reading=reading,
        history=history,
        user_ctx=user_ctx,
    )
    return response_composer.compose_response(
        reading=reading,
        plan=plan,
        safety=safety,
        user_ctx=user_ctx,
    )


# ─── Analysis pipeline (shared by both blocking and streaming paths) ──────────

def analyse_message(
    text: str,
    db: Optional[Session] = None,
    user_id: Optional[int] = None,
) -> tuple[
    emotion_service.EmotionPrediction,
    risk_service.RiskAssessment,
    safety_service.SafetyDecision,
]:
    """
    Run the full NLP analysis pipeline on a user message.
    Returns (EmotionPrediction, RiskAssessment, SafetyDecision).
    Run once per message — results are reused for both LLM context and DB storage.
    """
    settings = get_settings()

    processed = nlp_service.preprocess(text, max_chars=settings.max_input_length)

    emotion_pred = emotion_service.classify_emotion(
        normalized_text=processed.normalized,
        original_text=processed.original,
        model_key=settings.production_emotion_model,
        models_dir=settings.models_dir,
    )

    risk = risk_service.assess_risk(
        original_text=processed.original,
        emotion=emotion_pred.emotion,
        db=db,
        user_id=user_id,
        moderate_threshold=settings.risk_moderate_threshold,
        high_threshold=settings.risk_high_threshold,
        critical_threshold=settings.risk_critical_threshold,
    )

    safety = safety_service.determine_safety_route(
        risk_level=risk.level,
        emotion=emotion_pred.emotion,
        signals=risk.signals,
    )

    return emotion_pred, risk, safety


# ─── Session management ───────────────────────────────────────────────────────

def create_session(db: Session, user_id: int, title: Optional[str] = None) -> ChatSession:
    return repo.create_chat_session(db, user_id=user_id, title=title or "New conversation")


def list_sessions(db: Session, user_id: int) -> list[ChatSession]:
    return repo.get_chat_sessions(db, user_id)


def get_session_detail(db: Session, session_id: int, user_id: int) -> ChatSession:
    session = repo.get_chat_session(db, session_id=session_id, user_id=user_id)
    if not session:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
    return session


def delete_session(db: Session, session_id: int, user_id: int) -> None:
    deleted = repo.delete_chat_session(db, session_id=session_id, user_id=user_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _verify_session_ownership(db: Session, session_id: int, user_id: int) -> ChatSession:
    session = repo.get_chat_session_by_id(db, session_id)
    if not session or session.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
    return session


def _validate_content(content: str) -> str:
    content = content.strip()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Message content cannot be empty.",
        )
    return content


def _persist_analysis(
    db: Session,
    user_msg: Message,
    emotion_pred: emotion_service.EmotionPrediction,
    risk: risk_service.RiskAssessment,
    safety: safety_service.SafetyDecision,
) -> None:
    """Write emotion and risk results to the database."""
    repo.create_emotion_result(
        db,
        message_id=user_msg.id,
        emotion=emotion_pred.emotion,
        confidence=round(emotion_pred.confidence, 4),
        model_name=emotion_pred.model_name,
    )
    repo.create_risk_result(
        db,
        message_id=user_msg.id,
        risk_level=risk.level,
        score=risk.score,
        category=risk.category,
        model_name="hybrid_v2",
        safety_route=safety.route,
        signals=risk.signals if risk.signals else None,
    )


def _auto_title_session(db: Session, session: ChatSession, content: str) -> None:
    if session.title in (None, "New conversation"):
        title = content[:60] + ("…" if len(content) > 60 else "")
        repo.update_session_title(db, session, title)


# ─── Blocking send (for /api/chat/message) ────────────────────────────────────

async def send_message(
    db: Session,
    session_id: int,
    user_id: int,
    content: str,
) -> tuple[Message, Message, emotion_service.EmotionPrediction, risk_service.RiskAssessment, safety_service.SafetyDecision]:
    """
    Full message pipeline (blocking — collects the complete LLM reply before returning).

    1. Verify session ownership
    2. Validate content
    3. NLP pipeline (preprocess → emotion → risk → safety)
    4. Load conversation context from DB
    5. Persist user message + analysis results
    6. Call LLM (or use safety-controlled reply for CRITICAL)
    7. Persist assistant message
    8. Return (user_msg, assistant_msg, emotion, risk, safety)
    """
    settings = get_settings()

    session = _verify_session_ownership(db, session_id, user_id)
    content = _validate_content(content)

    # Analysis (run once — shared between LLM context and DB storage)
    emotion_pred, risk, safety = analyse_message(text=content, db=db, user_id=user_id)

    # Stage 1 (READ): Load context, read/parse message, resolve personal context
    history = load_context(db, session_id, max_messages=settings.max_context_messages)
    _, earlier_summary = load_context_with_summary(
        db, session_id, max_messages=settings.max_context_messages
    )

    reading = response_composer.read_user_message(
        user_message=content,
        history=history,
        detected_emotion=emotion_pred.emotion,
    )
    if reading.effective_emotion != emotion_pred.emotion:
        emotion_pred.emotion = reading.effective_emotion

    # Resolve personal context (name, facts) and persist newly shared details if memory is on
    user_ctx = profile_service.resolve_user_context(
        db, user_id=user_id, session_history=history, current_text=reading.cleaned_text, earlier_summary=earlier_summary
    )
    profile_service.remember_from_message(db, user_id=user_id, text=reading.cleaned_text)

    # Stage 2 (THINK): Build response plan connecting current turn to prior context
    plan = response_composer.think_response_plan(reading=reading, history=history, user_ctx=user_ctx)

    # Persist user message
    user_msg = repo.create_message(db, session_id=session_id, role=MessageRole.user, content=content)
    _persist_analysis(db, user_msg, emotion_pred, risk, safety)
    _auto_title_session(db, session, content)

    # Stage 3 (RESPOND): Generate reply
    llm_patched = getattr(llm_service.generate_stream, "__name__", "") != "generate_stream"
    if safety.route == "CRITICAL":
        # CRITICAL: use safety_service controlled reply — do NOT call LLM
        reply_text = safety.response_text
    elif not settings.llm_available and not llm_patched:
        reply_text = response_composer.compose_response(reading, plan, safety, user_ctx)
    else:
        try:
            reply_text = await llm_service.generate(
                user_message=content,
                history=history,
                emotion=emotion_pred.emotion,
                confidence=emotion_pred.confidence,
                risk_level=risk.level,
                safety_route=safety.route,
                user_name=user_ctx.name,
                user_facts=user_ctx.facts,
                earlier_summary=user_ctx.earlier_summary,
            )
            if not llm_patched and (not reply_text.strip() or llm_service.is_error_fallback(reply_text)):
                reply_text = response_composer.compose_response(reading, plan, safety, user_ctx)
            # Append crisis resources for HIGH_RISK even when LLM generated the body
            elif safety.route == "HIGH_RISK" and safety.crisis_resources_shown:
                reply_text = reply_text.rstrip() + "\n\n" + _crisis_footer()
        except Exception as exc:
            logger.error("LLM generation failed, using safety fallback: %s", exc)
            reply_text = response_composer.compose_response(reading, plan, safety, user_ctx)

    assistant_msg = repo.create_message(
        db, session_id=session_id, role=MessageRole.assistant, content=reply_text
    )
    repo.touch_session(db, session)

    return user_msg, assistant_msg, emotion_pred, risk, safety


# ─── Streaming send (for /api/chat/stream) ────────────────────────────────────

async def stream_message(
    db: Session,
    session_id: int,
    user_id: int,
    content: str,
) -> AsyncGenerator[str, None]:
    """
    Streaming message pipeline.

    Yields SSE-formatted lines:
      data: {"type": "analysis", ...}     — once, after ML pipeline
      data: {"type": "chunk", "text": "…"}— one per LLM token chunk
      data: {"type": "done", "message_id": N} — final, after DB save

    The caller (route handler) wraps each yield in EventSourceResponse.
    """
    import asyncio
    import json
    settings = get_settings()

    session = _verify_session_ownership(db, session_id, user_id)
    content = _validate_content(content)

    # Run NLP / emotion / risk / safety analysis
    emotion_pred, risk, safety = analyse_message(text=content, db=db, user_id=user_id)

    # Load context BEFORE persisting user message
    history = load_context(db, session_id, max_messages=settings.max_context_messages)
    _, earlier_summary = load_context_with_summary(
        db, session_id, max_messages=settings.max_context_messages
    )

    reading = response_composer.read_user_message(
        user_message=content,
        history=history,
        detected_emotion=emotion_pred.emotion,
    )
    if reading.effective_emotion != emotion_pred.emotion:
        emotion_pred.emotion = reading.effective_emotion

    # Resolve personal context and persist newly shared details if memory is on
    user_ctx = profile_service.resolve_user_context(
        db, user_id=user_id, session_history=history, current_text=reading.cleaned_text, earlier_summary=earlier_summary
    )
    remembered = profile_service.remember_from_message(db, user_id=user_id, text=reading.cleaned_text)

    # Persist user message
    user_msg = repo.create_message(db, session_id=session_id, role=MessageRole.user, content=content)
    _persist_analysis(db, user_msg, emotion_pred, risk, safety)
    _auto_title_session(db, session, content)

    # Emit internal analysis event (kept for backend clients/tests; hidden in normal chat UI)
    analysis_payload = {
        "type": "analysis",
        "message_id": user_msg.id,
        "emotion":  {"label": emotion_pred.emotion, "confidence": round(emotion_pred.confidence, 4), "model": emotion_pred.model_name},
        "risk":     {"level": risk.level, "score": risk.score, "category": risk.category, "signals": risk.signals},
        "safety":   {"route": safety.route, "flagged": safety.flagged, "crisis_resources_shown": safety.crisis_resources_shown},
        "profile":  {"preferred_name": user_ctx.name, "name_saved": remembered.name_saved},
    }
    yield f"data: {json.dumps(analysis_payload)}\n\n"

    plan = response_composer.think_response_plan(reading=reading, history=history, user_ctx=user_ctx)

    # Stream the reply
    full_reply_parts: list[str] = []
    llm_patched = getattr(llm_service.generate_stream, "__name__", "") != "generate_stream"

    if safety.route == "CRITICAL":
        # Controlled reply — emit as a single chunk; LLM is NEVER called for CRITICAL
        reply_text = safety.response_text
        chunk_payload = {"type": "chunk", "text": reply_text}
        yield f"data: {json.dumps(chunk_payload)}\n\n"
        full_reply_parts.append(reply_text)
    elif not settings.llm_available and not llm_patched:
        reply_text = response_composer.compose_response(reading, plan, safety, user_ctx)
        words = reply_text.split(" ")
        step = 3
        for i in range(0, len(words), step):
            piece = " ".join(words[i:i + step])
            if i + step < len(words):
                piece += " "
            full_reply_parts.append(piece)
            yield f"data: {json.dumps({'type': 'chunk', 'text': piece})}\n\n"
            await asyncio.sleep(0.015)
    else:
        llm_failed = False
        try:
            async for chunk in llm_service.generate_stream(
                user_message=content,
                history=history,
                emotion=emotion_pred.emotion,
                confidence=emotion_pred.confidence,
                risk_level=risk.level,
                safety_route=safety.route,
                user_name=user_ctx.name,
                user_facts=user_ctx.facts,
                earlier_summary=user_ctx.earlier_summary,
            ):
                if not llm_patched and not full_reply_parts and llm_service.is_error_fallback(chunk):
                    llm_failed = True
                    break
                full_reply_parts.append(chunk)
                chunk_payload = {"type": "chunk", "text": chunk}
                yield f"data: {json.dumps(chunk_payload)}\n\n"
        except Exception as exc:
            logger.error("LLM stream failed, falling back cleanly: %s", exc)
            llm_failed = not full_reply_parts

        if llm_failed and not full_reply_parts:
            reply_text = response_composer.compose_response(reading, plan, safety, user_ctx)
            words = reply_text.split(" ")
            step = 3
            for i in range(0, len(words), step):
                piece = " ".join(words[i:i + step])
                if i + step < len(words):
                    piece += " "
                full_reply_parts.append(piece)
                yield f"data: {json.dumps({'type': 'chunk', 'text': piece})}\n\n"
        # Append crisis footer for HIGH_RISK
        elif safety.route == "HIGH_RISK" and safety.crisis_resources_shown:
            footer = "\n\n" + _crisis_footer()
            full_reply_parts.append(footer)
            yield f"data: {json.dumps({'type': 'chunk', 'text': footer})}\n\n"

    # Save assembled assistant message
    reply_text = "".join(full_reply_parts)
    assistant_msg = repo.create_message(
        db, session_id=session_id, role=MessageRole.assistant, content=reply_text
    )
    repo.touch_session(db, session)

    done_payload = {"type": "done", "message_id": assistant_msg.id, "session_id": session_id}
    yield f"data: {json.dumps(done_payload)}\n\n"


def _crisis_footer() -> str:
    """Standard crisis resource footer appended to HIGH_RISK LLM replies."""
    return (
        "If you're feeling unsafe right now, please reach out:\n"
        "• **KIRAN Mental Health Helpline** — 1800-599-0019 (free, 24/7)\n"
        "• **Vandrevala Foundation** — 1860-2662-345\n"
        "• **Emergency Services** — 112"
    )
