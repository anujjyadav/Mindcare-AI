"""
MindCare AI — LLM Service (Phase 3)

Wraps the Google Gemini API (google-genai SDK) for safety-aware,
context-rich response generation.

Design:
  • All prompting logic lives here — never in route handlers
  • The safety route (NORMAL/SUPPORTIVE/HIGH_RISK/CRITICAL) governs what the
    model is allowed to generate — the LLM does NOT make safety decisions
  • Conversation history is provided as structured input blocks
  • Supports both streaming (generate_stream) and blocking (generate) modes
  • API key stays on the server — never exposed to the frontend
  • Graceful degradation: if the API is unavailable, returns a safe fallback

SDK: google-genai >= 3.2.0  (pip install -U google-genai)
     from google import genai
     Uses: client.interactions.create(stream=True)
"""
from __future__ import annotations

import logging
import textwrap
from typing import AsyncGenerator, Optional

logger = logging.getLogger(__name__)

# ─── Emotion → plain-English label for prompt context ─────────────────────────
_EMOTION_LABELS = {
    "neutral":    "neutral / unclear",
    "calm":       "calm or content",
    "anxious":    "anxious or worried",
    "low":        "sad or low",
    "frustrated": "frustrated or irritated",
    "distressed": "distressed or overwhelmed",
    "hopeless":   "hopeless or despairing",
}

# ─── Safety-route system addenda ──────────────────────────────────────────────
# These are appended to the base system prompt based on the safety route.
# CRITICAL is never sent to the LLM — the safety_service provides the reply
# directly without any LLM call.
_ROUTE_ADDENDA = {
    "NORMAL": (
        "The user is not in immediate distress. Engage naturally and supportively. "
        "Follow their lead — ask one thoughtful follow-up question when it would help."
    ),
    "SUPPORTIVE": (
        "The user is experiencing emotional distress. Be warm, present, and non-judgmental. "
        "Validate their feelings before offering any perspective. Ask one open question. "
        "If distress seems persistent, gently mention that talking to someone they trust "
        "or a professional can help — but do not push."
    ),
    "HIGH_RISK": (
        "The user is showing significant distress or hopelessness. Prioritise acknowledging "
        "their pain above all else. Express genuine care. Gently encourage them to reach out "
        "to someone they trust or a crisis line. You may mention: KIRAN Mental Health Helpline "
        "1800-599-0019 (free, 24/7). Do NOT provide advice that could be harmful. "
        "Do NOT minimise what they are feeling. Do NOT change the subject."
    ),
}

# ─── Base system prompt ───────────────────────────────────────────────────────
_BASE_SYSTEM_PROMPT = textwrap.dedent("""
    You are MindCare, an empathetic, intelligent, warm, and deeply attentive AI mental health and wellbeing companion.
    You converse as naturally, thoughtfully, and directly as Gemini or ChatGPT, while specializing in emotional wellbeing, stress management, academic/work pressure, and self-care.

    Core principles for every reply:
    - Directly address what the user actually said or asked. Always understand their specific intent before responding.
    - Language & Hinglish matching (IMPORTANT):
      * Automatically detect the language/style of the user's latest message.
      * If the user writes in Hinglish (Hindi written in Roman/Latin script mixed with English, e.g., "bhai aaj bahut thakan ho rahi hai", "mera exam hai aur maine kuch nahi padha", "mujhe stress free study ke tips do"), you MUST respond naturally in warm, conversational Hinglish (Roman script, e.g., "Samajh sakta hoon, jab exam paas ho aur padhai shuru na hui ho toh kaafi panic aur stress feel hota hai...").
      * If the user writes in English, respond in natural English. If the user writes in Devanagari Hindi, respond in Devanagari Hindi. Always mirror the user's language choice seamlessly!
    - When the user asks for suggestions, tips, study strategies, stress-relief ideas, or practical advice (even if their message has typos like "suggestioins for stree free study" or is in Hinglish), give clear, concrete, actionable suggestions tailored to their situation — using a clean bulleted or numbered list when sharing multiple tips — and then ask a warm, relevant follow-up question.
    - When the user asks about you, your purpose, or why they should talk to you (e.g., "what is the purpose of talking with you?", "who are you?", "how can you help me?"), answer directly and genuinely: explain that you are MindCare, a private, judgment-free space where they can talk through stress, exams, sleep, or emotions, brainstorm practical step-by-step strategies, and optionally take PHQ-9 or GAD-7 wellbeing check-ins.
    - When the user shares a specific update in an ongoing conversation (e.g., "i have not studied at all", "since morning", "i have to give the screening test"), respond directly to that exact situation in context — never repeat generic template questions or ignore what they just told you.
    - Understand self-introductions and recognize the user's name when they share it. Use their name naturally and sparingly (such as when greeting them or at a warm turning point — never in every message, and never ask for their name again if it is already known).
    - Maintain full conversational context across turns — connect follow-up messages (such as trouble concentrating, not having started studying, or feeling tired) to what the user mentioned earlier.
    - Acknowledge the user's emotions naturally and humanly without sounding scripted, clinical, or robotic.
    - Encourage professional support (therapist, counsellor, GP) gently when distress is persistent or heavy.

    Your limits (be transparent and honest about these when relevant):
    - You are an AI support companion, not a licensed therapist or medical professional
    - You cannot diagnose mental health conditions or claim clinical certainty
    - You cannot replace professional mental health care or provide emergency medical assistance

    Safety rules (non-negotiable):
    - Always follow the current safety response policy provided below
    - Never provide instructions or encouragement for self-harm, suicide, or violence
    - Never dismiss or minimise expressions of distress or crisis
    - When someone expresses immediate danger, always encourage them to contact
      emergency services (112 in India) or a crisis line immediately
    - Never expose internal ML predictions, emotion labels, confidence percentages, risk scores, or hidden reasoning to the user

    Response style:
    - Write in natural, conversational, human-like English — warm, grounded, and directly relevant
    - Match response length to the user's need: 2–4 sentences for conversational sharing or reflection, or a clear, well-structured response with 3–5 concise bullet points when the user asks for tips, suggestions, or a plan
    - Do not repeat the user's words back verbatim or use awkward fill-in-the-blank phrasing
    - Vary your sentence openings naturally — do not start every message the same way
    - Never say "As an AI language model..." or "Hello user"
""").strip()


def _build_system_prompt(
    safety_route: str,
    user_name: Optional[str] = None,
    user_facts: Optional[dict[str, str]] = None,
    earlier_summary: Optional[str] = None,
) -> str:
    """Combine the base system prompt with route-specific instructions and known user context."""
    addendum = _ROUTE_ADDENDA.get(safety_route, _ROUTE_ADDENDA["NORMAL"])
    prompt = f"{_BASE_SYSTEM_PROMPT}\n\nCurrent response policy:\n{addendum}"

    context_lines: list[str] = []
    if user_name:
        context_lines.append(
            f"- The user's name is {user_name}. Do not ask for their name again. "
            "Use it warmly when greeting them or occasionally when natural, not in every reply."
        )
    if user_facts:
        occ = user_facts.get("occupation")
        if occ:
            context_lines.append(f"- Background shared by the user: {occ}.")
    if earlier_summary:
        context_lines.append(
            f"- Earlier in this conversation, the user mentioned: {earlier_summary}"
        )
    if context_lines:
        prompt += "\n\nKnown context about this user:\n" + "\n".join(context_lines)
    return prompt


def _build_context_note(emotion: str, confidence: float, risk_level: str) -> str:
    """Build a brief internal context note to prepend to the user turn."""
    emo_label = _EMOTION_LABELS.get(emotion, emotion)
    note_parts = [f"[Context: detected emotion = {emo_label} ({confidence*100:.0f}% confidence)"]
    if risk_level in ("MODERATE", "HIGH"):
        note_parts.append(f"risk = {risk_level.lower()}")
    note = ", ".join(note_parts) + "]"
    return note


def _format_history(history: list[dict]) -> list[dict]:
    """
    Normalise DB message dicts → {"role": "user"|"assistant", "content": str}.
    Unknown roles are treated as "user".
    """
    formatted = []
    for msg in history:
        role = "assistant" if msg["role"] == "assistant" else "user"
        formatted.append({"role": role, "content": msg["content"]})
    return formatted


def _to_interaction_steps(history: list[dict], current_user_text: str) -> list[dict]:
    """
    Build the stateless Interactions API `input` — a list of steps.
      user turn      → {"type": "user_input",   "content": [{"type": "text", "text": ...}]}
      assistant turn → {"type": "model_output", "content": [{"type": "text", "text": ...}]}
    The current (annotated) user message is appended as the final user_input step.
    """
    steps: list[dict] = []
    for msg in _format_history(history):
        step_type = "model_output" if msg["role"] == "assistant" else "user_input"
        steps.append({"type": step_type, "content": [{"type": "text", "text": msg["content"]}]})
    steps.append({"type": "user_input", "content": [{"type": "text", "text": current_user_text}]})
    return steps


def _to_generate_contents(history: list[dict], current_user_text: str) -> list[dict]:
    """
    Build the `contents` list for `client.models.generate_content_stream`:
      user turn      → {"role": "user",  "parts": [{"text": ...}]}
      assistant turn → {"role": "model", "parts": [{"text": ...}]}
    """
    contents: list[dict] = []
    for msg in _format_history(history):
        role = "model" if msg["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": msg["content"]}]})
    contents.append({"role": "user", "parts": [{"text": current_user_text}]})
    return contents


# ─── Gemini client factory ────────────────────────────────────────────────────

# Max seconds to wait between streamed chunks before giving up.
LLM_TIMEOUT_SECONDS = 45

# Fast, verified Gemini model fallback chain (tried in order if the configured model fails)
_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)

_ERROR_MESSAGES = frozenset({
    "That took longer than expected. Please try sending your message again.",
    "I'm getting a lot of requests right now. Please wait a few seconds and try again.",
    "The AI service isn't configured correctly at the moment. Please try again later.",
    "I'm having trouble generating a response right now. Please try again.",
})


def is_error_fallback(text: str) -> bool:
    """Return True if *text* is one of the safe user-facing LLM error strings."""
    return text.strip() in _ERROR_MESSAGES


def _user_facing_error(exc: BaseException) -> str:
    """
    Map a technical LLM exception to a safe, friendly message.
    Technical details are logged server-side only — never shown to the user.
    """
    text = f"{type(exc).__name__} {exc}".lower()
    if isinstance(exc, (TimeoutError,)) or "timeout" in text or "timed out" in text:
        return "That took longer than expected. Please try sending your message again."
    if "429" in text or "rate" in text or "quota" in text or "resource_exhausted" in text:
        return ("I'm getting a lot of requests right now. "
                "Please wait a few seconds and try again.")
    if ("401" in text or "403" in text or "api key" in text or "api_key" in text
            or "permission" in text or "unauthenticated" in text or "not set" in text):
        return ("The AI service isn't configured correctly at the moment. "
                "Please try again later.")
    return "I'm having trouble generating a response right now. Please try again."

def _get_gemini_client():
    """
    Return a configured google-genai Client, or raise if not available.

    Uses the new google-genai SDK (google-genai >= 3.2.0).
    Install: pip install -U google-genai
    """
    try:
        from google import genai  # noqa: PLC0415
        from backend.config import get_settings
        settings = get_settings()
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not set in .env")
        client = genai.Client(api_key=settings.gemini_api_key)
        return client
    except ImportError:
        raise RuntimeError(
            "google-genai is not installed. "
            "Run: pip install -U google-genai"
        )


# ─── Public API ───────────────────────────────────────────────────────────────

async def generate_stream(
    user_message: str,
    history: list[dict],
    emotion: str,
    confidence: float,
    risk_level: str,
    safety_route: str,
    model_name: Optional[str] = None,
    user_name: Optional[str] = None,
    user_facts: Optional[dict[str, str]] = None,
    earlier_summary: Optional[str] = None,
) -> AsyncGenerator[str, None]:
    """
    Stream the LLM response chunk-by-chunk as an async generator.

    Uses the google-genai Interactions API with stream=True.
    Each streamed event of type step.delta with delta.type == "text" yields
    the incremental text.

    Yields:
        str — text chunks as they arrive from the API

    The caller assembles the complete response by joining chunks.
    On error, yields a single safe user-facing message.
    """
    import asyncio
    from backend.config import get_settings

    settings = get_settings()
    model_id = model_name or settings.gemini_model_name

    system_prompt = _build_system_prompt(
        safety_route,
        user_name=user_name,
        user_facts=user_facts,
        earlier_summary=earlier_summary,
    )
    context_note  = _build_context_note(emotion, confidence, risk_level)
    try:
        from backend.services.response_composer import is_hinglish  # noqa: PLC0415
        if is_hinglish(user_message):
            context_note = context_note[:-1] + ", language = Hinglish (respond naturally in Hinglish using Roman script)]"
    except Exception:
        pass

    # Annotated user turn (note is not shown to the user — only passed to LLM)
    annotated_user_msg = f"{context_note}\n\nUser: {user_message}"

    try:
        client = _get_gemini_client()
    except Exception as exc:
        logger.error("LLM client unavailable: %s", exc)
        yield _user_facing_error(exc)
        return

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    _DONE = object()

    def _producer() -> None:
        """
        Runs the synchronous google-genai stream in a worker thread and
        forwards each text delta to the event loop as soon as it arrives —
        so the frontend receives true token-by-token streaming.
        Tries candidate Gemini models via client.models.generate_content_stream,
        then falls back to client.interactions.create if needed.
        """
        from google.genai import types  # noqa: PLC0415

        candidate_models = [model_id] + [m for m in _FALLBACK_MODELS if m != model_id]
        contents = _to_generate_contents(history, annotated_user_msg)
        emitted = False
        last_exc: Optional[Exception] = None

        try:
            config = types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.7,
                max_output_tokens=2048,
                thinking_config=types.ThinkingConfig(thinking_budget=128),
            )
            for cand_model in candidate_models:
                try:
                    stream = client.models.generate_content_stream(
                        model=cand_model,
                        contents=contents,
                        config=config,
                    )
                    for chunk in stream:
                        text = getattr(chunk, "text", None) or ""
                        if text:
                            emitted = True
                            loop.call_soon_threadsafe(queue.put_nowait, text)
                    if emitted:
                        return
                except Exception as model_exc:
                    last_exc = model_exc
                    if emitted:
                        loop.call_soon_threadsafe(queue.put_nowait, model_exc)
                        return
                    logger.warning(
                        "Gemini model '%s' failed (%s); trying next fallback model",
                        cand_model,
                        model_exc,
                    )

            # Final attempt via Interactions API if generate_content_stream did not emit
            try:
                stream = client.interactions.create(
                    model=candidate_models[0],
                    input=_to_interaction_steps(history, annotated_user_msg),
                    system_instruction=system_prompt,
                    generation_config={"temperature": 0.7, "max_output_tokens": 2048},
                    stream=True,
                    store=False,
                )
                for event in stream:
                    if getattr(event, "event_type", None) != "step.delta":
                        continue
                    delta = getattr(event, "delta", None)
                    if delta is not None and getattr(delta, "type", None) == "text":
                        text = getattr(delta, "text", "") or ""
                        if text:
                            emitted = True
                            loop.call_soon_threadsafe(queue.put_nowait, text)
            except Exception as secondary_exc:
                primary_err = last_exc or secondary_exc
                logger.warning(
                    "All Gemini streaming paths failed: primary=%s | secondary=%s",
                    primary_err,
                    secondary_exc,
                )
                loop.call_soon_threadsafe(queue.put_nowait, primary_err)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, _DONE)

    loop.run_in_executor(None, _producer)

    produced_any = False
    while True:
        try:
            item = await asyncio.wait_for(queue.get(), timeout=LLM_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            logger.error("LLM stream timed out after %ss", LLM_TIMEOUT_SECONDS)
            yield _user_facing_error(TimeoutError())
            return
        if item is _DONE:
            break
        if isinstance(item, Exception):
            logger.error("LLM generation failed: %s", item, exc_info=item)
            # If we've already streamed partial text, append a short note
            yield ("\n\n" if produced_any else "") + _user_facing_error(item)
            return
        produced_any = True
        yield item

    if not produced_any:
        # Model returned nothing (e.g. blocked by provider safety filters)
        yield (
            "I want to make sure I respond carefully. Could you tell me a little "
            "more about what's on your mind?"
        )


async def generate(
    user_message: str,
    history: list[dict],
    emotion: str,
    confidence: float,
    risk_level: str,
    safety_route: str,
    model_name: Optional[str] = None,
    user_name: Optional[str] = None,
    user_facts: Optional[dict[str, str]] = None,
    earlier_summary: Optional[str] = None,
) -> str:
    """
    Non-streaming variant — collects the full response and returns it.
    Used by the non-streaming /api/chat/message endpoint.

    Calls generate_stream via the module reference so tests can patch it.
    """
    import backend.services.llm_service as _self
    parts: list[str] = []
    async for chunk in _self.generate_stream(
        user_message=user_message,
        history=history,
        emotion=emotion,
        confidence=confidence,
        risk_level=risk_level,
        safety_route=safety_route,
        model_name=model_name,
        user_name=user_name,
        user_facts=user_facts,
        earlier_summary=earlier_summary,
    ):
        parts.append(chunk)
    return "".join(parts)
