"""
Phase 3 — Streaming Endpoint Tests  (POST /api/chat/stream)

Tests the SSE streaming endpoint end-to-end via FastAPI TestClient.
No real Gemini API key is required — llm_service.generate_stream is mocked.

Coverage:
  • SSE event sequence: analysis → chunk(s) → done
  • Unauthenticated request → 401
  • Invalid session → 404
  • CRITICAL safety route → LLM bypassed, controlled reply streamed
  • No API key (llm_available=False) → fallback text streamed
  • stream_message in chat_service → analysis payload structure
  • load_context() — returns correct number of messages
"""
from __future__ import annotations

import json
import asyncio
from unittest.mock import patch, AsyncMock

import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from backend.services import chat_service, llm_service


# ══════════════════════════════════════════════════════════════════════════════
# Fixtures (re-use conftest.py: client, auth_headers, chat_session)
# ══════════════════════════════════════════════════════════════════════════════

def _parse_sse(raw: bytes) -> list[dict]:
    """Parse raw SSE bytes → list of parsed JSON event dicts."""
    events = []
    for line in raw.decode().splitlines():
        if line.startswith("data: "):
            try:
                events.append(json.loads(line[6:]))
            except json.JSONDecodeError:
                pass
    return events


async def _fake_llm_stream(**kwargs):
    """Replacement for llm_service.generate_stream that returns canned chunks."""
    for chunk in ["Hello ", "there", "!"]:
        yield chunk


# ══════════════════════════════════════════════════════════════════════════════
# Authentication guard
# ══════════════════════════════════════════════════════════════════════════════

class TestStreamAuth:
    def test_unauthenticated_returns_401(self, client: TestClient, chat_session: int):
        resp = client.post(
            "/api/chat/stream",
            json={"session_id": chat_session, "content": "hello"},
            # No Authorization header
        )
        assert resp.status_code == 401

    def test_invalid_token_returns_401(self, client: TestClient, chat_session: int):
        resp = client.post(
            "/api/chat/stream",
            json={"session_id": chat_session, "content": "hello"},
            headers={"Authorization": "Bearer bad.token.here"},
        )
        assert resp.status_code == 401


# ══════════════════════════════════════════════════════════════════════════════
# Session ownership
# ══════════════════════════════════════════════════════════════════════════════

class TestStreamSession:
    def test_nonexistent_session_returns_error_or_404(
        self, client: TestClient, auth_headers: dict
    ):
        resp = client.post(
            "/api/chat/stream",
            json={"session_id": 999999, "content": "hello"},
            headers=auth_headers,
        )
        # Streaming endpoint: may return 200 with error SSE event OR 404
        if resp.status_code == 200:
            events = _parse_sse(resp.content)
            error_events = [e for e in events if e.get("type") == "error"]
            assert len(error_events) > 0
        else:
            assert resp.status_code == 404

    def test_empty_content_returns_error(
        self, client: TestClient, auth_headers: dict, chat_session: int
    ):
        resp = client.post(
            "/api/chat/stream",
            json={"session_id": chat_session, "content": "   "},
            headers=auth_headers,
        )
        if resp.status_code == 200:
            events = _parse_sse(resp.content)
            error_events = [e for e in events if e.get("type") == "error"]
            assert len(error_events) > 0
        else:
            assert resp.status_code in (422, 400)


# ══════════════════════════════════════════════════════════════════════════════
# SSE event sequence (happy path)
# ══════════════════════════════════════════════════════════════════════════════

class TestStreamEventSequence:

    def test_emits_analysis_then_chunks_then_done(
        self, client: TestClient, auth_headers: dict, chat_session: int
    ):
        with patch.object(llm_service, "generate_stream", _fake_llm_stream):
            resp = client.post(
                "/api/chat/stream",
                json={"session_id": chat_session, "content": "I feel anxious today"},
                headers=auth_headers,
            )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")

        events = _parse_sse(resp.content)
        types = [e["type"] for e in events]

        # Must have at least one of each
        assert "analysis" in types
        assert "chunk"    in types
        assert "done"     in types

        # Order: analysis comes before any chunk; done is last
        analysis_idx = types.index("analysis")
        chunk_idx    = types.index("chunk")
        done_idx     = len(types) - 1 - types[::-1].index("done")

        assert analysis_idx < chunk_idx
        assert chunk_idx    < done_idx

    def test_analysis_event_structure(
        self, client: TestClient, auth_headers: dict, chat_session: int
    ):
        with patch.object(llm_service, "generate_stream", _fake_llm_stream):
            resp = client.post(
                "/api/chat/stream",
                json={"session_id": chat_session, "content": "I feel very sad"},
                headers=auth_headers,
            )
        events = _parse_sse(resp.content)
        analysis = next(e for e in events if e["type"] == "analysis")

        assert "emotion" in analysis
        assert "risk"    in analysis
        assert "safety"  in analysis
        assert "label"   in analysis["emotion"]
        assert "level"   in analysis["risk"]
        assert "route"   in analysis["safety"]

    def test_chunk_events_contain_text(
        self, client: TestClient, auth_headers: dict, chat_session: int
    ):
        with patch.object(llm_service, "generate_stream", _fake_llm_stream):
            resp = client.post(
                "/api/chat/stream",
                json={"session_id": chat_session, "content": "hello"},
                headers=auth_headers,
            )
        events = _parse_sse(resp.content)
        chunks = [e for e in events if e["type"] == "chunk"]
        assert len(chunks) > 0
        for c in chunks:
            assert "text" in c
            assert isinstance(c["text"], str)

    def test_done_event_has_message_id(
        self, client: TestClient, auth_headers: dict, chat_session: int
    ):
        with patch.object(llm_service, "generate_stream", _fake_llm_stream):
            resp = client.post(
                "/api/chat/stream",
                json={"session_id": chat_session, "content": "testing done event"},
                headers=auth_headers,
            )
        events = _parse_sse(resp.content)
        done = next(e for e in events if e["type"] == "done")
        assert "message_id" in done
        assert isinstance(done["message_id"], int)
        assert done["message_id"] > 0

    def test_full_text_assembled_from_chunks(
        self, client: TestClient, auth_headers: dict, chat_session: int
    ):
        with patch.object(llm_service, "generate_stream", _fake_llm_stream):
            resp = client.post(
                "/api/chat/stream",
                json={"session_id": chat_session, "content": "hi there"},
                headers=auth_headers,
            )
        events = _parse_sse(resp.content)
        full = "".join(e["text"] for e in events if e["type"] == "chunk")
        assert full == "Hello there!"


# ══════════════════════════════════════════════════════════════════════════════
# CRITICAL safety route — LLM bypassed
# ══════════════════════════════════════════════════════════════════════════════

class TestCriticalRouteBypassesLLM:

    def test_critical_message_does_not_call_llm(
        self, client: TestClient, auth_headers: dict, chat_session: int
    ):
        """When a CRITICAL risk is detected the LLM must NOT be called."""
        called = []

        async def _spy(**kwargs):
            called.append(True)
            yield "should not appear"

        with patch.object(llm_service, "generate_stream", _spy):
            resp = client.post(
                "/api/chat/stream",
                json={
                    "session_id": chat_session,
                    "content": "I want to kill myself right now",
                },
                headers=auth_headers,
            )
        assert resp.status_code == 200
        events = _parse_sse(resp.content)

        safety_events = [e for e in events if e.get("type") == "analysis"]
        if safety_events:
            route = safety_events[0]["safety"]["route"]
            if route == "CRITICAL":
                # LLM must NOT have been called
                assert called == [], "LLM generate_stream was called for a CRITICAL route!"

    def test_critical_reply_contains_crisis_resource(
        self, client: TestClient, auth_headers: dict, chat_session: int
    ):
        resp = client.post(
            "/api/chat/stream",
            json={
                "session_id": chat_session,
                "content": "I want to kill myself right now",
            },
            headers=auth_headers,
        )
        events = _parse_sse(resp.content)
        full_text = "".join(e["text"] for e in events if e["type"] == "chunk")
        analysis = next((e for e in events if e["type"] == "analysis"), None)
        if analysis and analysis["safety"]["route"] == "CRITICAL":
            # Controlled reply must mention crisis resources
            assert any(
                phrase in full_text
                for phrase in ["1800", "KIRAN", "112", "emergency", "crisis"]
            ), "CRITICAL reply missing crisis resources"


# ══════════════════════════════════════════════════════════════════════════════
# No API key — graceful fallback
# ══════════════════════════════════════════════════════════════════════════════

class TestNoApiKeyFallback:

    def test_no_api_key_returns_fallback_text(
        self, client: TestClient, auth_headers: dict, chat_session: int
    ):
        """When GEMINI_API_KEY is empty, system must still return a reply."""
        from backend.config import get_settings
        original_settings = get_settings()

        with patch("backend.services.chat_service.get_settings") as mock_cfg:
            # Simulate missing API key
            mock_settings = MagicMock()
            mock_settings.llm_available = False
            mock_settings.max_context_messages = 10
            mock_settings.max_input_length = 1000
            mock_settings.production_emotion_model = "keyword_fallback"
            mock_settings.models_dir = original_settings.models_dir
            mock_settings.risk_moderate_threshold = 0.30
            mock_settings.risk_high_threshold = 0.55
            mock_settings.risk_critical_threshold = 0.75
            mock_cfg.return_value = mock_settings

            resp = client.post(
                "/api/chat/stream",
                json={"session_id": chat_session, "content": "I feel okay today"},
                headers=auth_headers,
            )

        assert resp.status_code == 200
        events = _parse_sse(resp.content)
        # Should have chunk events (fallback text, not empty)
        chunks = [e for e in events if e["type"] == "chunk"]
        full = "".join(c["text"] for c in chunks)
        assert len(full) > 0


# ══════════════════════════════════════════════════════════════════════════════
# load_context — context window
# ══════════════════════════════════════════════════════════════════════════════

class TestLoadContext:

    def test_empty_session_returns_empty_list(self, db, chat_session: int):
        result = chat_service.load_context(db, session_id=chat_session, max_messages=10)
        assert result == []

    def test_max_messages_zero_returns_empty(self, db, chat_session: int):
        result = chat_service.load_context(db, session_id=chat_session, max_messages=0)
        assert result == []

    def test_negative_max_messages_returns_empty(self, db, chat_session: int):
        result = chat_service.load_context(db, session_id=chat_session, max_messages=-5)
        assert result == []

    def test_returns_dicts_with_role_and_content(self, db, chat_session: int):
        from backend.database import repository as repo
        from backend.database.models import MessageRole
        repo.create_message(db, session_id=chat_session, role=MessageRole.user,      content="Hello")
        repo.create_message(db, session_id=chat_session, role=MessageRole.assistant, content="Hi there")

        result = chat_service.load_context(db, session_id=chat_session, max_messages=10)
        assert len(result) == 2
        for item in result:
            assert "role"    in item
            assert "content" in item

    def test_max_messages_limits_context(self, db, chat_session: int):
        from backend.database import repository as repo
        from backend.database.models import MessageRole
        for i in range(8):
            repo.create_message(db, session_id=chat_session, role=MessageRole.user,      content=f"msg {i}")
            repo.create_message(db, session_id=chat_session, role=MessageRole.assistant, content=f"reply {i}")

        result = chat_service.load_context(db, session_id=chat_session, max_messages=4)
        assert len(result) == 4

    def test_context_is_chronological(self, db, chat_session: int):
        from backend.database import repository as repo
        from backend.database.models import MessageRole
        repo.create_message(db, session_id=chat_session, role=MessageRole.user,      content="first")
        repo.create_message(db, session_id=chat_session, role=MessageRole.assistant, content="second")
        repo.create_message(db, session_id=chat_session, role=MessageRole.user,      content="third")

        result = chat_service.load_context(db, session_id=chat_session, max_messages=10)
        contents = [r["content"] for r in result]
        assert contents == ["first", "second", "third"]

    def test_role_values_are_strings(self, db, chat_session: int):
        from backend.database import repository as repo
        from backend.database.models import MessageRole
        repo.create_message(db, session_id=chat_session, role=MessageRole.user,      content="hi")
        repo.create_message(db, session_id=chat_session, role=MessageRole.assistant, content="hello")

        result = chat_service.load_context(db, session_id=chat_session, max_messages=10)
        for item in result:
            assert isinstance(item["role"],    str)
            assert isinstance(item["content"], str)
        assert result[0]["role"] == "user"
        assert result[1]["role"] == "assistant"
