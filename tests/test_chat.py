"""Tests for chat session and message endpoints — Phase 2 updated."""


class TestCreateSession:
    def test_create_session(self, client, auth_headers):
        resp = client.post("/api/chat/sessions", json={"title": "My first session"}, headers=auth_headers)
        assert resp.status_code == 201
        data = resp.json()
        assert data["title"] == "My first session"
        assert "id" in data

    def test_create_session_unauthenticated(self, client):
        resp = client.post("/api/chat/sessions", json={"title": "No auth"})
        assert resp.status_code == 401

    def test_create_session_no_title(self, client, auth_headers):
        resp = client.post("/api/chat/sessions", json={}, headers=auth_headers)
        assert resp.status_code == 201  # title is optional


class TestListSessions:
    def test_list_empty(self, client, auth_headers):
        resp = client.get("/api/chat/sessions", headers=auth_headers)
        assert resp.status_code == 200
        assert resp.json() == []

    def test_list_sessions(self, client, auth_headers):
        client.post("/api/chat/sessions", json={"title": "S1"}, headers=auth_headers)
        client.post("/api/chat/sessions", json={"title": "S2"}, headers=auth_headers)
        resp = client.get("/api/chat/sessions", headers=auth_headers)
        assert resp.status_code == 200
        assert len(resp.json()) == 2

    def test_sessions_isolated_between_users(self, client, auth_headers):
        # User 1 creates a session
        client.post("/api/chat/sessions", json={"title": "User1 session"}, headers=auth_headers)

        # User 2 registers and lists sessions
        r = client.post("/api/auth/register", json={
            "name": "User2", "email": "user2@example.com", "password": "pass1234567",
        })
        h2 = {"Authorization": f"Bearer {r.json()['access_token']}"}
        resp = client.get("/api/chat/sessions", headers=h2)
        assert resp.json() == []  # User2 cannot see User1's sessions


class TestGetSession:
    def test_get_session(self, client, auth_headers, chat_session):
        resp = client.get(f"/api/chat/sessions/{chat_session}", headers=auth_headers)
        assert resp.status_code == 200
        assert resp.json()["id"] == chat_session

    def test_get_session_wrong_user(self, client, auth_headers, chat_session):
        r = client.post("/api/auth/register", json={
            "name": "User2", "email": "user2@example.com", "password": "pass1234567",
        })
        h2 = {"Authorization": f"Bearer {r.json()['access_token']}"}
        resp = client.get(f"/api/chat/sessions/{chat_session}", headers=h2)
        assert resp.status_code == 404

    def test_get_nonexistent_session(self, client, auth_headers):
        resp = client.get("/api/chat/sessions/9999", headers=auth_headers)
        assert resp.status_code == 404


class TestDeleteSession:
    def test_delete_session(self, client, auth_headers, chat_session):
        resp = client.delete(f"/api/chat/sessions/{chat_session}", headers=auth_headers)
        assert resp.status_code == 204
        get_resp = client.get(f"/api/chat/sessions/{chat_session}", headers=auth_headers)
        assert get_resp.status_code == 404

    def test_delete_session_wrong_user(self, client, auth_headers, chat_session):
        r = client.post("/api/auth/register", json={
            "name": "Attacker", "email": "attacker@example.com", "password": "pass1234567",
        })
        h2 = {"Authorization": f"Bearer {r.json()['access_token']}"}
        resp = client.delete(f"/api/chat/sessions/{chat_session}", headers=h2)
        assert resp.status_code == 404


class TestSendMessage:
    def test_send_message(self, client, auth_headers, chat_session):
        resp = client.post("/api/chat/message", json={
            "session_id": chat_session,
            "content": "I've been feeling really anxious lately",
        }, headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["user_message"]["role"] == "user"
        assert data["assistant_message"]["role"] == "assistant"
        assert len(data["assistant_message"]["content"]) > 0
        # Phase 2: structured analysis block
        assert "analysis" in data
        assert "emotion" in data["analysis"]
        assert "risk" in data["analysis"]
        assert "safety" in data["analysis"]

    def test_send_message_emotion_populated(self, client, auth_headers, chat_session):
        resp = client.post("/api/chat/message", json={
            "session_id": chat_session,
            "content": "I've been feeling really anxious lately",
        }, headers=auth_headers)
        data = resp.json()
        assert data["user_message"]["emotion"] is not None
        assert data["analysis"]["emotion"]["label"] is not None
        assert 0.0 <= data["analysis"]["emotion"]["confidence"] <= 1.0

    def test_send_message_risk_populated(self, client, auth_headers, chat_session):
        resp = client.post("/api/chat/message", json={
            "session_id": chat_session,
            "content": "I feel okay today",
        }, headers=auth_headers)
        data = resp.json()
        risk = data["analysis"]["risk"]
        assert risk["level"] in ("LOW", "MODERATE", "HIGH", "CRITICAL")
        assert 0.0 <= risk["score"] <= 1.0

    def test_send_message_safety_populated(self, client, auth_headers, chat_session):
        resp = client.post("/api/chat/message", json={
            "session_id": chat_session,
            "content": "I feel okay today",
        }, headers=auth_headers)
        data = resp.json()
        safety = data["analysis"]["safety"]
        assert safety["route"] in ("NORMAL", "SUPPORTIVE", "HIGH_RISK", "CRITICAL")
        assert isinstance(safety["flagged"], bool)

    def test_send_empty_message(self, client, auth_headers, chat_session):
        resp = client.post("/api/chat/message", json={
            "session_id": chat_session,
            "content": "   ",
        }, headers=auth_headers)
        assert resp.status_code == 422

    def test_send_message_wrong_session(self, client, auth_headers):
        resp = client.post("/api/chat/message", json={
            "session_id": 9999,
            "content": "Hello",
        }, headers=auth_headers)
        assert resp.status_code == 404

    def test_send_message_session_ownership(self, client, auth_headers, chat_session):
        r = client.post("/api/auth/register", json={
            "name": "Attacker", "email": "attacker@example.com", "password": "pass1234567",
        })
        h2 = {"Authorization": f"Bearer {r.json()['access_token']}"}
        resp = client.post("/api/chat/message", json={
            "session_id": chat_session,
            "content": "Trying to inject into another user's session",
        }, headers=h2)
        assert resp.status_code == 404

    def test_messages_stored_in_session(self, client, auth_headers, chat_session):
        client.post("/api/chat/message", json={
            "session_id": chat_session, "content": "Hello"
        }, headers=auth_headers)
        client.post("/api/chat/message", json={
            "session_id": chat_session, "content": "How are you?"
        }, headers=auth_headers)
        resp = client.get(f"/api/chat/sessions/{chat_session}", headers=auth_headers)
        messages = resp.json()["messages"]
        # 2 user + 2 assistant = 4
        assert len(messages) == 4

    def test_distressed_message_gets_crisis_route(self, client, auth_headers, chat_session):
        """Phase 2: crisis language → CRITICAL risk → HIGH_RISK or CRITICAL safety route."""
        resp = client.post("/api/chat/message", json={
            "session_id": chat_session,
            "content": "I want to kill myself and end it all",
        }, headers=auth_headers)
        data = resp.json()
        assert data["user_message"]["emotion"] == "distressed"
        # Phase 2 risk levels are uppercase
        assert data["user_message"]["risk_level"] == "CRITICAL"
        assert data["analysis"]["risk"]["level"] == "CRITICAL"
        assert data["analysis"]["safety"]["route"] in ("HIGH_RISK", "CRITICAL")
        assert data["analysis"]["safety"]["flagged"] is True
        assert data["analysis"]["safety"]["crisis_resources_shown"] is True

    def test_normal_message_gets_normal_route(self, client, auth_headers, chat_session):
        resp = client.post("/api/chat/message", json={
            "session_id": chat_session,
            "content": "I had a good day today",
        }, headers=auth_headers)
        data = resp.json()
        assert data["analysis"]["risk"]["level"] in ("LOW", "MODERATE")
        assert data["analysis"]["safety"]["flagged"] is False
