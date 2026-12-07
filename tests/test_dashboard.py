"""Tests for dashboard endpoints."""


def _populate(client, auth_headers, chat_session):
    """Helper: send a message and submit a screening."""
    client.post("/api/chat/message", json={
        "session_id": chat_session, "content": "I feel quite anxious today"
    }, headers=auth_headers)
    client.post("/api/screening/phq9", json={"answers": [1, 1, 0, 0, 0, 0, 0, 0, 0]}, headers=auth_headers)


class TestDashboardSummary:
    def test_summary_empty(self, client, auth_headers):
        resp = client.get("/api/dashboard/summary", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_sessions"] == 0
        assert data["total_screenings"] == 0
        assert data["top_emotion"] is None

    def test_summary_populated(self, client, auth_headers, chat_session):
        _populate(client, auth_headers, chat_session)
        resp = client.get("/api/dashboard/summary", headers=auth_headers)
        data = resp.json()
        assert data["total_sessions"] == 1
        assert data["total_screenings"] == 1
        assert data["top_emotion"] is not None
        assert data["latest_screening_severity"] is not None

    def test_summary_unauthenticated(self, client):
        resp = client.get("/api/dashboard/summary")
        assert resp.status_code == 401


class TestDashboardEmotions:
    def test_emotions_empty(self, client, auth_headers):
        resp = client.get("/api/dashboard/emotions", headers=auth_headers)
        assert resp.status_code == 200
        assert resp.json()["emotions"] == []

    def test_emotions_after_chat(self, client, auth_headers, chat_session):
        client.post("/api/chat/message", json={
            "session_id": chat_session, "content": "feeling sad and hopeless"
        }, headers=auth_headers)
        resp = client.get("/api/dashboard/emotions", headers=auth_headers)
        emotions = resp.json()["emotions"]
        assert len(emotions) > 0
        assert all("emotion" in e and "count" in e for e in emotions)


class TestDashboardScreenings:
    def test_screenings_empty(self, client, auth_headers):
        resp = client.get("/api/dashboard/screenings", headers=auth_headers)
        assert resp.status_code == 200
        assert resp.json()["screenings"] == []

    def test_screenings_after_submission(self, client, auth_headers):
        client.post("/api/screening/phq9", json={"answers": [0]*9}, headers=auth_headers)
        client.post("/api/screening/gad7", json={"answers": [1]*7}, headers=auth_headers)
        resp = client.get("/api/dashboard/screenings", headers=auth_headers)
        screenings = resp.json()["screenings"]
        assert len(screenings) == 2
        assert all("score" in s and "severity" in s for s in screenings)


class TestDashboardRisk:
    def test_risk_empty(self, client, auth_headers):
        resp = client.get("/api/dashboard/risk", headers=auth_headers)
        assert resp.status_code == 200
        assert resp.json()["risks"] == []

    def test_risk_after_chat(self, client, auth_headers, chat_session):
        client.post("/api/chat/message", json={
            "session_id": chat_session, "content": "I feel okay"
        }, headers=auth_headers)
        resp = client.get("/api/dashboard/risk", headers=auth_headers)
        risks = resp.json()["risks"]
        assert len(risks) == 1
        assert risks[0]["risk_level"] in ("LOW", "MODERATE", "HIGH", "CRITICAL")
