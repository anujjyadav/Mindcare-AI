"""Tests for screening endpoints."""


PHQ9_ANSWERS_MINIMAL = [0, 0, 0, 0, 0, 0, 0, 0, 0]   # score = 0
PHQ9_ANSWERS_MODERATE = [2, 2, 2, 1, 1, 1, 1, 1, 0]  # score = 11
PHQ9_ANSWERS_SAFETY = [0, 0, 0, 0, 0, 0, 0, 0, 2]    # Q9 > 0 → safety flag

GAD7_ANSWERS_MILD = [1, 1, 1, 1, 1, 0, 0]  # score = 5


class TestScreeningInfo:
    def test_phq9_info(self, client):
        resp = client.get("/api/screening/phq9")
        assert resp.status_code == 200
        data = resp.json()
        assert data["type"] == "PHQ9"
        assert len(data["questions"]) == 9
        assert len(data["options"]) == 4

    def test_gad7_info(self, client):
        resp = client.get("/api/screening/gad7")
        assert resp.status_code == 200
        data = resp.json()
        assert data["type"] == "GAD7"
        assert len(data["questions"]) == 7


class TestSubmitPHQ9:
    def test_submit_phq9_success(self, client, auth_headers):
        resp = client.post("/api/screening/phq9", json={"answers": PHQ9_ANSWERS_MINIMAL}, headers=auth_headers)
        assert resp.status_code == 201
        data = resp.json()
        assert data["score"] == 0
        assert data["severity"] == "Minimal"
        assert data["safety_flagged"] is False
        assert "interpretation" in data

    def test_submit_phq9_moderate(self, client, auth_headers):
        resp = client.post("/api/screening/phq9", json={"answers": PHQ9_ANSWERS_MODERATE}, headers=auth_headers)
        data = resp.json()
        assert data["severity"] == "Moderate"
        assert data["score"] == 11

    def test_submit_phq9_safety_flag(self, client, auth_headers):
        resp = client.post("/api/screening/phq9", json={"answers": PHQ9_ANSWERS_SAFETY}, headers=auth_headers)
        data = resp.json()
        assert data["safety_flagged"] is True

    def test_submit_phq9_wrong_count(self, client, auth_headers):
        resp = client.post("/api/screening/phq9", json={"answers": [0, 1, 2]}, headers=auth_headers)
        assert resp.status_code == 422

    def test_submit_phq9_invalid_value(self, client, auth_headers):
        resp = client.post("/api/screening/phq9", json={"answers": [0, 0, 0, 0, 0, 0, 0, 0, 5]}, headers=auth_headers)
        assert resp.status_code == 422

    def test_submit_phq9_unauthenticated(self, client):
        resp = client.post("/api/screening/phq9", json={"answers": PHQ9_ANSWERS_MINIMAL})
        assert resp.status_code == 401


class TestSubmitGAD7:
    def test_submit_gad7_success(self, client, auth_headers):
        resp = client.post("/api/screening/gad7", json={"answers": GAD7_ANSWERS_MILD}, headers=auth_headers)
        assert resp.status_code == 201
        data = resp.json()
        assert data["score"] == 5
        assert data["severity"] == "Mild"
        assert data["safety_flagged"] is False

    def test_submit_gad7_wrong_count(self, client, auth_headers):
        resp = client.post("/api/screening/gad7", json={"answers": [0, 1, 2, 3]}, headers=auth_headers)
        assert resp.status_code == 422


class TestScreeningHistory:
    def test_history_empty(self, client, auth_headers):
        resp = client.get("/api/screening/history", headers=auth_headers)
        assert resp.status_code == 200
        assert resp.json() == []

    def test_history_after_submission(self, client, auth_headers):
        client.post("/api/screening/phq9", json={"answers": PHQ9_ANSWERS_MINIMAL}, headers=auth_headers)
        client.post("/api/screening/gad7", json={"answers": GAD7_ANSWERS_MILD}, headers=auth_headers)
        resp = client.get("/api/screening/history", headers=auth_headers)
        assert resp.status_code == 200
        assert len(resp.json()) == 2

    def test_history_isolated_between_users(self, client, auth_headers):
        client.post("/api/screening/phq9", json={"answers": PHQ9_ANSWERS_MINIMAL}, headers=auth_headers)
        r = client.post("/api/auth/register", json={
            "name": "User2", "email": "user2@example.com", "password": "pass1234567",
        })
        h2 = {"Authorization": f"Bearer {r.json()['access_token']}"}
        resp = client.get("/api/screening/history", headers=h2)
        assert resp.json() == []
