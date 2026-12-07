"""Tests for the data endpoints (GET and DELETE)."""


class TestGetData:
    def test_get_data_empty(self, client, auth_headers):
        resp = client.get("/api/data", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["summary"]["sessions"] == 0
        assert data["summary"]["messages"] == 0
        assert data["summary"]["screenings"] == 0

    def test_get_data_populated(self, client, auth_headers, chat_session):
        client.post("/api/chat/message", json={
            "session_id": chat_session, "content": "Hello"
        }, headers=auth_headers)
        client.post("/api/screening/phq9", json={"answers": [0]*9}, headers=auth_headers)

        resp = client.get("/api/data", headers=auth_headers)
        data = resp.json()
        assert data["summary"]["sessions"] == 1
        assert data["summary"]["messages"] >= 1  # user message
        assert data["summary"]["screenings"] == 1
        assert len(data["messages"]) >= 1
        assert len(data["screenings"]) == 1

    def test_get_data_unauthenticated(self, client):
        resp = client.get("/api/data")
        assert resp.status_code == 401

    def test_data_does_not_include_other_users(self, client, auth_headers, chat_session):
        client.post("/api/chat/message", json={
            "session_id": chat_session, "content": "Private message"
        }, headers=auth_headers)

        # User 2
        r = client.post("/api/auth/register", json={
            "name": "User2", "email": "user2@example.com", "password": "pass1234567",
        })
        h2 = {"Authorization": f"Bearer {r.json()['access_token']}"}
        resp = client.get("/api/data", headers=h2)
        assert resp.json()["summary"]["messages"] == 0


class TestDeleteData:
    def test_delete_data(self, client, auth_headers, chat_session):
        client.post("/api/chat/message", json={
            "session_id": chat_session, "content": "To be deleted"
        }, headers=auth_headers)
        client.post("/api/screening/phq9", json={"answers": [0]*9}, headers=auth_headers)

        resp = client.delete("/api/data", headers=auth_headers)
        assert resp.status_code == 204

        # Verify data is gone
        data = client.get("/api/data", headers=auth_headers).json()
        assert data["summary"]["sessions"] == 0
        assert data["summary"]["screenings"] == 0

    def test_delete_data_preserves_account(self, client, auth_headers):
        client.delete("/api/data", headers=auth_headers)
        # User can still authenticate
        me = client.get("/api/auth/me", headers=auth_headers)
        assert me.status_code == 200

    def test_delete_only_affects_current_user(self, client, auth_headers, chat_session):
        client.post("/api/chat/message", json={
            "session_id": chat_session, "content": "User1 message"
        }, headers=auth_headers)

        # User 2 creates data then deletes
        r = client.post("/api/auth/register", json={
            "name": "User2", "email": "user2@example.com", "password": "pass1234567",
        })
        h2 = {"Authorization": f"Bearer {r.json()['access_token']}"}
        s2 = client.post("/api/chat/sessions", json={}, headers=h2).json()["id"]
        client.post("/api/chat/message", json={
            "session_id": s2, "content": "User2 message"
        }, headers=h2)
        client.delete("/api/data", headers=h2)

        # User 1's data should still be intact
        data = client.get("/api/data", headers=auth_headers).json()
        assert data["summary"]["messages"] >= 1

    def test_delete_data_unauthenticated(self, client):
        resp = client.delete("/api/data")
        assert resp.status_code == 401
