"""Tests for auth endpoints."""
import pytest


class TestRegister:
    def test_register_success(self, client):
        resp = client.post("/api/auth/register", json={
            "name": "Alice",
            "email": "alice@example.com",
            "password": "strongpass1",
        })
        assert resp.status_code == 201
        data = resp.json()
        assert "access_token" in data
        assert data["user"]["email"] == "alice@example.com"
        assert data["user"]["name"] == "Alice"
        assert "password" not in data["user"]
        assert "password_hash" not in data["user"]

    def test_register_duplicate_email(self, client):
        payload = {"name": "Bob", "email": "bob@example.com", "password": "strongpass1"}
        client.post("/api/auth/register", json=payload)
        resp = client.post("/api/auth/register", json=payload)
        assert resp.status_code == 409
        assert "already exists" in resp.json()["detail"].lower()

    def test_register_weak_password(self, client):
        resp = client.post("/api/auth/register", json={
            "name": "Carol", "email": "carol@example.com", "password": "short",
        })
        assert resp.status_code == 422  # Pydantic validation

    def test_register_invalid_email(self, client):
        resp = client.post("/api/auth/register", json={
            "name": "Dave", "email": "not-an-email", "password": "strongpass1",
        })
        assert resp.status_code == 422

    def test_register_empty_name(self, client):
        resp = client.post("/api/auth/register", json={
            "name": "   ", "email": "empty@example.com", "password": "strongpass1",
        })
        assert resp.status_code == 422


class TestLogin:
    def test_login_success(self, client, registered_user):
        resp = client.post("/api/auth/login", json={
            "email": "test@example.com",
            "password": "securepass123",
        })
        assert resp.status_code == 200
        assert "access_token" in resp.json()

    def test_login_wrong_password(self, client, registered_user):
        resp = client.post("/api/auth/login", json={
            "email": "test@example.com",
            "password": "wrongpassword",
        })
        assert resp.status_code == 401

    def test_login_unknown_email(self, client):
        resp = client.post("/api/auth/login", json={
            "email": "nobody@example.com",
            "password": "anypassword",
        })
        assert resp.status_code == 401

    def test_login_returns_user_info(self, client, registered_user):
        resp = client.post("/api/auth/login", json={
            "email": "test@example.com",
            "password": "securepass123",
        })
        data = resp.json()
        assert data["user"]["name"] == "Test User"
        assert data["user"]["is_guest"] is False


class TestMe:
    def test_me_authenticated(self, client, auth_headers):
        resp = client.get("/api/auth/me", headers=auth_headers)
        assert resp.status_code == 200
        assert resp.json()["email"] == "test@example.com"

    def test_me_unauthenticated(self, client):
        resp = client.get("/api/auth/me")
        assert resp.status_code == 401

    def test_me_bad_token(self, client):
        resp = client.get("/api/auth/me", headers={"Authorization": "Bearer invalidtoken"})
        assert resp.status_code == 401


class TestGuest:
    def test_guest_login(self, client):
        resp = client.post("/api/auth/guest")
        assert resp.status_code == 201
        data = resp.json()
        assert "access_token" in data
        assert data["user"]["is_guest"] is True

    def test_guest_can_access_protected(self, client):
        token = client.post("/api/auth/guest").json()["access_token"]
        resp = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200

    def test_two_guests_get_different_accounts(self, client):
        r1 = client.post("/api/auth/guest").json()
        r2 = client.post("/api/auth/guest").json()
        assert r1["user"]["id"] != r2["user"]["id"]


class TestLogout:
    def test_logout_authenticated(self, client, auth_headers):
        resp = client.post("/api/auth/logout", headers=auth_headers)
        assert resp.status_code == 204

    def test_logout_unauthenticated(self, client):
        resp = client.post("/api/auth/logout")
        assert resp.status_code == 401
