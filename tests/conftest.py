"""
pytest configuration and shared fixtures.
Uses an in-memory SQLite database so tests are fully isolated.

IMPORTANT: SQLite in-memory databases are connection-scoped.
We use StaticPool so every connection shares the same in-memory DB instance.
"""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.database.database import Base, get_db
from backend.main import app

# ─── In-memory test database ─────────────────────────────────────────────────
# StaticPool ensures all requests use the exact same connection,
# so tables created by create_all() are visible to route handlers.
TEST_DATABASE_URL = "sqlite:///:memory:"

test_engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


@pytest.fixture(autouse=True)
def setup_database():
    """Create all tables before each test, drop after."""
    Base.metadata.create_all(bind=test_engine)
    yield
    Base.metadata.drop_all(bind=test_engine)


@pytest.fixture
def db():
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def client(db):
    """TestClient with DB dependency overridden to use test DB."""
    def override_get_db():
        try:
            yield db
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app, raise_server_exceptions=True) as c:
        yield c
    app.dependency_overrides.clear()


# ─── Helper fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def registered_user(client):
    """Register a user and return (token, user_data)."""
    resp = client.post("/api/auth/register", json={
        "name": "Test User",
        "email": "test@example.com",
        "password": "securepass123",
    })
    assert resp.status_code == 201, resp.text
    data = resp.json()
    return data["access_token"], data["user"]


@pytest.fixture
def auth_headers(registered_user):
    token, _ = registered_user
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def chat_session(client, auth_headers):
    """Create a chat session and return its id."""
    resp = client.post("/api/chat/sessions", json={"title": "Test session"}, headers=auth_headers)
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]
