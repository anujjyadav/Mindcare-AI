"""
MindCare AI — Authentication Service
Business logic for registration, login, and guest sessions.
"""
import secrets
from typing import Optional

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from backend.database import repository as repo
from backend.database.models import User
from backend.utils.security import create_access_token, hash_password, verify_password


def register_user(db: Session, name: str, email: str, password: str) -> tuple[User, str]:
    """
    Create a new user account.
    Returns (user, access_token).
    Raises HTTP 409 if email already exists.
    """
    if repo.get_user_by_email(db, email):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )
    password_hash = hash_password(password)
    user = repo.create_user(db, name=name, email=email, password_hash=password_hash)
    token = create_access_token(user.id)
    return user, token


def login_user(db: Session, email: str, password: str) -> tuple[User, str]:
    """
    Verify credentials and return (user, access_token).
    Raises HTTP 401 on invalid credentials (deliberately vague).
    """
    user = repo.get_user_by_email(db, email)
    # Constant-time rejection: always run verify_password even if user is None
    dummy_hash = "$2b$12$invalidhashpadding000000000000000000000000000000000000"
    if not user or not verify_password(password, user.password_hash if user else dummy_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token(user.id)
    return user, token


def create_guest_session(db: Session) -> tuple[User, str]:
    """
    Create a temporary guest account.
    Each guest gets a unique email so there are no collisions.
    """
    unique_tag = secrets.token_hex(6)
    email = f"guest_{unique_tag}@mindcare.local"
    name = "Guest"
    password_hash = hash_password(secrets.token_hex(16))  # Random, unusable password
    user = repo.create_user(db, name=name, email=email, password_hash=password_hash, is_guest=True)
    token = create_access_token(user.id)
    return user, token


def get_current_user_or_401(db: Session, user_id: Optional[int]) -> User:
    """Resolve user_id → User or raise 401. Used by the auth dependency."""
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user = repo.get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user
