"""
MindCare AI — Auth API Routes
POST /api/auth/register
POST /api/auth/login
POST /api/auth/logout
POST /api/auth/guest
GET  /api/auth/me
"""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.database.database import get_db
from backend.database.models import User
from backend.schemas.auth import LoginRequest, RegisterRequest, TokenResponse, UserOut
from backend.services import auth_service
from backend.utils.security import decode_access_token

router = APIRouter(prefix="/api/auth", tags=["auth"])


# ─── Dependency: resolve JWT → current user ───────────────────────────────────
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

_bearer = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session = Depends(get_db),
) -> User:
    token = credentials.credentials if credentials else None
    user_id = decode_access_token(token) if token else None
    return auth_service.get_current_user_or_401(db, user_id)


# ─── Routes ──────────────────────────────────────────────────────────────────

@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(body: RegisterRequest, db: Session = Depends(get_db)):
    """Create a new user account and return an access token."""
    user, token = auth_service.register_user(db, name=body.name, email=body.email, password=body.password)
    return TokenResponse(access_token=token, user=UserOut.model_validate(user))


@router.post("/login", response_model=TokenResponse)
def login(body: LoginRequest, db: Session = Depends(get_db)):
    """Authenticate with email + password and return an access token."""
    user, token = auth_service.login_user(db, email=body.email, password=body.password)
    return TokenResponse(access_token=token, user=UserOut.model_validate(user))


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(_: User = Depends(get_current_user)):
    """
    Stateless JWT logout — client should discard the token.
    The endpoint validates the token so the client knows it was authenticated.
    """
    return None


@router.post("/guest", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def guest(db: Session = Depends(get_db)):
    """Create a guest session (real DB record, real JWT)."""
    user, token = auth_service.create_guest_session(db)
    return TokenResponse(access_token=token, user=UserOut.model_validate(user))


@router.get("/me", response_model=UserOut)
def me(current_user: User = Depends(get_current_user)):
    """Return the currently authenticated user's profile."""
    return UserOut.model_validate(current_user)
