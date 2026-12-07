"""
MindCare AI — Profile / Privacy API Routes
GET    /api/profile   → what MindCare remembers about the authenticated user
PATCH  /api/profile   → turn memory on/off, or correct the remembered name
DELETE /api/profile   → forget the remembered name and details

All operations act on the authenticated user only — no user id is accepted from the client.
"""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.api.auth import get_current_user
from backend.database.database import get_db
from backend.database.models import User
from backend.services import profile_service

router = APIRouter(prefix="/api/profile", tags=["profile"])


class ProfileOut(BaseModel):
    preferred_name: Optional[str] = None
    facts: dict[str, str] = {}
    memory_enabled: bool = True


class ProfileUpdate(BaseModel):
    memory_enabled: Optional[bool] = None
    preferred_name: Optional[str] = None


@router.get("", response_model=ProfileOut)
def get_profile(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return profile_service.get_profile_view(db, current_user.id)


@router.patch("", response_model=ProfileOut)
def update_profile(
    body: ProfileUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if body.memory_enabled is not None:
        profile_service.set_memory_enabled(db, current_user.id, body.memory_enabled)
    if body.preferred_name is not None:
        current = profile_service.get_profile_view(db, current_user.id)
        if not current["memory_enabled"]:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Turn memory on before saving a name.",
            )
        if profile_service.set_preferred_name(db, current_user.id, body.preferred_name) is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="That doesn't look like a valid first name.",
            )
    return profile_service.get_profile_view(db, current_user.id)


@router.delete("", response_model=ProfileOut)
def forget_profile(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Erase the remembered name and details (the on/off preference is kept)."""
    return profile_service.forget(db, current_user.id)
