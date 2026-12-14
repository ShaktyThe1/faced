"""
Simple JWT-based authentication dependency.
For production, replace with a proper user database.
"""
from __future__ import annotations

import logging
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt

from config import settings

logger = logging.getLogger(__name__)

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")

# Admin credentials – override via ADMIN_USERNAME / ADMIN_PASSWORD env vars
_ADMIN_USERNAME = settings.ADMIN_USERNAME
_ADMIN_PASSWORD = settings.ADMIN_PASSWORD


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    to_encode["exp"] = expire
    return jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)


def verify_token(token: str) -> dict:
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        return payload
    except JWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


async def get_current_user(token: str = Depends(oauth2_scheme)) -> dict:
    return verify_token(token)


def authenticate(username: str, password: str) -> Optional[dict]:
    # Constant-time comparison to avoid leaking credentials via timing
    user_ok = secrets.compare_digest(username, _ADMIN_USERNAME)
    pass_ok = secrets.compare_digest(password, _ADMIN_PASSWORD)
    if user_ok and pass_ok:
        return {"sub": username, "role": "admin"}
    return None
