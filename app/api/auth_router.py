"""
Auth endpoint.
"""
from fastapi import APIRouter, HTTPException, Request, status
from app.api.auth import authenticate, create_access_token
from app.api.schemas import LoginRequest, Token
from app.core.security import get_audit_logger

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=Token)
async def login(payload: LoginRequest, request: Request):
    audit = get_audit_logger()
    client_ip = request.client.host if request.client else "unknown"
    user = authenticate(payload.username, payload.password)
    if not user:
        audit.log(
            "login_failed",
            actor=payload.username,
            ip=client_ip,
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
        )
    token = create_access_token(user)
    audit.log("login_success", actor=payload.username, ip=client_ip)
    return Token(access_token=token)
