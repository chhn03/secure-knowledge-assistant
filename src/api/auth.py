import secrets
from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from src.config import (
    HR_API_KEY,
    FINANCE_API_KEY,
    ENGINEERING_API_KEY
)

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False
)

API_KEYS = {
    key: team
    for key, team in [
        (HR_API_KEY, "hr"),
        (FINANCE_API_KEY, "finance"),
        (ENGINEERING_API_KEY, "engineering")
    ]
    if key
}


def resolve_employee_team(api_key: str | None) -> str:
    """Validate an API key and return its associated team."""

    if not api_key:
        raise ValueError("Unauthorized")

    for stored_key, team in API_KEYS.items():
        if secrets.compare_digest(api_key, stored_key):
            return team

    raise ValueError("Unauthorized")


def get_current_employee_team(api_key: str = Security(api_key_header)) -> str:
    """FastAPI dependency for API-key authentication."""
    try:
        return resolve_employee_team(api_key)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized"
        )
