"""SHA-256 API key authentication and role-based access control (v4 Phase 2)."""

from __future__ import annotations

import argparse
import hashlib
import os
import secrets
from pathlib import Path
from typing import Any

from fastapi import Depends, Header, HTTPException, status

from app.db import create_api_key_record, get_active_key_by_hash, get_key_by_hash, init_db

VALID_ROLES = frozenset({"app", "admin"})


def hash_api_key(raw_key: str) -> str:
    """Return the SHA-256 hex digest of an API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key(role: str = "app") -> str:
    """Generate a high-entropy API key with a readable prefix."""
    prefix = "hlk_admin" if role == "admin" else "hlk_app"
    return f"{prefix}_{secrets.token_urlsafe(24)}"


def issue_api_key(
    app_id: str,
    role: str = "app",
    *,
    raw_key: str | None = None,
    db_path: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Create and store a hashed API key, returning (plaintext_once, metadata)."""
    clean_role = role.strip().lower()
    if clean_role not in VALID_ROLES:
        raise ValueError(f"Unsupported role '{role}'. Must be one of {sorted(VALID_ROLES)}.")

    clean_app = (app_id or "").strip()[:64] or "default"
    plaintext = (raw_key or "").strip() or generate_api_key(clean_role)
    digest = hash_api_key(plaintext)
    existing = get_key_by_hash(digest, db_path=db_path)
    if existing:
        return plaintext, existing

    meta = create_api_key_record(
        key_hash=digest,
        key_prefix=plaintext[:12],
        app_id=clean_app,
        role=clean_role,
        db_path=db_path,
    )
    return plaintext, meta


def bootstrap_keys_from_env(db_path: Path | None = None) -> None:
    """Idempotently register optional bootstrap keys from environment variables."""
    admin_key = os.getenv("HELPERLLM_BOOTSTRAP_ADMIN_KEY", "").strip()
    if admin_key:
        issue_api_key("admin", role="admin", raw_key=admin_key, db_path=db_path)

    app_key = os.getenv("HELPERLLM_BOOTSTRAP_APP_KEY", "").strip()
    if app_key:
        issue_api_key("default", role="app", raw_key=app_key, db_path=db_path)


def _extract_bearer_or_header(
    authorization: str | None,
    x_api_key: str | None,
) -> str:
    if authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    return ""


def require_api_key(
    authorization: str | None = Header(default=None, alias="Authorization"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict[str, Any]:
    """FastAPI dependency: verify Bearer or X-API-Key against SHA-256 hashes in SQLite."""
    raw_key = _extract_bearer_or_header(authorization, x_api_key)
    if not raw_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide 'Authorization: Bearer <key>' or 'X-API-Key'.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    record = get_active_key_by_hash(hash_api_key(raw_key))
    if not record:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or revoked API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return record


def require_admin(
    caller: dict[str, Any] = Depends(require_api_key),
) -> dict[str, Any]:
    """FastAPI dependency: require an admin-role API key (HTTP 403 otherwise)."""
    if caller.get("role") != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin role required for this endpoint.",
        )
    return caller


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Issue a HelperLLM API key.")
    parser.add_argument("--app-id", default="default", help="App ID bound to this key")
    parser.add_argument("--role", default="app", choices=["app", "admin"], help="Key role")
    args = parser.parse_args()

    init_db()
    key, info = issue_api_key(args.app_id, role=args.role)
    print(f"Issued {info['role']} key for app_id='{info['app_id']}' (id={info['id']}):")
    print(key)
