"""Shared pytest fixtures for HelperLLM deterministic tests (no live Ollama needed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app.db as db
import app.limiter as limiter
import app.main as main
from app.auth import issue_api_key


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Provide an isolated SQLite DB, TestClient, and bootstrapped admin/app keys."""
    test_db = tmp_path / "test_helperllm.db"
    monkeypatch.setattr(db, "DB_PATH", test_db)
    monkeypatch.setattr(limiter, "DB_PATH", test_db)
    limiter.reset_rpm_windows()

    db.init_db(test_db)
    admin_key, admin_meta = issue_api_key("ops-admin", role="admin", db_path=test_db)
    app_key, app_meta = issue_api_key("demo-app", role="app", db_path=test_db)

    with TestClient(main.app) as client:
        yield {
            "db_path": test_db,
            "client": client,
            "admin_key": admin_key,
            "admin_meta": admin_meta,
            "app_key": app_key,
            "app_meta": app_meta,
        }
