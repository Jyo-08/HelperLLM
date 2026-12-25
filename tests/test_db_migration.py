"""Tests for v1->v4 SQLite schema migrations, usage_ledger isolation, and latency stats."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import patch

from app.db import get_app_daily_usage, get_logs, get_stats, init_db, insert_log


def test_legacy_v1_schema_migrates_cleanly_to_v4(tmp_path: Path) -> None:
    legacy_db = tmp_path / "legacy_v1.db"
    with sqlite3.connect(str(legacy_db)) as conn:
        conn.execute(
            """
            CREATE TABLE llm_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt TEXT NOT NULL,
                response TEXT,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                latency_ms REAL NOT NULL,
                estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                status TEXT NOT NULL,
                error_message TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO llm_logs (
                timestamp, model, prompt, response, prompt_tokens,
                completion_tokens, total_tokens, latency_ms, estimated_cost_usd, status
            ) VALUES (
                '2026-12-23T00:00:00+00:00', 'qwen2.5:1.5b', 'legacy prompt',
                'legacy reply', 10, 20, 30, 250.0, 0.0000035, 'success'
            )
            """
        )

    init_db(legacy_db)

    with sqlite3.connect(str(legacy_db)) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"llm_logs", "app_budgets", "usage_ledger", "api_keys"} <= tables

    logs = get_logs(limit=10, db_path=legacy_db)
    assert len(logs) == 1
    assert logs[0]["prompt"] == "legacy prompt"
    assert logs[0]["requested_model"] == "qwen2.5:1.5b"
    assert logs[0]["app_id"] == "default"
    assert logs[0]["fallback_used"] == 0
    assert logs[0]["attempts_count"] == 1


def test_delete_logs_preserves_usage_ledger(isolated_env: dict) -> None:
    client = isolated_env["client"]
    db_path = isolated_env["db_path"]
    app_key = isolated_env["app_key"]
    admin_key = isolated_env["admin_key"]

    mocked_ok = {
        "ok": True,
        "provider": "ollama",
        "reply": "hello",
        "prompt_tokens": 12,
        "completion_tokens": 18,
        "total_tokens": 30,
        "estimated_cost_usd": 0.0000033,
        "latency_ms": 180.0,
        "error": None,
    }
    with patch("app.main.generate_completion", return_value=mocked_ok):
        res = client.post(
            "/chat",
            headers={"Authorization": f"Bearer {app_key}"},
            json={"model": "qwen2.5:1.5b", "prompt": "Say hello"},
        )
    assert res.status_code == 200

    usage_before = get_app_daily_usage("demo-app", db_path=db_path)
    assert usage_before["actual_tokens"] == 30
    assert usage_before["actual_cost_usd"] > 0

    del_res = client.delete(
        "/logs", headers={"Authorization": f"Bearer {admin_key}"}
    )
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] == 1
    assert get_logs(db_path=db_path) == []

    # Billing / quota ledger remains completely untouched
    usage_after = get_app_daily_usage("demo-app", db_path=db_path)
    assert usage_after["actual_tokens"] == 30
    assert usage_after["actual_cost_usd"] == usage_before["actual_cost_usd"]


def test_latency_stats_exclude_blocked_and_rate_limited(tmp_path: Path) -> None:
    db_path = tmp_path / "stats.db"
    init_db(db_path)

    insert_log(
        {"app_id": "a", "model": "qwen2.5:1.5b", "prompt": "ok", "latency_ms": 800.0, "status": "success"},
        db_path=db_path,
    )
    insert_log(
        {"app_id": "a", "model": "qwen2.5:1.5b", "prompt": "blk", "latency_ms": 0.05, "status": "blocked"},
        db_path=db_path,
    )
    insert_log(
        {"app_id": "a", "model": "qwen2.5:1.5b", "prompt": "rl", "latency_ms": 0.02, "status": "rate_limited"},
        db_path=db_path,
    )

    stats = get_stats(db_path=db_path)
    assert stats["total_calls"] == 3
    assert stats["blocked_count"] == 1
    assert stats["rate_limited_count"] == 1
    assert stats["avg_latency_ms"] == 800.0
    assert stats["p95_latency_ms"] == 800.0
