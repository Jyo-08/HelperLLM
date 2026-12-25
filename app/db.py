"""SQLite telemetry storage layer for the LLM Cost & Latency Dashboard."""

from __future__ import annotations

import math
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent.parent / "llm_logs.db"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS llm_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    app_id TEXT NOT NULL DEFAULT 'default',
    model TEXT NOT NULL,
    requested_model TEXT,
    prompt TEXT NOT NULL,
    response TEXT,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms REAL NOT NULL,
    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL,
    error_message TEXT,
    fallback_used INTEGER NOT NULL DEFAULT 0,
    guardrail_category TEXT,
    attempts_count INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS app_budgets (
    app_id TEXT PRIMARY KEY,
    requests_per_minute INTEGER NOT NULL,
    daily_token_budget INTEGER NOT NULL,
    daily_cost_budget_usd REAL NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS usage_ledger (
    app_id TEXT NOT NULL,
    utc_date TEXT NOT NULL,
    reserved_tokens INTEGER NOT NULL DEFAULT 0,
    actual_tokens INTEGER NOT NULL DEFAULT 0,
    reserved_cost_usd REAL NOT NULL DEFAULT 0.0,
    actual_cost_usd REAL NOT NULL DEFAULT 0.0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (app_id, utc_date)
);

CREATE TABLE IF NOT EXISTS api_keys (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key_hash TEXT NOT NULL UNIQUE,
    key_prefix TEXT NOT NULL,
    app_id TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'app',
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_api_keys_hash ON api_keys (key_hash);

CREATE INDEX IF NOT EXISTS idx_llm_logs_timestamp ON llm_logs (timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_llm_logs_model ON llm_logs (model);
"""

# Columns added across v2 and v3 — migrated idempotently for existing databases
_MIGRATION_COLUMNS: list[tuple[str, str]] = [
    ("requested_model", "TEXT"),
    ("fallback_used", "INTEGER NOT NULL DEFAULT 0"),
    ("guardrail_category", "TEXT"),
    ("attempts_count", "INTEGER NOT NULL DEFAULT 1"),
    ("app_id", "TEXT NOT NULL DEFAULT 'default'"),
]


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    target = db_path or DB_PATH
    conn = sqlite3.connect(str(target), timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Initialize SQLite schema, enable WAL mode, and apply v2/v3 migrations."""
    with _connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.executescript(_SCHEMA_SQL)
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(llm_logs)").fetchall()
        }
        for col_name, col_def in _MIGRATION_COLUMNS:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE llm_logs ADD COLUMN {col_name} {col_def}")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_llm_logs_app_id ON llm_logs (app_id, timestamp DESC)"
        )
        conn.execute(
            "UPDATE llm_logs SET requested_model = model WHERE requested_model IS NULL"
        )


_SECRET_NON_VALUES: frozenset[str] = frozenset(
    {
        "required",
        "missing",
        "invalid",
        "incorrect",
        "wrong",
        "empty",
        "blank",
        "expired",
        "revoked",
        "unknown",
        "none",
        "null",
        "true",
        "false",
        "redacted",
        "set",
        "unset",
        "configured",
        "hashed",
        "encrypted",
        "stored",
        "optional",
    }
)

_NATURAL_SECRET_RE = re.compile(
    r"(\b(?:password|passcode|passphrase|pin|api[_-]?key|secret(?:[_-]?key)?|"
    r"access[_-]?token|private[_-]?key|token)"
    r"(?:\s+(?:for|of)\s+[A-Za-z0-9._@-]+(?:\s+[A-Za-z0-9._@-]+)?)?"
    r"\s*(?:is\s+|=|:)\s*)"
    r"(\"[^\"]+\"|'[^']+'|[^\s,;\"']+)",
    re.IGNORECASE,
)


def _redact_natural_secret(match: re.Match[str]) -> str:
    prefix = match.group(1)
    raw_val = match.group(2).strip("\"'").lower()
    if raw_val in _SECRET_NON_VALUES:
        return match.group(0)
    return f"{prefix}[REDACTED]"


_SECRET_REDACT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bBearer\s+[A-Za-z0-9._-]{10,}", re.IGNORECASE), "Bearer [REDACTED]"),
    (re.compile(r"\b(?:sk|hlk)_[A-Za-z0-9_-]{8,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{12,}"), "[REDACTED_KEY]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{16,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bAIza[A-Za-z0-9_-]{20,}"), "[REDACTED_KEY]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"), "[REDACTED_JWT]"),
]


def sanitize_log_text(text: str | None, *, store_raw: bool | None = None) -> str | None:
    """Redact inline secrets or opt out of storing raw prompt/response text."""
    if text is None:
        return None
    env_store = os.getenv("LOG_RAW_PROMPTS", "true").strip().lower() not in ("0", "false", "no")
    should_store = env_store if store_raw is None else bool(store_raw)
    if not should_store:
        return "[REDACTED]"

    sanitized = str(text)
    for pattern, replacement in _SECRET_REDACT_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return _NATURAL_SECRET_RE.sub(_redact_natural_secret, sanitized)


def insert_log(record: dict[str, Any], db_path: Path | None = None) -> None:
    """Insert a single telemetry record (safe to run in FastAPI BackgroundTasks)."""
    timestamp = record.get("timestamp") or datetime.now(timezone.utc).isoformat()
    prompt_tokens = int(record.get("prompt_tokens", 0) or 0)
    completion_tokens = int(record.get("completion_tokens", 0) or 0)
    total_tokens = int(
        record.get("total_tokens", prompt_tokens + completion_tokens)
    )

    app_id = str(record.get("app_id") or "default")
    model = str(record.get("model", ""))
    requested_model = str(record.get("requested_model") or model)
    fallback_used = 1 if record.get("fallback_used") else 0
    guardrail_category = record.get("guardrail_category")
    attempts_count = max(1, int(record.get("attempts_count", 1) or 1))
    store_raw = record.get("store_prompt")
    clean_prompt = sanitize_log_text(str(record.get("prompt", "")), store_raw=store_raw) or ""
    clean_response = sanitize_log_text(record.get("response"), store_raw=store_raw)

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO llm_logs (
                timestamp,
                app_id,
                model,
                requested_model,
                prompt,
                response,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                latency_ms,
                estimated_cost_usd,
                status,
                error_message,
                fallback_used,
                guardrail_category,
                attempts_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                app_id,
                model,
                requested_model,
                clean_prompt,
                clean_response,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                float(record.get("latency_ms", 0.0)),
                float(record.get("estimated_cost_usd", 0.0)),
                str(record.get("status", "success")),
                record.get("error_message"),
                fallback_used,
                guardrail_category,
                attempts_count,
            ),
        )


def _compute_p95(values: list[float]) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    index = max(0, math.ceil(0.95 * len(sorted_vals)) - 1)
    return round(sorted_vals[index], 2)


def get_stats(
    recent_limit: int = 30,
    app_id: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Aggregate KPI metrics, per-model breakdown, and recent latency series."""
    where_clause = "WHERE app_id = ?" if app_id else ""
    params: tuple[Any, ...] = (app_id,) if app_id else ()
    latency_where = (
        "WHERE app_id = ? AND status NOT IN ('blocked', 'rate_limited')"
        if app_id
        else "WHERE status NOT IN ('blocked', 'rate_limited')"
    )

    with _connect(db_path) as conn:
        summary = conn.execute(
            f"""
            SELECT
                COUNT(*) AS total_calls,
                COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) AS total_completion_tokens,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(AVG(CASE WHEN status NOT IN ('blocked', 'rate_limited') THEN latency_ms END), 0.0) AS avg_latency_ms,
                COALESCE(SUM(estimated_cost_usd), 0.0) AS total_cost_usd,
                COALESCE(SUM(CASE WHEN status != 'success' THEN 1 ELSE 0 END), 0) AS error_count,
                COALESCE(SUM(CASE WHEN status = 'blocked' THEN 1 ELSE 0 END), 0) AS blocked_count,
                COALESCE(SUM(CASE WHEN status = 'rate_limited' THEN 1 ELSE 0 END), 0) AS rate_limited_count,
                COALESCE(SUM(CASE WHEN fallback_used = 1 AND status = 'success' THEN 1 ELSE 0 END), 0) AS fallback_count
            FROM llm_logs
            {where_clause}
            """,
            params,
        ).fetchone()

        latency_rows = conn.execute(
            f"SELECT latency_ms FROM llm_logs {latency_where} ORDER BY id ASC",
            params,
        ).fetchall()
        all_latencies = [float(r["latency_ms"]) for r in latency_rows]

        by_model_rows = conn.execute(
            f"""
            SELECT
                model,
                COUNT(*) AS calls,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                COALESCE(SUM(estimated_cost_usd), 0.0) AS total_cost_usd,
                COALESCE(SUM(CASE WHEN status != 'success' THEN 1 ELSE 0 END), 0) AS error_count
            FROM llm_logs
            {where_clause}
            GROUP BY model
            ORDER BY calls DESC, model ASC
            """,
            params,
        ).fetchall()

        recent_rows = conn.execute(
            f"""
            SELECT
                id,
                timestamp,
                app_id,
                model,
                requested_model,
                latency_ms,
                total_tokens,
                estimated_cost_usd,
                status,
                fallback_used,
                guardrail_category,
                attempts_count
            FROM llm_logs
            {where_clause}
            ORDER BY id DESC
            LIMIT ?
            """,
            (*params, max(1, int(recent_limit))),
        ).fetchall()

    total_calls = int(summary["total_calls"])
    error_count = int(summary["error_count"])
    blocked_count = int(summary["blocked_count"])
    rate_limited_count = int(summary["rate_limited_count"])
    fallback_count = int(summary["fallback_count"])
    error_rate = round((error_count / total_calls) * 100, 2) if total_calls else 0.0
    blocked_rate = round((blocked_count / total_calls) * 100, 2) if total_calls else 0.0
    rate_limited_rate = round((rate_limited_count / total_calls) * 100, 2) if total_calls else 0.0

    by_model = [
        {
            "model": row["model"],
            "calls": int(row["calls"]),
            "total_tokens": int(row["total_tokens"]),
            "avg_latency_ms": round(float(row["avg_latency_ms"]), 2),
            "total_cost_usd": round(float(row["total_cost_usd"]), 8),
            "error_count": int(row["error_count"]),
        }
        for row in by_model_rows
    ]

    # Return chronological order for charting
    recent_latencies = [dict(row) for row in reversed(recent_rows)]

    return {
        "total_calls": total_calls,
        "total_prompt_tokens": int(summary["total_prompt_tokens"]),
        "total_completion_tokens": int(summary["total_completion_tokens"]),
        "total_tokens": int(summary["total_tokens"]),
        "avg_latency_ms": round(float(summary["avg_latency_ms"]), 2),
        "p95_latency_ms": _compute_p95(all_latencies),
        "total_cost_usd": round(float(summary["total_cost_usd"]), 8),
        "error_count": error_count,
        "error_rate": error_rate,
        "blocked_count": blocked_count,
        "blocked_rate": blocked_rate,
        "rate_limited_count": rate_limited_count,
        "rate_limited_rate": rate_limited_rate,
        "fallback_count": fallback_count,
        "by_model": by_model,
        "recent_latencies": recent_latencies,
    }


def get_logs(
    limit: int = 25,
    app_id: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return recent raw call records sorted newest-first, optionally scoped to app_id."""
    safe_limit = max(1, min(int(limit), 500))
    where_clause = "WHERE app_id = ?" if app_id else ""
    params: tuple[Any, ...] = (app_id, safe_limit) if app_id else (safe_limit,)
    with _connect(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT
                id,
                timestamp,
                app_id,
                model,
                requested_model,
                prompt,
                response,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                latency_ms,
                estimated_cost_usd,
                status,
                error_message,
                fallback_used,
                guardrail_category,
                attempts_count
            FROM llm_logs
            {where_clause}
            ORDER BY id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
    return [dict(row) for row in rows]


def clear_logs(db_path: Path | None = None) -> int:
    """Delete all call records from llm_logs and reset the autoincrement counter."""
    with _connect(db_path) as conn:
        cursor = conn.execute("DELETE FROM llm_logs")
        conn.execute("DELETE FROM sqlite_sequence WHERE name = 'llm_logs'")
        return int(cursor.rowcount or 0)


def get_app_budget(
    app_id: str, db_path: Path | None = None
) -> dict[str, Any] | None:
    """Return custom budget settings for app_id, or None if using defaults."""
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT app_id, requests_per_minute, daily_token_budget, daily_cost_budget_usd, updated_at
            FROM app_budgets
            WHERE app_id = ?
            """,
            (app_id,),
        ).fetchone()
    return dict(row) if row else None


def list_app_budgets(db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return all configured per-app budgets sorted by app_id."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT app_id, requests_per_minute, daily_token_budget, daily_cost_budget_usd, updated_at
            FROM app_budgets
            ORDER BY app_id ASC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def upsert_app_budget(
    app_id: str,
    requests_per_minute: int,
    daily_token_budget: int,
    daily_cost_budget_usd: float,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Create or update rate/budget limits for an app_id."""
    updated_at = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO app_budgets (
                app_id, requests_per_minute, daily_token_budget, daily_cost_budget_usd, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(app_id) DO UPDATE SET
                requests_per_minute = excluded.requests_per_minute,
                daily_token_budget = excluded.daily_token_budget,
                daily_cost_budget_usd = excluded.daily_cost_budget_usd,
                updated_at = excluded.updated_at
            """,
            (
                app_id,
                int(requests_per_minute),
                int(daily_token_budget),
                float(daily_cost_budget_usd),
                updated_at,
            ),
        )
    return {
        "app_id": app_id,
        "requests_per_minute": int(requests_per_minute),
        "daily_token_budget": int(daily_token_budget),
        "daily_cost_budget_usd": float(daily_cost_budget_usd),
        "updated_at": updated_at,
    }


def get_app_daily_usage(
    app_id: str, db_path: Path | None = None
) -> dict[str, Any]:
    """Return today's (UTC) cumulative tokens and USD cost from usage_ledger (decoupled from llm_logs)."""
    day_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT reserved_tokens, actual_tokens, reserved_cost_usd, actual_cost_usd
            FROM usage_ledger
            WHERE app_id = ? AND utc_date = ?
            """,
            (app_id, day_prefix),
        ).fetchone()

    reserved_tokens = int(row["reserved_tokens"]) if row else 0
    actual_tokens = int(row["actual_tokens"]) if row else 0
    reserved_cost = float(row["reserved_cost_usd"]) if row else 0.0
    actual_cost = float(row["actual_cost_usd"]) if row else 0.0

    return {
        "app_id": app_id,
        "date_utc": day_prefix,
        "reserved_tokens": reserved_tokens,
        "actual_tokens": actual_tokens,
        "tokens_today": reserved_tokens + actual_tokens,
        "reserved_cost_usd": round(reserved_cost, 8),
        "actual_cost_usd": round(actual_cost, 8),
        "cost_today_usd": round(reserved_cost + actual_cost, 8),
    }


def create_api_key_record(
    key_hash: str,
    key_prefix: str,
    app_id: str,
    role: str = "app",
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Insert a new hashed API key record (never stores plaintext keys)."""
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO api_keys (key_hash, key_prefix, app_id, role, is_active, created_at)
            VALUES (?, ?, ?, ?, 1, ?)
            """,
            (key_hash, key_prefix, app_id, role, created_at),
        )
        key_id = int(cursor.lastrowid or 0)
    return {
        "id": key_id,
        "key_prefix": key_prefix,
        "app_id": app_id,
        "role": role,
        "is_active": 1,
        "created_at": created_at,
    }


def get_key_by_hash(
    key_hash: str, db_path: Path | None = None
) -> dict[str, Any] | None:
    """Look up any API key record (active or revoked) by its SHA-256 hash."""
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, key_prefix, app_id, role, is_active, created_at
            FROM api_keys
            WHERE key_hash = ?
            """,
            (key_hash,),
        ).fetchone()
    return dict(row) if row else None


def get_active_key_by_hash(
    key_hash: str, db_path: Path | None = None
) -> dict[str, Any] | None:
    """Look up an active API key record by its SHA-256 hash."""
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, key_prefix, app_id, role, is_active, created_at
            FROM api_keys
            WHERE key_hash = ? AND is_active = 1
            """,
            (key_hash,),
        ).fetchone()
    return dict(row) if row else None


def release_stale_reservations(db_path: Path | None = None) -> int:
    """Zero out orphaned reserved_tokens/reserved_cost_usd on server startup."""
    updated_at = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE usage_ledger
            SET reserved_tokens = 0,
                reserved_cost_usd = 0.0,
                updated_at = ?
            WHERE reserved_tokens > 0 OR reserved_cost_usd > 0.0
            """,
            (updated_at,),
        )
        return int(cursor.rowcount or 0)


def list_api_keys(db_path: Path | None = None) -> list[dict[str, Any]]:
    """List all API key metadata (never returns key_hash or plaintext)."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, key_prefix, app_id, role, is_active, created_at
            FROM api_keys
            ORDER BY id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def revoke_api_key(key_id: int, db_path: Path | None = None) -> bool:
    """Deactivate an API key by ID. Returns True if a row was updated."""
    with _connect(db_path) as conn:
        cursor = conn.execute(
            "UPDATE api_keys SET is_active = 0 WHERE id = ? AND is_active = 1",
            (int(key_id),),
        )
        return int(cursor.rowcount or 0) > 0
