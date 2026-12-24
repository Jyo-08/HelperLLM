"""SQLite telemetry storage layer for the LLM Cost & Latency Dashboard."""

from __future__ import annotations

import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent.parent / "llm_logs.db"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS llm_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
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

CREATE INDEX IF NOT EXISTS idx_llm_logs_timestamp ON llm_logs (timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_llm_logs_model ON llm_logs (model);
"""

# Columns added in v2 — migrated idempotently for existing v1 databases
_V2_MIGRATION_COLUMNS: list[tuple[str, str]] = [
    ("requested_model", "TEXT"),
    ("fallback_used", "INTEGER NOT NULL DEFAULT 0"),
    ("guardrail_category", "TEXT"),
    ("attempts_count", "INTEGER NOT NULL DEFAULT 1"),
]


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    target = db_path or DB_PATH
    conn = sqlite3.connect(str(target), timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Initialize SQLite schema, enable WAL mode, and apply v2 column migrations."""
    with _connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.executescript(_SCHEMA_SQL)
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(llm_logs)").fetchall()
        }
        for col_name, col_def in _V2_MIGRATION_COLUMNS:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE llm_logs ADD COLUMN {col_name} {col_def}")
        conn.execute(
            "UPDATE llm_logs SET requested_model = model WHERE requested_model IS NULL"
        )


def insert_log(record: dict[str, Any], db_path: Path | None = None) -> None:
    """Insert a single telemetry record (safe to run in FastAPI BackgroundTasks)."""
    timestamp = record.get("timestamp") or datetime.now(timezone.utc).isoformat()
    prompt_tokens = int(record.get("prompt_tokens", 0) or 0)
    completion_tokens = int(record.get("completion_tokens", 0) or 0)
    total_tokens = int(
        record.get("total_tokens", prompt_tokens + completion_tokens)
    )

    model = str(record.get("model", ""))
    requested_model = str(record.get("requested_model") or model)
    fallback_used = 1 if record.get("fallback_used") else 0
    guardrail_category = record.get("guardrail_category")
    attempts_count = max(1, int(record.get("attempts_count", 1) or 1))

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO llm_logs (
                timestamp,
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
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                model,
                requested_model,
                str(record.get("prompt", "")),
                record.get("response"),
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
    recent_limit: int = 30, db_path: Path | None = None
) -> dict[str, Any]:
    """Aggregate KPI metrics, per-model breakdown, and recent latency series."""
    with _connect(db_path) as conn:
        summary = conn.execute(
            """
            SELECT
                COUNT(*) AS total_calls,
                COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) AS total_completion_tokens,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                COALESCE(SUM(estimated_cost_usd), 0.0) AS total_cost_usd,
                COALESCE(SUM(CASE WHEN status != 'success' THEN 1 ELSE 0 END), 0) AS error_count,
                COALESCE(SUM(CASE WHEN status = 'blocked' THEN 1 ELSE 0 END), 0) AS blocked_count,
                COALESCE(SUM(CASE WHEN fallback_used = 1 AND status = 'success' THEN 1 ELSE 0 END), 0) AS fallback_count
            FROM llm_logs
            """
        ).fetchone()

        latency_rows = conn.execute(
            "SELECT latency_ms FROM llm_logs ORDER BY id ASC"
        ).fetchall()
        all_latencies = [float(r["latency_ms"]) for r in latency_rows]

        by_model_rows = conn.execute(
            """
            SELECT
                model,
                COUNT(*) AS calls,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                COALESCE(SUM(estimated_cost_usd), 0.0) AS total_cost_usd,
                COALESCE(SUM(CASE WHEN status != 'success' THEN 1 ELSE 0 END), 0) AS error_count
            FROM llm_logs
            GROUP BY model
            ORDER BY calls DESC, model ASC
            """
        ).fetchall()

        recent_rows = conn.execute(
            """
            SELECT
                id,
                timestamp,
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
            ORDER BY id DESC
            LIMIT ?
            """,
            (max(1, int(recent_limit)),),
        ).fetchall()

    total_calls = int(summary["total_calls"])
    error_count = int(summary["error_count"])
    blocked_count = int(summary["blocked_count"])
    fallback_count = int(summary["fallback_count"])
    error_rate = round((error_count / total_calls) * 100, 2) if total_calls else 0.0
    blocked_rate = round((blocked_count / total_calls) * 100, 2) if total_calls else 0.0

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
        "fallback_count": fallback_count,
        "by_model": by_model,
        "recent_latencies": recent_latencies,
    }


def get_logs(
    limit: int = 25, db_path: Path | None = None
) -> list[dict[str, Any]]:
    """Return recent raw call records sorted newest-first."""
    safe_limit = max(1, min(int(limit), 500))
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                timestamp,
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
            ORDER BY id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def clear_logs(db_path: Path | None = None) -> int:
    """Delete all call records from llm_logs and reset the autoincrement counter."""
    with _connect(db_path) as conn:
        cursor = conn.execute("DELETE FROM llm_logs")
        conn.execute("DELETE FROM sqlite_sequence WHERE name = 'llm_logs'")
        return int(cursor.rowcount or 0)
