"""Zero-Redis per-app rate limiter and atomic two-phase budget ledger (v4 Phase 1).

Combines:
  1. An in-memory thread-safe 60-second sliding window for requests-per-minute (RPM).
  2. Atomic SQLite `BEGIN IMMEDIATE` two-phase reservation & reconciliation on
     `usage_ledger` (decoupled from `llm_logs` so `DELETE /logs` cannot wipe spend).
"""

from __future__ import annotations

import math
import os
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.db import DB_PATH, get_app_budget, get_app_daily_usage, list_app_budgets
from app.pricing import calculate_cost

DEFAULT_RPM = int(os.getenv("DEFAULT_APP_RPM", "30"))
DEFAULT_DAILY_TOKEN_BUDGET = int(os.getenv("DEFAULT_DAILY_TOKEN_BUDGET", "100000"))
DEFAULT_DAILY_COST_BUDGET_USD = float(os.getenv("DEFAULT_DAILY_COST_BUDGET_USD", "1.0"))
DEFAULT_MAX_OUTPUT_TOKENS = int(os.getenv("DEFAULT_MAX_OUTPUT_TOKENS", "512"))

_WINDOW_SECONDS = 60.0
_lock = threading.Lock()
_rpm_windows: dict[str, deque[float]] = {}


def normalize_app_id(raw_app_id: str | None) -> str:
    """Normalize an app_id string, defaulting to 'default'."""
    cleaned = (raw_app_id or "").strip()
    return cleaned[:64] if cleaned else "default"


def get_effective_budget(app_id: str, db_path: Path | None = None) -> dict[str, Any]:
    """Return custom budget for app_id if configured, else default limits."""
    custom = get_app_budget(app_id, db_path=db_path)
    if custom:
        return {**custom, "is_default": False}
    return {
        "app_id": app_id,
        "requests_per_minute": DEFAULT_RPM,
        "daily_token_budget": DEFAULT_DAILY_TOKEN_BUDGET,
        "daily_cost_budget_usd": DEFAULT_DAILY_COST_BUDGET_USD,
        "updated_at": None,
        "is_default": True,
    }


def _seconds_until_utc_midnight() -> int:
    now = datetime.now(timezone.utc)
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, int((tomorrow - now).total_seconds()))


def estimate_request_budget(
    prompt: str,
    model: str,
    max_output_tokens: int | None = None,
) -> tuple[int, int, int, float]:
    """Estimate (prompt_tokens, output_cap, total_tokens, cost_usd) for reservation."""
    est_prompt_tokens = max(16, len(prompt) // 4 + 16)
    output_cap = max(
        1,
        int(max_output_tokens if max_output_tokens is not None else DEFAULT_MAX_OUTPUT_TOKENS),
    )
    est_total = est_prompt_tokens + output_cap
    est_cost = calculate_cost(model, est_prompt_tokens, output_cap)
    return est_prompt_tokens, output_cap, est_total, est_cost


def _check_and_consume_rpm(app_id: str, rpm_limit: int) -> tuple[bool, int, int]:
    """Check & record 1 slot in the 60s sliding window. Returns (allowed, retry_after, used)."""
    now = time.monotonic()
    cutoff = now - _WINDOW_SECONDS
    with _lock:
        window = _rpm_windows.setdefault(app_id, deque())
        while window and window[0] <= cutoff:
            window.popleft()

        if len(window) >= rpm_limit:
            oldest = window[0]
            retry_after = max(1, int(math.ceil((oldest + _WINDOW_SECONDS) - now)))
            return False, retry_after, len(window)

        window.append(now)
        return True, 0, len(window)


def reserve_budget(
    raw_app_id: str | None,
    prompt: str = "",
    model: str = "qwen2.5:1.5b",
    *,
    max_output_tokens: int | None = None,
    estimated_tokens: int | None = None,
    estimated_cost_usd: float | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Atomically reserve daily token/cost budget using SQLite BEGIN IMMEDIATE."""
    app_id = normalize_app_id(raw_app_id)
    budget = get_effective_budget(app_id, db_path=db_path)
    rpm_limit = max(1, int(budget["requests_per_minute"]))
    token_limit = max(1, int(budget["daily_token_budget"]))
    cost_limit = max(0.0001, float(budget["daily_cost_budget_usd"]))

    # 1. Fast in-memory RPM check
    rpm_ok, retry_after, rpm_used = _check_and_consume_rpm(app_id, rpm_limit)
    if not rpm_ok:
        return {
            "allowed": False,
            "app_id": app_id,
            "limit_type": "requests_per_minute",
            "retry_after_seconds": retry_after,
            "error": (
                f"Rate limit exceeded for '{app_id}' "
                f"({rpm_used}/{rpm_limit} requests in the last 60s)."
            ),
            "budget": budget,
            "reservation": None,
        }

    # 2. Atomic SQLite reservation inside BEGIN IMMEDIATE write lock
    est_prompt, output_cap, est_tokens, est_cost = estimate_request_budget(
        prompt, model, max_output_tokens=max_output_tokens
    )
    explicit_override = estimated_tokens is not None
    if explicit_override:
        est_tokens = max(0, int(estimated_tokens))
    if estimated_cost_usd is not None:
        est_cost = max(0.0, float(estimated_cost_usd))

    target_db = db_path or DB_PATH
    utc_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    now_iso = datetime.now(timezone.utc).isoformat()

    conn = sqlite3.connect(str(target_db), timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            INSERT OR IGNORE INTO usage_ledger (
                app_id, utc_date, reserved_tokens, actual_tokens,
                reserved_cost_usd, actual_cost_usd, updated_at
            ) VALUES (?, ?, 0, 0, 0.0, 0.0, ?)
            """,
            (app_id, utc_date, now_iso),
        )
        row = conn.execute(
            """
            SELECT reserved_tokens, actual_tokens, reserved_cost_usd, actual_cost_usd
            FROM usage_ledger
            WHERE app_id = ? AND utc_date = ?
            """,
            (app_id, utc_date),
        ).fetchone()

        used_tokens = int(row["reserved_tokens"]) + int(row["actual_tokens"])
        used_cost = float(row["reserved_cost_usd"]) + float(row["actual_cost_usd"])

        # When caller didn't force max_output_tokens, clamp output cap to remaining budget
        if not explicit_override and max_output_tokens is None:
            remaining_for_output = (token_limit - used_tokens) - est_prompt
            if remaining_for_output < 1:
                conn.execute("ROLLBACK")
                return {
                    "allowed": False,
                    "app_id": app_id,
                    "limit_type": "daily_token_budget",
                    "retry_after_seconds": _seconds_until_utc_midnight(),
                    "error": (
                        f"Daily token budget exceeded for '{app_id}' "
                        f"({used_tokens}/{token_limit} tokens used/reserved)."
                    ),
                    "budget": budget,
                    "reservation": None,
                }
            if remaining_for_output < output_cap:
                output_cap = remaining_for_output
                est_tokens = est_prompt + output_cap
                if estimated_cost_usd is None:
                    est_cost = calculate_cost(model, est_prompt, output_cap)

        if used_tokens + est_tokens > token_limit:
            conn.execute("ROLLBACK")
            return {
                "allowed": False,
                "app_id": app_id,
                "limit_type": "daily_token_budget",
                "retry_after_seconds": _seconds_until_utc_midnight(),
                "error": (
                    f"Daily token budget exceeded for '{app_id}' "
                    f"({used_tokens}/{token_limit} tokens used/reserved, need {est_tokens})."
                ),
                "budget": budget,
                "reservation": None,
            }

        if used_cost + est_cost > cost_limit:
            conn.execute("ROLLBACK")
            return {
                "allowed": False,
                "app_id": app_id,
                "limit_type": "daily_cost_budget_usd",
                "retry_after_seconds": _seconds_until_utc_midnight(),
                "error": (
                    f"Daily cost budget exceeded for '{app_id}' "
                    f"(${used_cost:.6f}/${cost_limit:.4f} used/reserved)."
                ),
                "budget": budget,
                "reservation": None,
            }

        conn.execute(
            """
            UPDATE usage_ledger
            SET reserved_tokens = reserved_tokens + ?,
                reserved_cost_usd = reserved_cost_usd + ?,
                updated_at = ?
            WHERE app_id = ? AND utc_date = ?
            """,
            (est_tokens, est_cost, now_iso, app_id, utc_date),
        )
        conn.execute("COMMIT")
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise
    finally:
        conn.close()

    return {
        "allowed": True,
        "app_id": app_id,
        "limit_type": None,
        "retry_after_seconds": 0,
        "error": None,
        "rpm_used": rpm_used,
        "max_output_tokens": output_cap,
        "budget": budget,
        "reservation": {
            "app_id": app_id,
            "utc_date": utc_date,
            "reserved_tokens": est_tokens,
            "reserved_cost_usd": est_cost,
            "max_output_tokens": output_cap,
            "db_path": db_path,
        },
    }


def reconcile_budget(
    reservation: dict[str, Any] | None,
    *,
    actual_tokens: int = 0,
    actual_cost_usd: float = 0.0,
) -> None:
    """Release reserved budget and commit actual token/cost usage atomically."""
    if not reservation:
        return

    target_db = reservation.get("db_path") or DB_PATH
    app_id = str(reservation["app_id"])
    utc_date = str(reservation["utc_date"])
    res_tokens = int(reservation.get("reserved_tokens", 0) or 0)
    res_cost = float(reservation.get("reserved_cost_usd", 0.0) or 0.0)
    act_tokens = max(0, int(actual_tokens or 0))
    act_cost = max(0.0, float(actual_cost_usd or 0.0))
    now_iso = datetime.now(timezone.utc).isoformat()

    conn = sqlite3.connect(str(target_db), timeout=10.0, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            UPDATE usage_ledger
            SET reserved_tokens = MAX(0, reserved_tokens - ?),
                actual_tokens = actual_tokens + ?,
                reserved_cost_usd = MAX(0.0, reserved_cost_usd - ?),
                actual_cost_usd = actual_cost_usd + ?,
                updated_at = ?
            WHERE app_id = ? AND utc_date = ?
            """,
            (res_tokens, act_tokens, res_cost, act_cost, now_iso, app_id, utc_date),
        )
        conn.execute("COMMIT")
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise
    finally:
        conn.close()


def check_and_consume(
    raw_app_id: str | None, db_path: Path | None = None
) -> dict[str, Any]:
    """Compatibility wrapper calling reserve_budget() with zero-size estimate."""
    return reserve_budget(raw_app_id, estimated_tokens=0, estimated_cost_usd=0.0, db_path=db_path)


def get_budgets_overview(
    app_id: str | None = None, db_path: Path | None = None
) -> dict[str, Any]:
    """Return default limits plus configured per-app budgets (scoped if app_id is set)."""
    if app_id:
        budget = get_effective_budget(app_id, db_path=db_path)
        return {
            "defaults": {
                "requests_per_minute": DEFAULT_RPM,
                "daily_token_budget": DEFAULT_DAILY_TOKEN_BUDGET,
                "daily_cost_budget_usd": DEFAULT_DAILY_COST_BUDGET_USD,
            },
            "apps": [{**budget, "usage": get_app_daily_usage(app_id, db_path=db_path)}],
        }

    configured = list_app_budgets(db_path=db_path)
    items = []
    seen: set[str] = set()
    for row in configured:
        aid = row["app_id"]
        seen.add(aid)
        items.append({**row, "usage": get_app_daily_usage(aid, db_path=db_path)})

    if "default" not in seen:
        items.insert(
            0,
            {
                **get_effective_budget("default", db_path=db_path),
                "usage": get_app_daily_usage("default", db_path=db_path),
            },
        )

    return {
        "defaults": {
            "requests_per_minute": DEFAULT_RPM,
            "daily_token_budget": DEFAULT_DAILY_TOKEN_BUDGET,
            "daily_cost_budget_usd": DEFAULT_DAILY_COST_BUDGET_USD,
        },
        "apps": items,
    }


def reset_rpm_windows() -> None:
    """Clear in-memory RPM sliding windows (useful for tests)."""
    with _lock:
        _rpm_windows.clear()
