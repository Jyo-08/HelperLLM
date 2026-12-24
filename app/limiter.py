"""Zero-Redis per-app rate limiter and daily token/cost budget guard (v3 Phase 1).

Combines:
  1. An in-memory thread-safe 60-second sliding window for requests-per-minute (RPM).
  2. SQLite-backed daily UTC token and USD cost budgets (persisted across restarts).
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.db import get_app_budget, get_app_daily_usage, list_app_budgets

DEFAULT_RPM = int(os.getenv("DEFAULT_APP_RPM", "30"))
DEFAULT_DAILY_TOKEN_BUDGET = int(os.getenv("DEFAULT_DAILY_TOKEN_BUDGET", "100000"))
DEFAULT_DAILY_COST_BUDGET_USD = float(os.getenv("DEFAULT_DAILY_COST_BUDGET_USD", "1.0"))

_WINDOW_SECONDS = 60.0
_lock = threading.Lock()
_rpm_windows: dict[str, deque[float]] = {}


def normalize_app_id(raw_app_id: str | None) -> str:
    """Normalize an X-App-Id header value, defaulting to 'default'."""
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


def check_and_consume(
    raw_app_id: str | None, db_path: Path | None = None
) -> dict[str, Any]:
    """Check RPM + daily token/cost budgets for app_id and consume 1 RPM slot if allowed."""
    app_id = normalize_app_id(raw_app_id)
    budget = get_effective_budget(app_id, db_path=db_path)
    rpm_limit = max(1, int(budget["requests_per_minute"]))
    token_limit = max(1, int(budget["daily_token_budget"]))
    cost_limit = max(0.0001, float(budget["daily_cost_budget_usd"]))

    # 1. Check daily token & cost budgets in SQLite
    usage = get_app_daily_usage(app_id, db_path=db_path)
    if usage["tokens_today"] >= token_limit:
        return {
            "allowed": False,
            "app_id": app_id,
            "limit_type": "daily_token_budget",
            "retry_after_seconds": _seconds_until_utc_midnight(),
            "error": (
                f"Daily token budget exceeded for '{app_id}' "
                f"({usage['tokens_today']}/{token_limit} tokens)."
            ),
            "budget": budget,
            "usage": usage,
        }

    if usage["cost_today_usd"] >= cost_limit:
        return {
            "allowed": False,
            "app_id": app_id,
            "limit_type": "daily_cost_budget_usd",
            "retry_after_seconds": _seconds_until_utc_midnight(),
            "error": (
                f"Daily cost budget exceeded for '{app_id}' "
                f"(${usage['cost_today_usd']:.6f}/${cost_limit:.4f})."
            ),
            "budget": budget,
            "usage": usage,
        }

    # 2. Check & consume in-memory 60s sliding-window RPM slot
    now = time.monotonic()
    cutoff = now - _WINDOW_SECONDS
    with _lock:
        window = _rpm_windows.setdefault(app_id, deque())
        while window and window[0] <= cutoff:
            window.popleft()

        if len(window) >= rpm_limit:
            oldest = window[0]
            retry_after = max(1, int(math.ceil((oldest + _WINDOW_SECONDS) - now)))
            return {
                "allowed": False,
                "app_id": app_id,
                "limit_type": "requests_per_minute",
                "retry_after_seconds": retry_after,
                "error": (
                    f"Rate limit exceeded for '{app_id}' "
                    f"({len(window)}/{rpm_limit} requests in the last 60s)."
                ),
                "budget": budget,
                "usage": usage,
            }

        window.append(now)
        rpm_used = len(window)

    return {
        "allowed": True,
        "app_id": app_id,
        "limit_type": None,
        "retry_after_seconds": 0,
        "error": None,
        "rpm_used": rpm_used,
        "budget": budget,
        "usage": usage,
    }


def get_budgets_overview(db_path: Path | None = None) -> dict[str, Any]:
    """Return default limits plus all configured per-app budgets and today's usage."""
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
