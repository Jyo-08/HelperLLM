"""FastAPI middleware proxy and telemetry API for local Ollama models."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from app.auth import bootstrap_keys_from_env, issue_api_key, require_admin, require_api_key
from app.db import (
    clear_logs,
    get_logs,
    get_stats,
    init_db,
    insert_log,
    list_api_keys,
    release_stale_reservations,
    revoke_api_key,
    upsert_app_budget,
)
from app.guardrails import get_rule_categories, scan_prompt
from app.limiter import get_budgets_overview, normalize_app_id, reconcile_budget, reserve_budget
from app.providers import generate_completion
from app.routing import execute_with_fallback, get_all_routes
from app.telemetry import format_prometheus_metrics, record_chat_span

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_FILE = STATIC_DIR / "index.html"
REQUEST_TIMEOUT_SECONDS = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "45"))


MAX_PROMPT_CHARS = int(os.getenv("MAX_PROMPT_CHARS", "32000"))


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    release_stale_reservations()
    bootstrap_keys_from_env()
    yield


app = FastAPI(
    title="HelperLLM — LLM Cost, Latency & Gateway",
    description=(
        "FastAPI LLM gateway with atomic per-app budgets, SHA-256 API key auth, "
        "best-effort rule-based guardrails, and cloud-to-local Ollama failover."
    ),
    version="4.0.0",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=MAX_PROMPT_CHARS,
        description="Prompt text to send upstream (max 32,000 chars by default).",
    )
    model: str = Field(
        default="qwen2.5:1.5b",
        min_length=1,
        description="Local Ollama model name (e.g. qwen2.5:1.5b or qwen2.5:0.5b).",
    )
    enable_guardrails: bool = Field(
        default=True,
        description="Run deterministic pre-flight prompt guardrail scan before inference.",
    )
    enable_fallback: bool = Field(
        default=True,
        description="Automatically fail over down the configured routing chain on errors.",
    )
    store_prompt: bool | None = Field(
        default=None,
        description="Override LOG_RAW_PROMPTS per request (false stores '[REDACTED]').",
    )
    max_tokens: int | None = Field(
        default=None,
        ge=1,
        le=8192,
        description="Maximum output tokens to generate and reserve against budget.",
    )


class BudgetUpdateRequest(BaseModel):
    requests_per_minute: int = Field(..., ge=1, le=10000)
    daily_token_budget: int = Field(..., ge=1, le=100_000_000)
    daily_cost_budget_usd: float = Field(..., gt=0.0, le=10000.0)


class KeyCreateRequest(BaseModel):
    app_id: str = Field(..., min_length=1, max_length=64)
    role: str = Field(default="app", pattern="^(app|admin)$")


@app.get("/", response_model=None)
def serve_ui() -> FileResponse | HTMLResponse:
    """Serve the unified split-screen Prompt Tester + Live Dashboard UI."""
    if INDEX_FILE.is_file():
        return FileResponse(INDEX_FILE, headers={"Cache-Control": "no-store"})
    return HTMLResponse(
        content=(
            "<html><body style='font-family:system-ui;padding:2rem;'>"
            "<h1>Unified LLM Cost &amp; Latency Dashboard</h1>"
            "<p>Backend is running. Add <code>app/static/index.html</code> (Phase 4) "
            "or inspect endpoints at <a href='/docs'>/docs</a>.</p>"
            "</body></html>"
        ),
        status_code=200,
    )


@app.get("/models")
def list_models() -> dict[str, Any]:
    """Return locally installed Ollama models so the UI dropdown stays dynamic."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        payload = resp.json()
        models = [
            item.get("name")
            for item in payload.get("models", [])
            if item.get("name")
        ]
        return {"models": models, "ollama_online": True}
    except requests.RequestException as exc:
        return {"models": [], "ollama_online": False, "error": str(exc)}


@app.get("/guardrails/rules")
def guardrail_rules_endpoint() -> dict[str, Any]:
    """Return active guardrail rule categories, severities, and rule names."""
    categories = get_rule_categories()
    return {
        "category_count": len(categories),
        "categories": categories,
    }


@app.get("/routes")
def routes_endpoint() -> dict[str, Any]:
    """Return configured smart fallback routing chains."""
    return {"routes": get_all_routes()}


@app.get("/budgets")
def budgets_endpoint(
    caller: dict[str, Any] = Depends(require_api_key),
) -> dict[str, Any]:
    """Return per-app budgets and daily usage (all apps for admin, own app otherwise)."""
    scoped_app = None if caller.get("role") == "admin" else caller["app_id"]
    return get_budgets_overview(app_id=scoped_app)


@app.put("/budgets/{app_id}")
def update_budget_endpoint(
    app_id: str,
    body: BudgetUpdateRequest,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    """Create or update rate limit and daily token/cost budget for an app_id (admin only)."""
    normalized = normalize_app_id(app_id)
    updated = upsert_app_budget(
        normalized,
        requests_per_minute=body.requests_per_minute,
        daily_token_budget=body.daily_token_budget,
        daily_cost_budget_usd=body.daily_cost_budget_usd,
    )
    return {"status": "ok", "budget": updated}


@app.post("/keys", status_code=status.HTTP_201_CREATED)
def create_key_endpoint(
    body: KeyCreateRequest,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    """Issue a new app or admin API key (admin only; plaintext returned once)."""
    plaintext, meta = issue_api_key(body.app_id, role=body.role)
    return {"status": "ok", "api_key": plaintext, "key": meta}


@app.get("/keys")
def list_keys_endpoint(
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    """List API key metadata without hashes or plaintext (admin only)."""
    return {"keys": list_api_keys()}


@app.delete("/keys/{key_id}")
def revoke_key_endpoint(
    key_id: int,
    _: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    """Revoke an API key by ID (admin only)."""
    revoked = revoke_api_key(key_id)
    if not revoked:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Active API key id={key_id} not found.",
        )
    return {"status": "ok", "revoked_id": key_id}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics_endpoint(
    _: dict[str, Any] = Depends(require_admin),
) -> PlainTextResponse:
    """Expose live telemetry in Prometheus text exposition format (admin only)."""
    return PlainTextResponse(
        content=format_prometheus_metrics(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.post("/chat")
def chat_proxy(
    body: ChatRequest,
    background_tasks: BackgroundTasks,
    caller: dict[str, Any] = Depends(require_api_key),
) -> JSONResponse:
    """Proxy a prompt through auth, atomic budgets, guardrails, and fallback routing."""
    # Strict caller identity: derived strictly from verified API key (ignores X-App-Id)
    app_id = normalize_app_id(caller["app_id"])
    if not body.enable_guardrails and caller.get("role") != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin role required to disable guardrails.",
        )

    requested_model = body.model.strip()
    prompt = body.prompt
    timestamp = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()

    # 1. Per-app RPM + atomic two-phase budget reservation
    limit_check = reserve_budget(
        app_id,
        prompt=prompt,
        model=requested_model,
        max_output_tokens=body.max_tokens,
    )
    if not limit_check["allowed"]:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        retry_after = int(limit_check["retry_after_seconds"])
        error_message = str(limit_check["error"])
        record = {
            "timestamp": timestamp,
            "app_id": app_id,
            "model": requested_model,
            "requested_model": requested_model,
            "prompt": prompt,
            "response": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_ms": latency_ms,
            "estimated_cost_usd": 0.0,
            "status": "rate_limited",
            "error_message": error_message,
            "fallback_used": False,
            "guardrail_category": None,
            "attempts_count": 0,
            "store_prompt": body.store_prompt,
        }
        background_tasks.add_task(insert_log, record)
        record_chat_span(
            {
                "app_id": app_id,
                "requested_model": requested_model,
                "served_model": requested_model,
                "status": "rate_limited",
                "fallback_used": False,
                "total_tokens": 0,
                "latency_ms": latency_ms,
            }
        )
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": str(retry_after)},
            content={
                "reply": None,
                "app_id": app_id,
                "model": requested_model,
                "requested_model": requested_model,
                "served_model": requested_model,
                "fallback_used": False,
                "attempts_count": 0,
                "attempts": [],
                "latency_ms": latency_ms,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "status": "rate_limited",
                "limit_type": limit_check["limit_type"],
                "retry_after_seconds": retry_after,
                "error": error_message,
                "timestamp": timestamp,
            },
        )

    reservation = limit_check.get("reservation")
    effective_max_output_tokens = limit_check.get("max_output_tokens")
    actual_tokens = 0
    actual_cost_usd = 0.0

    try:
        # 2. Pre-flight guardrail scan: block malicious prompts before calling upstream
        if body.enable_guardrails:
            guard = scan_prompt(prompt)
            if guard["blocked"]:
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                error_message = f"[{guard['category']}] {guard['reason']}"
                record = {
                    "timestamp": timestamp,
                    "app_id": app_id,
                    "model": requested_model,
                    "requested_model": requested_model,
                    "prompt": prompt,
                    "response": None,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "latency_ms": latency_ms,
                    "estimated_cost_usd": 0.0,
                    "status": "blocked",
                    "error_message": error_message,
                    "fallback_used": False,
                    "guardrail_category": guard["category"],
                    "attempts_count": 0,
                    "store_prompt": body.store_prompt,
                }
                background_tasks.add_task(insert_log, record)
                return JSONResponse(
                    status_code=400,
                    content={
                        "reply": None,
                        "app_id": app_id,
                        "model": requested_model,
                        "requested_model": requested_model,
                        "served_model": requested_model,
                        "fallback_used": False,
                        "attempts_count": 0,
                        "attempts": [],
                        "latency_ms": latency_ms,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "estimated_cost_usd": 0.0,
                        "status": "blocked",
                        "error": error_message,
                        "guardrail": guard,
                        "timestamp": timestamp,
                    },
                )

        routed = execute_with_fallback(
            requested_model,
            lambda candidate: generate_completion(
                candidate,
                prompt,
                timeout=REQUEST_TIMEOUT_SECONDS,
                max_output_tokens=effective_max_output_tokens,
            ),
            enable_fallback=body.enable_fallback,
        )
        served_model = routed["served_model"]
        fallback_used = bool(routed["fallback_used"])
        attempts_count = int(routed["attempts_count"])
        attempts = routed["attempts"]
        total_latency_ms = round((time.perf_counter() - start) * 1000, 2)
        outcome = routed["result"]

        if routed["ok"]:
            actual_tokens = int(outcome["total_tokens"])
            actual_cost_usd = float(outcome["estimated_cost_usd"])
            record = {
                "timestamp": timestamp,
                "app_id": app_id,
                "model": served_model,
                "requested_model": requested_model,
                "prompt": prompt,
                "response": outcome["reply"],
                "prompt_tokens": outcome["prompt_tokens"],
                "completion_tokens": outcome["completion_tokens"],
                "total_tokens": actual_tokens,
                "latency_ms": total_latency_ms,
                "estimated_cost_usd": actual_cost_usd,
                "status": "success",
                "error_message": None,
                "fallback_used": fallback_used,
                "guardrail_category": None,
                "attempts_count": attempts_count,
                "store_prompt": body.store_prompt,
            }
            background_tasks.add_task(insert_log, record)
            record_chat_span(
                {
                    "app_id": app_id,
                    "requested_model": requested_model,
                    "served_model": served_model,
                    "status": "success",
                    "fallback_used": fallback_used,
                    "total_tokens": actual_tokens,
                    "latency_ms": total_latency_ms,
                }
            )
            return JSONResponse(
                status_code=200,
                content={
                    "reply": outcome["reply"],
                    "app_id": app_id,
                    "model": served_model,
                    "requested_model": requested_model,
                    "served_model": served_model,
                    "fallback_used": fallback_used,
                    "attempts_count": attempts_count,
                    "attempts": attempts,
                    "latency_ms": total_latency_ms,
                    "prompt_tokens": outcome["prompt_tokens"],
                    "completion_tokens": outcome["completion_tokens"],
                    "total_tokens": actual_tokens,
                    "estimated_cost_usd": actual_cost_usd,
                    "status": "success",
                    "timestamp": timestamp,
                },
            )

        error_message = outcome.get("error") or "All routed models failed."
        record = {
            "timestamp": timestamp,
            "app_id": app_id,
            "model": served_model,
            "requested_model": requested_model,
            "prompt": prompt,
            "response": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_ms": total_latency_ms,
            "estimated_cost_usd": 0.0,
            "status": "error",
            "error_message": error_message,
            "fallback_used": fallback_used,
            "guardrail_category": None,
            "attempts_count": attempts_count,
            "store_prompt": body.store_prompt,
        }
        background_tasks.add_task(insert_log, record)
        return JSONResponse(
            status_code=502,
            content={
                "reply": None,
                "app_id": app_id,
                "model": served_model,
                "requested_model": requested_model,
                "served_model": served_model,
                "fallback_used": fallback_used,
                "attempts_count": attempts_count,
                "attempts": attempts,
                "latency_ms": total_latency_ms,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "status": "error",
                "error": error_message,
                "timestamp": timestamp,
            },
        )
    finally:
        reconcile_budget(
            reservation,
            actual_tokens=actual_tokens,
            actual_cost_usd=actual_cost_usd,
        )


@app.get("/stats")
def stats_endpoint(
    recent_limit: int = Query(default=30, ge=1, le=200),
    caller: dict[str, Any] = Depends(require_api_key),
) -> dict[str, Any]:
    """Return aggregated KPI metrics (all apps for admin, own app otherwise)."""
    scoped_app = None if caller.get("role") == "admin" else caller["app_id"]
    return get_stats(recent_limit=recent_limit, app_id=scoped_app)


@app.get("/logs")
def logs_endpoint(
    limit: int = Query(default=25, ge=1, le=500),
    app_id: str | None = Query(default=None),
    caller: dict[str, Any] = Depends(require_api_key),
) -> dict[str, Any]:
    """Return recent call records newest-first (strictly tenant-scoped for app keys)."""
    if caller.get("role") == "admin":
        scoped_app = normalize_app_id(app_id) if app_id else None
    else:
        scoped_app = caller["app_id"]
    return {"logs": get_logs(limit=limit, app_id=scoped_app)}


@app.delete("/logs")
def reset_logs_endpoint(_: dict[str, Any] = Depends(require_admin)) -> dict[str, Any]:
    """Clear all recorded call logs without touching usage_ledger or schema (admin only)."""
    deleted = clear_logs()
    return {"status": "ok", "deleted": deleted}
