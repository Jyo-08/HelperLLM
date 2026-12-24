"""FastAPI middleware proxy and telemetry API for local Ollama models."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from fastapi import BackgroundTasks, FastAPI, Header, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from app.db import clear_logs, get_logs, get_stats, init_db, insert_log, upsert_app_budget
from app.guardrails import get_rule_categories, scan_prompt
from app.limiter import check_and_consume, get_budgets_overview, normalize_app_id
from app.pricing import calculate_cost
from app.routing import execute_with_fallback, get_all_routes, is_retryable_status

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_FILE = STATIC_DIR / "index.html"
REQUEST_TIMEOUT_SECONDS = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "45"))


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Unified LLM Cost & Latency Dashboard",
    description="Lightweight FastAPI proxy logging Ollama latency, tokens, and estimated USD cost to SQLite.",
    version="0.1.0",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Prompt text to send to Ollama.")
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


class BudgetUpdateRequest(BaseModel):
    requests_per_minute: int = Field(..., ge=1, le=10000)
    daily_token_budget: int = Field(..., ge=1, le=100_000_000)
    daily_cost_budget_usd: float = Field(..., gt=0.0, le=10000.0)


@app.get("/", response_model=None)
def serve_ui() -> FileResponse | HTMLResponse:
    """Serve the unified split-screen Prompt Tester + Live Dashboard UI."""
    if INDEX_FILE.is_file():
        return FileResponse(INDEX_FILE)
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
def budgets_endpoint() -> dict[str, Any]:
    """Return default and configured per-app rate limits and daily usage."""
    return get_budgets_overview()


@app.put("/budgets/{app_id}")
def update_budget_endpoint(app_id: str, body: BudgetUpdateRequest) -> dict[str, Any]:
    """Create or update rate limit and daily token/cost budget for an app_id."""
    normalized = normalize_app_id(app_id)
    updated = upsert_app_budget(
        normalized,
        requests_per_minute=body.requests_per_minute,
        daily_token_budget=body.daily_token_budget,
        daily_cost_budget_usd=body.daily_cost_budget_usd,
    )
    return {"status": "ok", "budget": updated}


def _call_ollama_once(model: str, prompt: str) -> dict[str, Any]:
    """Send a single generate request to Ollama and normalize the outcome."""
    ollama_payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    # Disable hidden reasoning chains on Qwen3 thinking models to reduce latency.
    if "qwen3" in model.lower():
        ollama_payload["think"] = False

    attempt_start = time.perf_counter()
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json=ollama_payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        latency_ms = round((time.perf_counter() - attempt_start) * 1000, 2)

        if resp.status_code != 200:
            try:
                err_detail = resp.json().get("error") or resp.text
            except ValueError:
                err_detail = resp.text
            return {
                "ok": False,
                "retryable": is_retryable_status(resp.status_code),
                "error": f"Ollama HTTP {resp.status_code}: {err_detail}",
                "latency_ms": latency_ms,
            }

        data = resp.json()
        reply = data.get("response", "")
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        total_tokens = prompt_tokens + completion_tokens
        estimated_cost_usd = calculate_cost(model, prompt_tokens, completion_tokens)
        return {
            "ok": True,
            "reply": reply,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "estimated_cost_usd": estimated_cost_usd,
            "latency_ms": latency_ms,
            "error": None,
        }
    except requests.RequestException as exc:
        latency_ms = round((time.perf_counter() - attempt_start) * 1000, 2)
        return {
            "ok": False,
            "retryable": True,
            "error": f"Ollama connection error: {exc}",
            "latency_ms": latency_ms,
        }


@app.post("/chat")
def chat_proxy(
    body: ChatRequest,
    background_tasks: BackgroundTasks,
    x_app_id: str | None = Header(default=None, alias="X-App-Id"),
) -> JSONResponse:
    """Proxy a prompt through rate limits, guardrails, and fallback routing, then log async."""
    app_id = normalize_app_id(x_app_id)
    requested_model = body.model.strip()
    prompt = body.prompt
    timestamp = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()

    # 1. Per-app rate limit & daily token/cost budget check
    limit_check = check_and_consume(app_id)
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
        }
        background_tasks.add_task(insert_log, record)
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

    # 2. Pre-flight guardrail scan: block malicious prompts before calling Ollama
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
        lambda candidate: _call_ollama_once(candidate, prompt),
        enable_fallback=body.enable_fallback,
    )
    served_model = routed["served_model"]
    fallback_used = bool(routed["fallback_used"])
    attempts_count = int(routed["attempts_count"])
    attempts = routed["attempts"]
    total_latency_ms = round((time.perf_counter() - start) * 1000, 2)
    outcome = routed["result"]

    if routed["ok"]:
        record = {
            "timestamp": timestamp,
            "app_id": app_id,
            "model": served_model,
            "requested_model": requested_model,
            "prompt": prompt,
            "response": outcome["reply"],
            "prompt_tokens": outcome["prompt_tokens"],
            "completion_tokens": outcome["completion_tokens"],
            "total_tokens": outcome["total_tokens"],
            "latency_ms": total_latency_ms,
            "estimated_cost_usd": outcome["estimated_cost_usd"],
            "status": "success",
            "error_message": None,
            "fallback_used": fallback_used,
            "guardrail_category": None,
            "attempts_count": attempts_count,
        }
        background_tasks.add_task(insert_log, record)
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
                "total_tokens": outcome["total_tokens"],
                "estimated_cost_usd": outcome["estimated_cost_usd"],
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
    }
    background_tasks.add_task(insert_log, record)
    return JSONResponse(
        status_code=502,
        content={
            "reply": None,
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


@app.get("/stats")
def stats_endpoint(
    recent_limit: int = Query(default=30, ge=1, le=200),
) -> dict[str, Any]:
    """Return aggregated KPI metrics, per-model breakdown, and recent latency series."""
    return get_stats(recent_limit=recent_limit)


@app.get("/logs")
def logs_endpoint(
    limit: int = Query(default=25, ge=1, le=500),
) -> dict[str, Any]:
    """Return recent raw call records sorted newest-first."""
    return {"logs": get_logs(limit=limit)}


@app.delete("/logs")
def reset_logs_endpoint() -> dict[str, Any]:
    """Clear all recorded call logs without touching the schema or app state."""
    deleted = clear_logs()
    return {"status": "ok", "deleted": deleted}
