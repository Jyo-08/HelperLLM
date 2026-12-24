"""Smart fallback routing for HelperLLM (v2 / v3 gateway foundation).

Initial milestone: configurable local model failover chains, retryable error
classification, and a clean execution helper that tries [primary, *fallbacks]
until one model succeeds or all attempts are exhausted.
"""

from __future__ import annotations

import time
from typing import Any, Callable

# Ordered failover chains tailored to the lightweight models installed locally
DEFAULT_FALLBACK_CHAINS: dict[str, list[str]] = {
    "cloud:gpt-4o-mini": ["qwen2.5:1.5b", "qwen2.5:0.5b"],
    "cloud:gpt-4o": ["qwen2.5:1.5b", "qwen2.5:0.5b"],
    "qwen2.5:1.5b": ["qwen2.5:0.5b", "llama3.2:1b"],
    "qwen2.5:0.5b": ["qwen2.5:1.5b", "llama3.2:1b"],
    "llama3.2:1b": ["qwen2.5:1.5b", "qwen2.5:0.5b"],
    # Embedding-only model fails /api/generate -> cleanly demonstrates failover
    "nomic-embed-text:latest": ["qwen2.5:1.5b", "qwen2.5:0.5b"],
    # Heavy 4B model falls back to fast local models on timeout / failure
    "qwen3.5:4b": ["qwen2.5:1.5b", "qwen2.5:0.5b"],
    "default": ["qwen2.5:1.5b", "qwen2.5:0.5b"],
}

# HTTP statuses that warrant trying the next model in the fallback chain (includes 401 for bad cloud keys)
RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({400, 401, 404, 408, 429, 500, 502, 503, 504})


def get_fallback_chain(requested_model: str, enable_fallback: bool = True) -> list[str]:
    """Return the deduplicated ordered list of models to attempt."""
    primary = (requested_model or "").strip()
    if not enable_fallback:
        return [primary] if primary else []

    raw_chain = DEFAULT_FALLBACK_CHAINS.get(primary) or DEFAULT_FALLBACK_CHAINS["default"]
    chain: list[str] = []
    for candidate in [primary, *raw_chain]:
        if candidate and candidate not in chain:
            chain.append(candidate)
    return chain


def get_all_routes() -> dict[str, list[str]]:
    """Return a copy of configured fallback chains for inspection endpoints."""
    return {model: list(targets) for model, targets in DEFAULT_FALLBACK_CHAINS.items()}


def is_retryable_status(status_code: int) -> bool:
    """Return True if an upstream HTTP status code should trigger failover."""
    return status_code in RETRYABLE_HTTP_STATUSES


def execute_with_fallback(
    requested_model: str,
    attempt_fn: Callable[[str], dict[str, Any]],
    *,
    enable_fallback: bool = True,
) -> dict[str, Any]:
    """Execute attempt_fn down the fallback chain until success or exhaustion.

    attempt_fn(model) must return a dict containing at least:
      - ok (bool)
      - retryable (bool, optional — defaults to True on failure)
      - error (str | None, optional)
      - latency_ms (float, optional)
    """
    chain = get_fallback_chain(requested_model, enable_fallback=enable_fallback)
    attempts: list[dict[str, Any]] = []
    overall_start = time.perf_counter()
    last_result: dict[str, Any] = {"ok": False, "error": "No models configured in routing chain."}

    for index, model in enumerate(chain):
        result = attempt_fn(model)
        last_result = result
        attempts.append(
            {
                "model": model,
                "provider": result.get("provider", "ollama"),
                "status": "success" if result.get("ok") else "error",
                "latency_ms": result.get("latency_ms", 0.0),
                "error": result.get("error"),
            }
        )

        if result.get("ok"):
            return {
                "ok": True,
                "requested_model": requested_model,
                "served_model": model,
                "fallback_used": index > 0,
                "attempts_count": len(attempts),
                "attempts": attempts,
                "total_latency_ms": round((time.perf_counter() - overall_start) * 1000, 2),
                "result": result,
            }

        if not result.get("retryable", True):
            break

    return {
        "ok": False,
        "requested_model": requested_model,
        "served_model": attempts[-1]["model"] if attempts else requested_model,
        "fallback_used": len(attempts) > 1,
        "attempts_count": len(attempts),
        "attempts": attempts,
        "total_latency_ms": round((time.perf_counter() - overall_start) * 1000, 2),
        "result": last_result,
    }
