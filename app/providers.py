"""Multi-provider inference adapters for HelperLLM (v3 Phase 2).

Checkpoint 1: unified `generate_completion(target, prompt, timeout)` interface
supporting:
  - Local Ollama (`ollama:<model>` or bare `<model>`)
  - Optional OpenAI-compatible cloud API (`cloud:<model>`, active when
    `CLOUD_API_KEY` and `CLOUD_BASE_URL` are configured)
"""

from __future__ import annotations

import os
import time
from typing import Any

import requests

from app.pricing import calculate_cost
from app.routing import is_retryable_status

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
CLOUD_BASE_URL = os.getenv("CLOUD_BASE_URL", "https://api.openai.com/v1").rstrip("/")
CLOUD_API_KEY = os.getenv("CLOUD_API_KEY", "").strip()


def parse_model_target(target: str) -> tuple[str, str]:
    """Split 'provider:model' into (provider, model).

    Bare model names like 'qwen2.5:1.5b' default to ('ollama', 'qwen2.5:1.5b').
    Explicit prefixes: 'cloud:<model>' or 'ollama:<model>'.
    """
    cleaned = (target or "").strip()
    lowered = cleaned.lower()
    if lowered.startswith("cloud:"):
        return "cloud", cleaned.split(":", 1)[1].strip()
    if lowered.startswith("ollama:"):
        return "ollama", cleaned.split(":", 1)[1].strip()
    return "ollama", cleaned


def call_ollama(
    model: str,
    prompt: str,
    timeout: int = 45,
    max_output_tokens: int | None = None,
) -> dict[str, Any]:
    """Send a single /api/generate request to local Ollama."""
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    if "qwen3" in model.lower():
        payload["think"] = False
    if max_output_tokens is not None:
        payload["options"] = {"num_predict": int(max_output_tokens)}

    start = time.perf_counter()
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=timeout,
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        if resp.status_code != 200:
            try:
                err_detail = resp.json().get("error") or resp.text
            except ValueError:
                err_detail = resp.text
            return {
                "ok": False,
                "provider": "ollama",
                "retryable": is_retryable_status(resp.status_code),
                "error": f"Ollama HTTP {resp.status_code}: {err_detail}",
                "latency_ms": latency_ms,
            }

        data = resp.json()
        reply = data.get("response", "")
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        total_tokens = prompt_tokens + completion_tokens
        return {
            "ok": True,
            "provider": "ollama",
            "reply": reply,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "estimated_cost_usd": calculate_cost(model, prompt_tokens, completion_tokens),
            "latency_ms": latency_ms,
            "error": None,
        }
    except requests.RequestException as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "ok": False,
            "provider": "ollama",
            "retryable": True,
            "error": f"Ollama connection error: {exc}",
            "latency_ms": latency_ms,
        }


def call_cloud_openai(
    model: str,
    prompt: str,
    timeout: int = 45,
    max_output_tokens: int | None = None,
) -> dict[str, Any]:
    """Send a chat completion to an OpenAI-compatible cloud endpoint."""
    api_key = os.getenv("CLOUD_API_KEY", CLOUD_API_KEY).strip()
    base_url = os.getenv("CLOUD_BASE_URL", CLOUD_BASE_URL).rstrip("/")

    if not api_key:
        return {
            "ok": False,
            "provider": "cloud",
            "retryable": True,
            "error": "Cloud API unavailable: CLOUD_API_KEY is not configured.",
            "latency_ms": 0.0,
        }

    cloud_body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    if max_output_tokens is not None:
        cloud_body["max_tokens"] = int(max_output_tokens)

    start = time.perf_counter()
    try:
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=cloud_body,
            timeout=timeout,
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        if resp.status_code != 200:
            try:
                err_obj = resp.json().get("error")
                err_detail = err_obj.get("message") if isinstance(err_obj, dict) else (err_obj or resp.text)
            except ValueError:
                err_detail = resp.text
            return {
                "ok": False,
                "provider": "cloud",
                "retryable": is_retryable_status(resp.status_code),
                "error": f"Cloud HTTP {resp.status_code}: {err_detail}",
                "latency_ms": latency_ms,
            }

        data = resp.json()
        choices = data.get("choices") or []
        reply = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            reply = msg.get("content") or ""

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        return {
            "ok": True,
            "provider": "cloud",
            "reply": reply,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "estimated_cost_usd": calculate_cost(f"cloud:{model}", prompt_tokens, completion_tokens),
            "latency_ms": latency_ms,
            "error": None,
        }
    except requests.RequestException as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "ok": False,
            "provider": "cloud",
            "retryable": True,
            "error": f"Cloud connection error: {exc}",
            "latency_ms": latency_ms,
        }


def generate_completion(
    target: str,
    prompt: str,
    timeout: int = 45,
    max_output_tokens: int | None = None,
) -> dict[str, Any]:
    """Dispatch a single completion call to the right provider adapter."""
    provider, model = parse_model_target(target)
    if provider == "cloud":
        return call_cloud_openai(
            model, prompt, timeout=timeout, max_output_tokens=max_output_tokens
        )
    return call_ollama(
        model, prompt, timeout=timeout, max_output_tokens=max_output_tokens
    )
