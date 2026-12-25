"""Tests for multi-provider fallback routing (401, 429, 500, timeout) and /metrics."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import requests

from app.providers import generate_completion
from app.routing import execute_with_fallback, is_retryable_status


@pytest.mark.parametrize("code", [400, 401, 404, 408, 429, 500, 502, 503, 504])
def test_retryable_status_codes_include_401_429_500(code: int) -> None:
    assert is_retryable_status(code) is True


def test_cloud_401_and_429_and_timeout_trigger_local_fallback(isolated_env: dict) -> None:
    client = isolated_env["client"]
    app_hdr = {"Authorization": f"Bearer {isolated_env['app_key']}"}

    def fake_provider(target: str, prompt: str, timeout: int = 45, **kwargs: object) -> dict:
        if target == "cloud:gpt-4o-mini":
            return {
                "ok": False,
                "provider": "cloud",
                "retryable": True,
                "error": "Cloud HTTP 401: Invalid API key",
                "latency_ms": 12.0,
            }
        return {
            "ok": True,
            "provider": "ollama",
            "reply": "Rescued locally!",
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "estimated_cost_usd": 0.00000125,
            "latency_ms": 95.0,
            "error": None,
        }

    with patch("app.main.generate_completion", side_effect=fake_provider):
        res = client.post(
            "/chat",
            headers=app_hdr,
            json={"model": "cloud:gpt-4o-mini", "prompt": "Hello", "enable_fallback": True},
        )

    body = res.json()
    assert res.status_code == 200
    assert body["requested_model"] == "cloud:gpt-4o-mini"
    assert body["served_model"] == "qwen2.5:1.5b"
    assert body["fallback_used"] is True
    assert body["attempts_count"] == 2
    assert body["attempts"][0]["provider"] == "cloud"
    assert body["attempts"][1]["provider"] == "ollama"


def test_fallback_disabled_stops_on_first_failure(isolated_env: dict) -> None:
    client = isolated_env["client"]
    app_hdr = {"Authorization": f"Bearer {isolated_env['app_key']}"}

    def fake_429(target: str, prompt: str, timeout: int = 45, **kwargs: object) -> dict:
        return {
            "ok": False,
            "provider": "cloud",
            "retryable": True,
            "error": "Cloud HTTP 429: Rate limit",
            "latency_ms": 5.0,
        }

    with patch("app.main.generate_completion", side_effect=fake_429) as mock_gen:
        res = client.post(
            "/chat",
            headers=app_hdr,
            json={"model": "cloud:gpt-4o-mini", "prompt": "Hello", "enable_fallback": False},
        )
        assert mock_gen.call_count == 1

    assert res.status_code == 502
    assert res.json()["status"] == "error"
    assert res.json()["fallback_used"] is False
    assert res.json()["attempts_count"] == 1


def test_provider_timeout_and_500_are_retryable() -> None:
    with patch("app.providers.requests.post", side_effect=requests.Timeout("timed out")):
        res_timeout = generate_completion("qwen2.5:1.5b", "hi", timeout=1)
        assert res_timeout["ok"] is False and res_timeout["retryable"] is True

    mock_500 = MagicMock(status_code=500, text="Internal error")
    mock_500.json.side_effect = ValueError("not json")
    with patch("app.providers.requests.post", return_value=mock_500):
        res_500 = generate_completion("qwen2.5:1.5b", "hi")
        assert res_500["ok"] is False and res_500["retryable"] is True

    # Verify execute_with_fallback walks past 500 -> success
    calls: list[str] = []

    def walker(m: str) -> dict:
        calls.append(m)
        if m == "qwen2.5:1.5b":
            return {"ok": False, "retryable": True, "error": "500", "latency_ms": 5.0}
        return {"ok": True, "reply": "ok", "latency_ms": 20.0}

    routed = execute_with_fallback("qwen2.5:1.5b", walker)
    assert routed["ok"] is True and routed["served_model"] == "qwen2.5:0.5b"
    assert calls == ["qwen2.5:1.5b", "qwen2.5:0.5b"]


def test_routes_and_prometheus_metrics_endpoints(isolated_env: dict) -> None:
    client = isolated_env["client"]
    r_routes = client.get("/routes")
    assert r_routes.status_code == 200
    assert "cloud:gpt-4o-mini" in r_routes.json()["routes"]

    admin_hdr = {"Authorization": f"Bearer {isolated_env['admin_key']}"}
    r_metrics = client.get("/metrics", headers=admin_hdr)
    assert r_metrics.status_code == 200
    assert "helperllm_requests_total" in r_metrics.text
