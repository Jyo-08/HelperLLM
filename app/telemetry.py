"""Zero-dependency Prometheus metrics exporter & optional lazy OpenTelemetry hook (v3 Phase 3)."""

from __future__ import annotations

import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from app.db import _connect, get_stats

_OTEL_TRACER: Any = None
_OTEL_INIT_ATTEMPTED = False


def _escape_label(value: Any) -> str:
    """Escape a Prometheus label value per the text exposition format."""
    text = str(value if value is not None else "")
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def format_prometheus_metrics(db_path: Path | None = None) -> str:
    """Render live SQLite telemetry as Prometheus 0.0.4 plain-text metrics."""
    stats = get_stats(db_path=db_path)

    with _connect(db_path) as conn:
        req_rows = conn.execute(
            """
            SELECT model, status, app_id, COUNT(*) AS cnt
            FROM llm_logs
            GROUP BY model, status, app_id
            ORDER BY model, status, app_id
            """
        ).fetchall()

        tok_cost_rows = conn.execute(
            """
            SELECT
                model,
                COALESCE(SUM(prompt_tokens), 0) AS prompt_tok,
                COALESCE(SUM(completion_tokens), 0) AS completion_tok,
                COALESCE(SUM(estimated_cost_usd), 0.0) AS cost_usd
            FROM llm_logs
            GROUP BY model
            ORDER BY model
            """
        ).fetchall()

        fb_rows = conn.execute(
            """
            SELECT COALESCE(requested_model, model) AS from_model, model AS to_model, COUNT(*) AS cnt
            FROM llm_logs
            WHERE fallback_used = 1
            GROUP BY from_model, to_model
            ORDER BY from_model, to_model
            """
        ).fetchall()

        blocked_rows = conn.execute(
            """
            SELECT COALESCE(guardrail_category, 'unknown') AS category, COUNT(*) AS cnt
            FROM llm_logs
            WHERE status = 'blocked'
            GROUP BY category
            ORDER BY category
            """
        ).fetchall()

        rl_rows = conn.execute(
            """
            SELECT app_id, COUNT(*) AS cnt
            FROM llm_logs
            WHERE status = 'rate_limited'
            GROUP BY app_id
            ORDER BY app_id
            """
        ).fetchall()

    lines: list[str] = [
        "# HELP helperllm_requests_total Total LLM proxy requests handled.",
        "# TYPE helperllm_requests_total counter",
    ]
    for r in req_rows:
        lines.append(
            f'helperllm_requests_total{{model="{_escape_label(r["model"])}",'
            f'status="{_escape_label(r["status"])}",'
            f'app_id="{_escape_label(r["app_id"])}"}} {int(r["cnt"])}'
        )

    lines.extend([
        "# HELP helperllm_tokens_total Total tokens processed by model and direction.",
        "# TYPE helperllm_tokens_total counter",
    ])
    for r in tok_cost_rows:
        m = _escape_label(r["model"])
        lines.append(f'helperllm_tokens_total{{model="{m}",direction="prompt"}} {int(r["prompt_tok"])}')
        lines.append(f'helperllm_tokens_total{{model="{m}",direction="completion"}} {int(r["completion_tok"])}')

    lines.extend([
        "# HELP helperllm_cost_usd_total Cumulative estimated USD cost by model.",
        "# TYPE helperllm_cost_usd_total counter",
    ])
    for r in tok_cost_rows:
        m = _escape_label(r["model"])
        lines.append(f'helperllm_cost_usd_total{{model="{m}"}} {float(r["cost_usd"]):.8f}')

    lines.extend([
        "# HELP helperllm_latency_ms_avg Average request latency in milliseconds.",
        "# TYPE helperllm_latency_ms_avg gauge",
        f'helperllm_latency_ms_avg {float(stats["avg_latency_ms"]):.2f}',
        "# HELP helperllm_latency_ms_p95 95th percentile request latency in milliseconds.",
        "# TYPE helperllm_latency_ms_p95 gauge",
        f'helperllm_latency_ms_p95 {float(stats["p95_latency_ms"]):.2f}',
    ])

    lines.extend([
        "# HELP helperllm_fallbacks_total Total requests rescued or routed via fallback.",
        "# TYPE helperllm_fallbacks_total counter",
    ])
    for r in fb_rows:
        lines.append(
            f'helperllm_fallbacks_total{{from_model="{_escape_label(r["from_model"])}",'
            f'to_model="{_escape_label(r["to_model"])}"}} {int(r["cnt"])}'
        )

    lines.extend([
        "# HELP helperllm_blocked_total Total malicious prompts blocked by pre-flight guardrails.",
        "# TYPE helperllm_blocked_total counter",
    ])
    for r in blocked_rows:
        lines.append(
            f'helperllm_blocked_total{{category="{_escape_label(r["category"])}"}} {int(r["cnt"])}'
        )

    lines.extend([
        "# HELP helperllm_rate_limited_total Total requests rejected with HTTP 429.",
        "# TYPE helperllm_rate_limited_total counter",
    ])
    for r in rl_rows:
        lines.append(
            f'helperllm_rate_limited_total{{app_id="{_escape_label(r["app_id"])}"}} {int(r["cnt"])}'
        )

    return "\n".join(lines) + "\n"


def _get_lazy_tracer() -> Any:
    """Lazily initialize an OpenTelemetry tracer only when OTEL_EXPORTER_OTLP_ENDPOINT is set."""
    global _OTEL_TRACER, _OTEL_INIT_ATTEMPTED
    if _OTEL_INIT_ATTEMPTED:
        return _OTEL_TRACER

    _OTEL_INIT_ATTEMPTED = True
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    if not endpoint:
        return None

    try:
        from opentelemetry import trace  # type: ignore[import-not-found]
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # type: ignore[import-not-found]
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.resources import Resource  # type: ignore[import-not-found]
        from opentelemetry.sdk.trace import TracerProvider  # type: ignore[import-not-found]
        from opentelemetry.sdk.trace.export import (  # type: ignore[import-not-found]
            BatchSpanProcessor,
        )

        provider = TracerProvider(resource=Resource.create({"service.name": "helperllm"}))
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        trace.set_tracer_provider(provider)
        _OTEL_TRACER = trace.get_tracer("helperllm")
    except Exception:
        _OTEL_TRACER = None

    return _OTEL_TRACER


def record_chat_span(attributes: dict[str, Any]) -> None:
    """Emit an OpenTelemetry span if OTLP export is enabled and installed; otherwise no-op."""
    tracer = _get_lazy_tracer()
    if tracer is None:
        return

    cm = tracer.start_as_current_span("helperllm.chat") if hasattr(tracer, "start_as_current_span") else nullcontext()
    with cm as span:
        if span is not None and hasattr(span, "set_attribute"):
            for key, value in attributes.items():
                if value is not None:
                    span.set_attribute(f"helperllm.{key}", value)
