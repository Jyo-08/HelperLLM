# HelperLLM — Unified LLM Cost, Latency & Gateway Dashboard

A lightweight **FastAPI** middleware proxy that sits between a single-page split-screen web UI (or any external app) and local **Ollama** (or optional OpenAI-compatible cloud) models. Every prompt runs through **per-app rate limits & token budgets**, **pre-flight guardrails**, and **multi-provider smart fallback routing**, while logging exact latency, token usage, estimated USD cost, and status asynchronously into **SQLite** (`llm_logs.db`) using FastAPI `BackgroundTasks` — with zero Docker containers, zero Redis, and zero frontend build steps.

## Features

### v1 — Core Proxy & Observability
- **Unified Split-Screen UI:** Built-in **Prompt Tester** (left) + **Live Observability Dashboard** (right) served directly by FastAPI at `/` with an editorial warm paper & frosted vellum-glass aesthetic.
- **Dynamic Model Dropdown:** Populates from locally installed Ollama models (`GET /models`) plus `cloud:gpt-4o-mini` failover testing, with live online/offline indicator.
- **Asynchronous Telemetry Logging:** Exact `time.perf_counter()` latency (`latency_ms`), `prompt_eval_count` / `eval_count` tokens, estimated USD cost, and error details written via `BackgroundTasks` into SQLite (WAL mode).
- **Live KPIs & Charts:**
  - Unified ledger strip: **Calls** (error rate %, blocked, throttled), **Tokens** (in/out split), **p95 Latency** (avg & rescued count), **Est. Cost (USD)**
  - Interactive **Chart.js** visualizations: status-colored *Latency* line chart (green `success`, amber `blocked`, terracotta `rate_limited`, red `error`) and *Usage by model* bar chart
  - Newest-first **Call history** table with right-aligned metrics and fallback indicators (`↳`)
- **One-Click DB Reset:** **Reset log** (`DELETE /logs`) clears test history and resets the autoincrement counter without touching the schema or app code.

### v2 — Pre-Flight Guardrails & Local Fallbacks
- **Deterministic Pre-Flight Guardrails (`app/guardrails.py`):**
  - Normalization pipeline: Unicode **NFKC**, zero-width / bidi / invisible character stripping, whitespace collapsing, and **Base64 / Base64URL payload decoding**.
  - 5 structured rule categories exposed via `GET /guardrails/rules`: `prompt_injection`, `system_prompt_extraction`, `jailbreak`, `obfuscated_payload`, and `sensitive_data_exfiltration`.
  - Blocked prompts **never reach upstream models**: returns HTTP `400`, `status: "blocked"`, **`0` tokens**, `$0.00` cost, and counts toward `error_rate` & `blocked_count`.
- **Smart Fallbacks & Gateway Routing (`app/routing.py`):**
  - Configurable failover chains (`GET /routes`) with automatic failover on timeouts, connection errors, and retryable HTTP statuses (`400`, `404`, `408`, `429`, `500`, `502`, `503`, `504`).

### v3 — Infra Add-On (8 GB Mac Friendly)
- **Zero-Redis Rate Limits & Daily Budgets (`app/limiter.py`):**
  - Per-app `X-App-Id` header support (defaults to `"default"`).
  - In-memory sliding-window RPM limiter + SQLite-persisted `app_budgets` table (`daily_token_budget`, `daily_cost_budget_usd`).
  - Returns **HTTP `429`** + `Retry-After` header and logs `status: "rate_limited"` (`0` tokens) when exceeded.
  - Live management via `GET /budgets` and `PUT /budgets/{app_id}`.
- **Multi-Provider Cloud → Local Failover (`app/providers.py`):**
  - Unified `generate_completion()` supporting local Ollama (`ollama:<model>` or bare `<model>`) and optional OpenAI-compatible cloud APIs (`cloud:<model>` when `CLOUD_API_KEY` + `CLOUD_BASE_URL` are set).
  - Automatically fails over from `cloud:*` to local `qwen2.5:1.5b` → `qwen2.5:0.5b` if the cloud key is missing, rate-limited, or unreachable.
- **Prometheus & Lazy OpenTelemetry (`app/telemetry.py`):**
  - Zero-dependency `GET /metrics` endpoint in Prometheus `0.0.4` text exposition format (`helperllm_requests_total`, `helperllm_tokens_total`, `helperllm_cost_usd_total`, `helperllm_latency_ms_avg`, `helperllm_latency_ms_p95`, `helperllm_fallbacks_total`, `helperllm_blocked_total`, `helperllm_rate_limited_total`).
  - Optional OpenTelemetry span hook that lazy-imports `opentelemetry` **only** when `OTEL_EXPORTER_OTLP_ENDPOINT` is configured.
- **Editorial UI Additions:** `App ID` input in Prompt Tester, `rate_limited` status styling, and a collapsible **Budgets & Metrics** drawer linking to `/metrics`.

## Project Structure

```text
llm-cost-latency-dashboard/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI proxy and REST endpoints
│   ├── db.py            # SQLite schema init (WAL), v2/v3 migrations, budgets, stats, logs
│   ├── limiter.py       # Zero-Redis sliding-window RPM + daily token/cost budget guard
│   ├── guardrails.py    # Normalization pipeline + 5 rule categories + scan_prompt()
│   ├── providers.py     # Unified Ollama & OpenAI-compatible cloud adapters
│   ├── routing.py       # Configurable fallback chains + execute_with_fallback()
│   ├── telemetry.py     # Prometheus GET /metrics exporter + lazy OTel span hook
│   ├── pricing.py       # Configurable multi-model USD-per-1M-token pricing map
│   └── static/
│       └── index.html   # Single-page editorial vellum-glass UI + Chart.js dashboard
├── llm_logs.db          # Auto-created SQLite telemetry DB (gitignored)
├── requirements.txt     # fastapi, uvicorn, requests
├── .gitignore
└── README.md
```

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Pull lightweight local Ollama models (recommended for 8 GB RAM Macs)
ollama pull qwen2.5:1.5b       # Default · fast & accurate (~986 MB)
ollama pull qwen2.5:0.5b       # Ultra-fast (~397 MB)
ollama pull llama3.2:1b        # Meta model for comparisons (~1.3 GB)
ollama pull nomic-embed-text   # Optional: embedding model to test live fallback (~274 MB)

# Start the server
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open:
- **Dashboard UI:** http://127.0.0.1:8000
- **Interactive API Docs:** http://127.0.0.1:8000/docs
- **Prometheus Metrics:** http://127.0.0.1:8000/metrics

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the unified split-screen Prompt Tester + Live Dashboard UI |
| `GET` | `/models` | Queries Ollama `/api/tags` to return installed models and online status |
| `POST` | `/chat` | Accepts optional `X-App-Id` header + `{ prompt, model, enable_guardrails, enable_fallback }` — enforces budgets/RPM, guardrails, and fallback routing |
| `GET` | `/stats` | Aggregates calls, tokens, avg/p95 latency, cost, error rate, `blocked_count`, `rate_limited_count`, `fallback_count`, and recent series |
| `GET` | `/logs?limit=25` | Returns newest-first raw call records (including `app_id`, `requested_model`, `fallback_used`, `guardrail_category`, `attempts_count`) |
| `DELETE` | `/logs` | Clears all rows from `llm_logs` and resets the autoincrement counter |
| `GET` | `/guardrails/rules` | Returns all 5 guardrail rule categories, severities, and rule names |
| `GET` | `/routes` | Returns configured smart fallback routing chains |
| `GET` | `/budgets` | Returns default limits, configured per-app budgets, and today's UTC usage |
| `PUT` | `/budgets/{app_id}` | Updates `requests_per_minute`, `daily_token_budget`, and `daily_cost_budget_usd` live |
| `GET` | `/metrics` | Exposes live telemetry in Prometheus `0.0.4` plain-text format |

## Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local or remote Ollama server URL |
| `OLLAMA_TIMEOUT_SECONDS` | `45` | Request timeout before failing over / logging `HTTP 502` |
| `CLOUD_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible cloud endpoint base URL |
| `CLOUD_API_KEY` | `""` | API key for `cloud:<model>` targets (fails over locally if unset) |
| `DEFAULT_APP_RPM` | `30` | Default requests-per-minute per `X-App-Id` |
| `DEFAULT_DAILY_TOKEN_BUDGET` | `100000` | Default daily UTC token cap per `X-App-Id` |
| `DEFAULT_DAILY_COST_BUDGET_USD` | `1.0` | Default daily UTC USD cost cap per `X-App-Id` |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `""` | Optional OTLP HTTP endpoint to enable lazy OpenTelemetry spans |

## Combined Verification Results (v1 + v2 + v3 — 12 / 12 PASS)

Verified live against `http://127.0.0.1:8000`:

| Scope | Check | Result |
| --- | --- | --- |
| v1/v3 | `GET /` (Editorial UI + `App ID` + `Budgets & Metrics` drawer) | PASS |
| v1 | `GET /models` (Ollama online) | PASS |
| v1 | `POST /chat` empty prompt → `HTTP 422` | PASS |
| v1 | `POST /chat` live `qwen2.5:1.5b` | PASS |
| v2 | `GET /guardrails/rules` (5 categories) | PASS |
| v2 | `POST /chat` guardrail block (`HTTP 400`, `0` tokens) | PASS |
| v2/v3 | `GET /routes` (`cloud:gpt-4o-mini` + local chains) | PASS |
| v3 | `POST /chat` `cloud:gpt-4o-mini` → local `qwen2.5:1.5b` failover | PASS |
| v3 | `GET /budgets` & `PUT /budgets/{app_id}` | PASS |
| v3 | RPM limit exceeded → `HTTP 429` + `Retry-After` | PASS |
| v3 | `GET /metrics` (Prometheus `0.0.4` scrape) | PASS |
| v1/v2/v3 | `GET /stats` aggregate counters | PASS |
