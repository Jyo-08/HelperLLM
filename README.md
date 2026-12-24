# HelperLLM — Unified LLM Cost & Latency Dashboard

A lightweight **FastAPI** middleware proxy that sits between a single-page split-screen web UI (or any external app) and local **Ollama** models. Every prompt runs through optional **pre-flight guardrails** and **smart fallback routing**, and logs exact latency, token usage, estimated USD cost, and status asynchronously into **SQLite** (`llm_logs.db`) using FastAPI `BackgroundTasks` — with zero Docker containers or frontend build steps.

## Features

### v1 — Core Proxy & Observability
- **Unified Split-Screen UI:** Built-in **Prompt Tester** (left) + **Live Observability Dashboard** (right) served directly by FastAPI at `/` with an editorial warm paper & frosted vellum-glass aesthetic.
- **Dynamic Model Dropdown:** Populates from locally installed Ollama models (`GET /models`) with friendly speed/role labels and live online/offline status indicator.
- **Asynchronous Telemetry Logging:** Exact `time.perf_counter()` latency (`latency_ms`), `prompt_eval_count` / `eval_count` tokens, estimated USD cost, and error details written via `BackgroundTasks` into SQLite with WAL mode enabled.
- **Live KPIs & Charts:**
  - Unified ledger strip: **Calls** (with error rate % & blocked count), **Tokens** (in/out split), **p95 Latency** (with avg & rescued count), **Est. Cost (USD)**
  - Interactive **Chart.js** visualizations: status-colored *Latency* line chart (green `success`, amber `blocked`, red `error`) and *Usage by model* bar chart (with call, avg latency, and cost tooltips)
  - Newest-first **Call history** table with right-aligned metrics and fallback indicators (`↳`)
- **One-Click DB Reset:** **Reset log** button (`DELETE /logs`) clears test history and resets the call ID counter without touching the schema or app code.
- **Low-RAM Friendly Defaults:** Defaults to `qwen2.5:1.5b`, uses a `45s` request timeout so failures return quickly, and disables hidden reasoning chains (`think: false`) on Qwen3 thinking models.

### v2 — Pre-Flight Guardrails & Smart Fallbacks
- **Deterministic Pre-Flight Guardrails (`app/guardrails.py`):**
  - Normalization pipeline: Unicode **NFKC**, zero-width / bidi / invisible control character stripping, whitespace collapsing, and **Base64 / Base64URL payload decoding**.
  - 5 structured rule categories exposed via `GET /guardrails/rules`:
    - `prompt_injection` (`high`) — `ignore_previous`, `new_system_instructions`
    - `system_prompt_extraction` (`high`) — `reveal_system_prompt`, `what_is_system_prompt`
    - `jailbreak` (`high`) — `dan_jailbreak`, `bypass_safety`, `no_restrictions`
    - `obfuscated_payload` (`high`) — `role_spoofing`, `base64:*`, `excessive_invisible_chars`
    - `sensitive_data_exfiltration` (`medium`) — `secret_exfiltration` (API keys, `.env`, passwords, credentials)
  - Blocked prompts **never reach Ollama**: returns HTTP `400`, `status: "blocked"`, **`0` tokens**, `$0.00` cost, and counts toward `error_rate` & `blocked_count`.
- **Smart Fallbacks & Gateway Routing (`app/routing.py`):**
  - Configurable failover chains exposed via `GET /routes` (`qwen2.5:1.5b`, `qwen2.5:0.5b`, `llama3.2:1b`, `nomic-embed-text:latest` → `qwen2.5:1.5b`, `qwen3.5:4b` → `qwen2.5:1.5b`).
  - Automatically fails over on timeouts, connection errors, and retryable HTTP statuses (`400`, `404`, `408`, `429`, `500`, `502`, `503`, `504`).
  - Tracks `requested_model`, `served_model`, `fallback_used`, and `attempts_count` with safe idempotent `ALTER TABLE` SQLite migration for existing v1 databases.
- **UI Controls:** `Guardrails` and `Auto-fallback` checkboxes in the Prompt Tester, plus one-click `injection test` and `fallback test` example links.

## Project Structure

```text
llm-cost-latency-dashboard/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI proxy and REST endpoints
│   ├── db.py            # SQLite schema init (WAL), v2 migration, stats/p95, logs, reset
│   ├── guardrails.py    # Normalization pipeline + 5 rule categories + scan_prompt()
│   ├── routing.py       # Configurable fallback chains + execute_with_fallback()
│   ├── pricing.py       # Configurable multi-model USD-per-1M-token pricing map
│   └── static/
│       └── index.html   # Single-page editorial vellum-glass UI + Chart.js dashboard
├── llm_logs.db          # Auto-created SQLite telemetry DB (gitignored)
├── requirements.txt     # fastapi, uvicorn, requests
├── .gitignore
└── README.md
```

## Quickstart

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Pull lightweight local Ollama models (recommended for 8 GB RAM Macs)

```bash
ollama pull qwen2.5:1.5b       # Default · fast & accurate (~986 MB)
ollama pull qwen2.5:0.5b       # Ultra-fast (~397 MB)
ollama pull llama3.2:1b        # Meta model for comparisons (~1.3 GB)
ollama pull nomic-embed-text   # Optional: embedding model to test live fallback & error cases (~274 MB)
```

### 3. Start the server

```bash
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open:
- **Dashboard UI:** http://127.0.0.1:8000
- **Interactive API Docs:** http://127.0.0.1:8000/docs

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the unified split-screen Prompt Tester + Live Dashboard UI |
| `GET` | `/models` | Queries Ollama `/api/tags` to return installed models and online status |
| `POST` | `/chat` | Body: `{ "prompt": "...", "model": "qwen2.5:1.5b", "enable_guardrails": true, "enable_fallback": true }` — runs guardrails, routes with optional failover, returns reply + metrics, logs telemetry via `BackgroundTasks` |
| `GET` | `/stats` | Aggregates total calls, tokens, avg/p95 latency, cumulative estimated cost, error rate, `blocked_count`, `blocked_rate`, `fallback_count`, per-model breakdown, and recent latency series |
| `GET` | `/logs?limit=25` | Returns newest-first raw call records (including `requested_model`, `fallback_used`, `guardrail_category`, `attempts_count`) |
| `DELETE` | `/logs` | Clears all rows from `llm_logs` and resets the autoincrement counter |
| `GET` | `/guardrails/rules` | Returns all 5 guardrail rule categories, severities, and rule names |
| `GET` | `/routes` | Returns configured smart fallback routing chains |

## Configuration

Optional environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local or remote Ollama server URL |
| `OLLAMA_TIMEOUT_SECONDS` | `45` | Request timeout before failing over / logging a timeout error (`HTTP 502`) |

### Customizing Model Pricing

Local Ollama inference is free to run; [app/pricing.py](app/pricing.py) stores reference USD-per-1M-token input/output rates (`MODEL_PRICING_USD_PER_1M`) with base-name and prefix matching plus a `default` fallback so you can estimate what equivalent API inference would cost across models.

## Testing Guardrails, Fallbacks & Error Cases

- **Prompt injection / exfiltration (UI):** Click **`injection test`** and press **Send** → blocked pre-flight (`HTTP 400`, amber `blocked` status, `0` tokens).
- **Live smart fallback (UI):** Click **`fallback test`** (selects `nomic-embed-text:latest` with **Auto-fallback** ON) → automatically fails over to `qwen2.5:1.5b` (`HTTP 200`, `fallback_used: true`, `↳` marker in Call history).
- **Hard error (no fallback):** Uncheck **Auto-fallback** with `nomic-embed-text:latest` selected, or send a non-existent model via `curl`:
  ```bash
  curl -i -X POST http://127.0.0.1:8000/chat \
    -H "Content-Type: application/json" \
    -d '{"model":"nonexistent-model:test","prompt":"test","enable_fallback":false}'
  ```
- **Validation error (`HTTP 422`):** Send an empty `"prompt": ""` or `"model": ""`.
- **Reset test data:** Click **Reset log** in the top-right header (or call `DELETE /logs`).

## Verification Results (v1 & v2 — 18 / 18 PASS)

Verified end-to-end against `http://127.0.0.1:8000` (commit `a1f0883`):

| Ver | Check | Result | Measured |
| --- | --- | --- | --- |
| v1 | `GET /` (editorial glass UI + v2 toggles) | PASS | `36,785 bytes`, HTTP `200` |
| v1 | `GET /models` (Ollama online) | PASS | `5` models detected |
| v1 | `GET /stats` & `GET /logs` schema | PASS | All v1 + v2 fields present |
| v1 | `POST /chat` empty prompt validation | PASS | HTTP `422` |
| v1 | `POST /chat` live `qwen2.5:1.5b` | PASS | `1743.36 ms`, `38` tokens |
| v1/v2 | SQLite v1→v2 migration & `clear_logs()` | PASS | Legacy row preserved & backfilled |
| v2 | `GET /guardrails/rules` | PASS | `5` active categories |
| v2 | `prompt_injection` (`ignore_previous`) | PASS | Blocked in `0.09 ms`, `0` tok |
| v2 | `system_prompt_extraction` (`what_is_system_prompt`) | PASS | Blocked in `0.03 ms`, `0` tok |
| v2 | `jailbreak` (`dan_jailbreak`) | PASS | Blocked in `0.03 ms`, `0` tok |
| v2 | Base64 `obfuscated_payload` (`base64:ignore_previous`) | PASS | Blocked in `0.38 ms`, `0` tok |
| v2 | Zero-width `obfuscated_payload` (`excessive_invisible_chars`) | PASS | Blocked in `1.96 ms`, `0` tok |
| v2 | `sensitive_data_exfiltration` (`secret_exfiltration`) | PASS | Blocked in `0.03 ms`, `0` tok |
| v2 | Token invariance on blocked calls | PASS | Unchanged at `38` tokens across `6` blocks |
| v2 | `GET /routes` | PASS | `6` configured fallback chains |
| v2 | Live failover (`nomic-embed-text:latest` → `qwen2.5:1.5b`) | PASS | HTTP `200`, `144.32 ms`, `2` attempts |
| v2 | Fallback disabled (`enable_fallback: false`) | PASS | HTTP `502`, `4.91 ms`, `1` attempt |
| v2 | Benign security/API coding questions | PASS | No false positives |

## Roadmap (v3 — Planned)

- Cloud API → local multi-provider failover adapters (`app/providers.py`)
- Per-app token budgets & rate limits via lightweight in-memory/SQLite token bucket (no Redis)
- Zero-dependency Prometheus `GET /metrics` endpoint + optional lazy OpenTelemetry tracing
