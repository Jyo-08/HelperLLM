# HelperLLM — Unified LLM Cost & Latency Dashboard

A lightweight **FastAPI** middleware proxy that sits between a single-page split-screen web UI (or any external app) and local **Ollama** models. Every prompt records exact end-to-end latency, token usage, estimated USD cost, and success/error status asynchronously into **SQLite** (`llm_logs.db`) using FastAPI `BackgroundTasks` — with zero Docker containers or frontend build steps.

## Features

- **Unified Split-Screen UI:** Built-in **Prompt Tester** (left) + **Live Observability Dashboard** (right) served directly by FastAPI at `/`.
- **Dynamic Model Dropdown:** Populates from locally installed Ollama models (`GET /models`) with friendly speed/role labels and live online/offline status indicator.
- **Asynchronous Telemetry Logging:** Exact `time.perf_counter()` latency (`latency_ms`), `prompt_eval_count` / `eval_count` tokens, estimated USD cost, and error details written via `BackgroundTasks` into SQLite with WAL mode enabled.
- **Live KPIs & Charts:**
  - KPI cards: **Total Calls** (with error rate %), **Total Tokens** (in/out split), **p95 Latency** (with avg), **Estimated Cost (USD)**
  - Interactive **Chart.js** visualizations: *Latency Over Time* line chart (green/red status markers) and *Tokens by Model* bar chart (with call, avg latency, and cost tooltips)
  - Newest-first **Recent Call Logs** table with HTML-escaped prompt previews
- **One-Click DB Reset:** Header **Reset DB** button (`DELETE /logs`) clears test history and resets the call ID counter without touching the schema or app code.
- **Low-RAM Friendly Defaults:** Defaults to `qwen2.5:1.5b`, uses a `45s` request timeout so failures return quickly, and disables hidden reasoning chains (`think: false`) on Qwen3 thinking models.

## Project Structure

```text
llm-cost-latency-dashboard/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI proxy and REST endpoints
│   ├── db.py            # SQLite schema init (WAL), insert, stats/p95, logs, reset
│   ├── pricing.py       # Configurable multi-model USD-per-1M-token pricing map
│   └── static/
│       └── index.html   # Single-page HTML/CSS/JS + Chart.js dashboard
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
ollama pull nomic-embed-text   # Optional: embedding model to test real error logging (~274 MB)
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
| `POST` | `/chat` | Body: `{ "prompt": "...", "model": "qwen2.5:1.5b" }` — proxies to Ollama, returns reply + metrics, logs telemetry via `BackgroundTasks` |
| `GET` | `/stats` | Aggregates total calls, token totals, avg/p95 latency, cumulative estimated cost, error rate, per-model breakdown, and recent latency series |
| `GET` | `/logs?limit=25` | Returns newest-first raw call records from `llm_logs` |
| `DELETE` | `/logs` | Clears all rows from `llm_logs` and resets the autoincrement counter |

## Configuration

Optional environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local or remote Ollama server URL |
| `OLLAMA_TIMEOUT_SECONDS` | `45` | Request timeout before logging a timeout error (`HTTP 502`) |

### Customizing Model Pricing

Local Ollama inference is free to run; [app/pricing.py](app/pricing.py) stores reference USD-per-1M-token input/output rates (`MODEL_PRICING_USD_PER_1M`) with base-name and prefix matching plus a `default` fallback so you can estimate what equivalent API inference would cost across models.

## Testing Error Cases

- **Installed error model:** Select `nomic-embed-text:latest` in the dropdown and submit any prompt — Ollama rejects `/api/generate` on an embedding-only model, returning HTTP `502` and logging `status: "error"`.
- **Non-existent model via `curl`:**
  ```bash
  curl -i -X POST http://127.0.0.1:8000/chat \
    -H "Content-Type: application/json" \
    -d '{"model":"nonexistent-model:test","prompt":"test"}'
  ```
- **Validation error (`HTTP 422`):** Send an empty `"prompt": ""` or `"model": ""`.
- **Timeout error (`HTTP 502`):** Run with `OLLAMA_TIMEOUT_SECONDS=1` and submit a prompt.
- **Reset test data:** Click **Reset DB** in the top-right header (or call `DELETE /logs`).
