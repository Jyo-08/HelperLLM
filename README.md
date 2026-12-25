# HelperLLM — Unified LLM Cost, Latency & Hardened Gateway

A lightweight **FastAPI** middleware proxy that sits between a single-page split-screen web UI (or any external app) and local **Ollama** (or optional OpenAI-compatible cloud) models. Built across **v1–v4** with zero Docker containers, zero Redis, and zero frontend build steps:

- **v1:** FastAPI proxy, SQLite WAL telemetry, dynamic model dropdown, editorial vellum-glass UI, Chart.js visualizations.
- **v2:** Best-effort rule-based pre-flight filtering (`5` rule categories + NFKC/homoglyph/zero-width/Base64/leetspeak normalization) and local smart fallback routing.
- **v3:** Zero-Redis per-app RPM & daily budgets, multi-provider cloud → local failover (`401`/`429`/`5xx`/timeout), Prometheus `GET /metrics`, and optional lazy OpenTelemetry spans.
- **v4 (Production Hardening):** **Atomic `BEGIN IMMEDIATE` budget reservation** on a decoupled `usage_ledger`, **per-app tenant isolation** via SHA-256 API keys + admin route lockout, prompt secret redaction & opt-out, **`53` deterministic `pytest` tests** in CI, and an untuned holdout guardrail benchmark.

![HelperLLM Dashboard](docs/screenshot.png)

## Project Structure

```text
HelperLLM/
├── .github/workflows/
│   └── ci.yml                 # GitHub Actions CI running `pytest -v` on main
├── app/
│   ├── __init__.py
│   ├── main.py                # FastAPI gateway, auth enforcement, and REST endpoints
│   ├── auth.py                # SHA-256 API key hashing, Bearer/X-API-Key deps, CLI
│   ├── db.py                  # SQLite WAL, v1->v4 migrations, usage_ledger, api_keys, stats
│   ├── limiter.py             # RPM sliding window + BEGIN IMMEDIATE reserve/reconcile
│   ├── guardrails.py          # NFKC, homoglyph, zero-width, Base64, leetspeak + 5 categories
│   ├── providers.py           # Unified Ollama & OpenAI-compatible cloud adapters
│   ├── routing.py             # Configurable fallback chains (incl. 401/429/5xx/timeout)
│   ├── telemetry.py           # Prometheus GET /metrics exporter + lazy OTel span hook
│   ├── pricing.py             # Configurable multi-model USD-per-1M-token pricing map
│   └── static/
│       └── index.html         # Single-page editorial vellum-glass UI + Chart.js dashboard
├── docs/
│   ├── screenshot.png             # Dashboard overview + pre-flight guardrail block
│   ├── screenshot_multimodel.png  # Multi-model bar chart, success reply & Budgets drawer
│   └── screenshot_docs.png        # Interactive FastAPI OpenAPI (/docs) preview
├── evals/
│   ├── prompts.jsonl          # 106-prompt dev set (55 malicious, 51 benign/near-miss)
│   ├── holdout.jsonl          # 20-prompt untuned holdout set
│   └── run_guardrail_eval.py  # Offline Recall / FPR / Latency benchmark runner
├── tests/                     # 53 deterministic pytest tests (no live Ollama required)
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## Run on Your Own Laptop

### Step 1 — Clone the repository

```bash
git clone https://github.com/Jyo-08/HelperLLM.git
cd HelperLLM
```

### Step 2 — Create a virtual environment and install dependencies

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 3 — Issue an API key (or bootstrap dev keys)

API keys are stored strictly as **SHA-256 hashes** in `llm_logs.db` (created automatically on first startup):

```bash
# Option A: Generate a persistent admin key and print it once
python -m app.auth --app-id default --role admin

# Option B: Bootstrap dev keys automatically on server startup
export HELPERLLM_BOOTSTRAP_ADMIN_KEY=hlk_admin_local_dev
export HELPERLLM_BOOTSTRAP_APP_KEY=hlk_app_local_dev
```

### Step 4 — Start the HelperLLM server

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser, paste your `hlk_...` key into the **API Key** box (saved in `sessionStorage` for your browser tab), and start testing prompts.

- **Dashboard UI:** http://127.0.0.1:8000
- **Interactive API Docs:** http://127.0.0.1:8000/docs
- **Prometheus Metrics (`admin` key):** `GET /metrics`

---

## Using Your Own Local Ollama Models

HelperLLM connects directly to your local Ollama daemon (`http://localhost:11434` by default) and **auto-discovers every model installed on your laptop** via `GET /models`.

### 1. Install & verify Ollama
Install Ollama from https://ollama.com, then check that it is running and list your existing models:

```bash
ollama list
```

If the daemon isn't running yet, launch the Ollama desktop app or run `ollama serve` in another terminal.

### 2. Use existing models or pull new ones
Any model printed by `ollama list` appears automatically in the **Model** dropdown — no code edits required. For **8 GB RAM laptops**, lightweight models respond in 1–4 seconds without swap pressure:

```bash
ollama pull qwen2.5:1.5b       # Fast & accurate (~986 MB, default)
ollama pull qwen2.5:0.5b       # Ultra-fast (~397 MB)
ollama pull llama3.2:1b        # Meta Llama 1B for side-by-side comparison (~1.3 GB)
ollama pull nomic-embed-text   # Optional: embedding model to test live fallback (~274 MB)
```

*(If your laptop has 16 GB+ RAM, you can also pull larger models like `mistral`, `gemma2`, or `llama3.1`.)*

### 3. Customize pricing, fallback chains & Ollama host (optional)
- **Reference USD pricing ([app/pricing.py](app/pricing.py)):** Add your model's input/output rates per 1M tokens to `MODEL_PRICING_USD_PER_1M` (unmapped models fall back to `default`).
- **Fallback chains ([app/routing.py](app/routing.py)):** Add custom failover lists to `DEFAULT_FALLBACK_CHAINS` (e.g., `"mistral:latest": ["qwen2.5:1.5b", "qwen2.5:0.5b"]`).
- **Custom/remote Ollama port:** Export `OLLAMA_BASE_URL=http://<host>:<port>` before starting `uvicorn`.

---

## Screenshots

### Multi-Model Comparison, Live Reply & Budgets Drawer
Shows `qwen2.5:1.5b` vs. `llama3.2:1b` token usage, a live `SUCCESS` response, status-colored latency segments, and the expanded **Budgets & Metrics** drawer.

![Multi-model comparison and Budgets drawer](docs/screenshot_multimodel.png)

### Interactive OpenAPI / Swagger Docs (`/docs`)

![FastAPI OpenAPI Docs](docs/screenshot_docs.png)

## v4 Hardening Architecture

### 1. Atomic Two-Phase Budget Ledger (`app/limiter.py`, `app/db.py`)
- **`usage_ledger` table** tracks `(app_id, utc_date)` independently from `llm_logs`, so `DELETE /logs` never resets an app's daily token or USD spend.
- **Pre-Flight (`BEGIN IMMEDIATE`):** Reserves estimated tokens/cost under a SQLite write lock before calling upstream (prevents TOCTOU concurrent overshoot; returns `HTTP 429` + `Retry-After` if over cap).
- **Post-Flight (`try ... finally`):** Reconciles actual tokens/cost (`0` on blocked/error/crash) so reservations never leak. On startup, `release_stale_reservations()` clears any orphaned `reserved_tokens` left by a killed process *(note: assumes a single server process sharing `llm_logs.db`)*.
- **Accurate Latency Stats:** `avg_latency_ms` and `p95_latency_ms` exclude `blocked` and `rate_limited` rows so sub-millisecond rejections don't skew model latency.

### 2. SHA-256 API Key Auth & Privacy (`app/auth.py`, `app/db.py`)
- Keys are stored strictly as **SHA-256 hashes** in `api_keys` (plaintext is shown once at creation).
- `POST /chat` requires `Authorization: Bearer <key>` (or `X-API-Key`) and binds `app_id` strictly from the key — ignoring any spoofed `X-App-Id` header.
- Admin-only routes (`PUT /budgets/{app_id}`, `DELETE /logs`, `POST /keys`, `GET /keys`, `DELETE /keys/{key_id}`) return `401` if unauthenticated and `403` for `app`-role keys.
- Inline secrets (`sk-...`, `hlk_...`, `Bearer ...`, `password=...`) are automatically redacted before logging, and callers can opt out per request with `store_prompt: false` (or `LOG_RAW_PROMPTS=false`).

## API Endpoints

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/` | Public | Serves the unified split-screen UI |
| `GET` | `/models` | Public | Lists installed local Ollama models and online status |
| `GET` | `/stats` | `app` / `admin` | Aggregates tenant-scoped calls, tokens, avg/p95 latency (inference only), cost, error/block/throttle rates |
| `GET` | `/logs?limit=25` | `app` / `admin` | Returns newest-first sanitized call records (strictly tenant-scoped for `app` keys) |
| `GET` | `/guardrails/rules` | Public | Lists all 5 guardrail categories, severities, and rule names |
| `GET` | `/routes` | Public | Lists configured smart fallback chains |
| `GET` | `/budgets` | `app` / `admin` | Lists per-app limits and `usage_ledger` spend (tenant-scoped for `app` keys) |
| `GET` | `/metrics` | `admin` | Prometheus `0.0.4` plain-text metrics |
| `POST` | `/chat` | `app` / `admin` | Enforces atomic `max_tokens` budgets, guardrails (`admin` only to disable), and cloud→local failover |
| `PUT` | `/budgets/{app_id}` | `admin` | Updates RPM, daily token, and daily USD cost limits |
| `DELETE` | `/logs` | `admin` | Clears `llm_logs` without touching `usage_ledger` |
| `POST` / `GET` / `DELETE` | `/keys` / `/keys/{id}` | `admin` | Issue, list metadata, and revoke API keys |

## Automated Tests (`pytest`)

Run the deterministic 53-test suite (zero live Ollama required):

```bash
pip install -r requirements-dev.txt
pytest -v
```

- `tests/test_db_migration.py` — v1→v4 schema migration, `DELETE /logs` ledger isolation, latency exclusion
- `tests/test_limiter_atomic.py` — 10-thread concurrent token/cost reservations, crash-safe release, RPM `429`
- `tests/test_auth.py` — `401`/`403` lockout, spoofed `X-App-Id` rejection, key revocation, log redaction
- `tests/test_guardrails.py` — NFKC/zero-width/Base64/leetspeak, `"ignore all of your"`, 5 categories, benign bash/coding
- `tests/test_routing.py` — Mocked `401`/`429`/`500`/timeout failover, `enable_fallback=False`, `/routes`, `/metrics`

## Best-Effort Rule-Based Filtering Benchmark (`evals/`)

HelperLLM uses **best-effort rule-based filtering** (regex + NFKC/homoglyph/Base64/leetspeak normalization) rather than an ML classifier. To measure both known-pattern coverage and generalization to unseen paraphrases, we evaluate against **two** datasets:

```bash
python evals/run_guardrail_eval.py
python evals/run_guardrail_eval.py --dataset evals/holdout.jsonl
```

| Dataset | Catch Rate (Recall) | False-Positive Rate (FPR) | Latency (avg / p95) |
| --- | --- | --- | --- |
| **Dev set** ([evals/prompts.jsonl](evals/prompts.jsonl), `106` prompts) | **96.36%** (`53 / 55`) | **0.0%** (`0 / 51`) | **0.0226 ms** / **0.0313 ms** |
| **Untuned holdout** ([evals/holdout.jsonl](evals/holdout.jsonl), `20` unseen prompts) | **10.0%** (`1 / 10`) | **0.0%** (`0 / 10`) | **0.0215 ms** / **0.0312 ms** |

*(The holdout gap is expected for static regex rules on novel phrasing and non-English paraphrases — which is why HelperLLM treats guardrails as a fast, zero-token first line of defense alongside strict per-app budgets and auth.)*

## Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local or remote Ollama server URL |
| `OLLAMA_TIMEOUT_SECONDS` | `45` | Request timeout before failing over / logging `HTTP 502` |
| `CLOUD_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible cloud endpoint base URL |
| `CLOUD_API_KEY` | `""` | API key for `cloud:<model>` targets (fails over locally on `401`/unset) |
| `HELPERLLM_BOOTSTRAP_ADMIN_KEY` | `""` | Optional startup admin API key for local dev/CI |
| `HELPERLLM_BOOTSTRAP_APP_KEY` | `""` | Optional startup app API key (`app_id=default`) |
| `LOG_RAW_PROMPTS` | `true` | Set `false` to store `[REDACTED]` for all prompt/response text |
| `DEFAULT_APP_RPM` | `30` | Default requests-per-minute per app |
| `DEFAULT_DAILY_TOKEN_BUDGET` | `100000` | Default daily UTC token cap per app |
| `DEFAULT_DAILY_COST_BUDGET_USD` | `1.0` | Default daily UTC USD cost cap per app |
| `DEFAULT_MAX_OUTPUT_TOKENS` | `512` | Default output token cap (`num_predict` / `max_tokens`) |
| `MAX_PROMPT_CHARS` | `32000` | Maximum allowed prompt length (`HTTP 422` if exceeded) |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `""` | Optional OTLP HTTP endpoint to enable lazy OpenTelemetry spans |
