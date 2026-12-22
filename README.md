# Doremon Local AI Engine

Doremon is a modular, local-first AI engine with a FastAPI backend, a minimalist obsidian web UI, an embeddable Shadow DOM website widget, and a terminal CLI. It supports **7 LLM providers with native tool calling**, a **token-aware `ModelRouter` with `auto` failover**, a **resilient 4-tier PDF reading & generation pipeline**, **hybrid BM25 + vector retrieval**, **SQLite persistence with full history, rolling summaries, and Fact Memory**, **VRAM-aware Stable Diffusion image generation/editing**, SSRF-hardened web research, an autonomous **self-verifying Coding Agent**, **multi-tenancy / hashed API keys / metering**, and **feature-flag packaging (`DOREMON_ENABLED_MODULES`)**.

> Single local user (`local_user`) out of the box, binding safely to `127.0.0.1:8000` with restricted CORS and symlink-safe path guards.

## Key Features

- **Pluggable Multi-Provider LLMs (Native Tool Calling on All 7):**
  - **Local:** Ollama (`llama3.2`, `qwen2.5:3b`, `qwen2.5-coder:3b`, etc.)
  - **Cloud:** OpenAI, Anthropic (Claude), Google Gemini (`v1beta`), Mistral, Cohere, and any OpenAI-compatible API (Groq, OpenRouter, DeepSeek, Together, etc.) with 1-click UI presets.
  - Transient-error retries (`503`/`429`/timeout/network) with backoff, encrypted key storage (`0o600` atomic Fernet writes), duplicate tool-call circuit breaking, JSON repair, and schema validation.
- **Modular Feature Flags & Lazy Loading:**
  - Control active packages via `DOREMON_ENABLED_MODULES` (`chat`, `rag`, `web`, `images`, `pdf_gen`, `coding_agent`; `chat` is always enabled).
  - Running with `DOREMON_ENABLED_MODULES=chat` **never imports `torch`, `diffusers`, or `chromadb`**.
  - Disabled module endpoints return `403`.
- **Resilient 4-Tier PDF & File Reading:**
  - `pymupdf` primary extraction with `pypdf` fallback, SHA-256 deduplication, and cached sidecar text (`uploads/<file>.txt`).
  - Works even without Ollama embeddings via pure-Python **BM25 + RRF hybrid search**.
  - Automatically detects scanned/image-only PDFs and routes them to native PDF / vision providers (`Gemini`, `Claude`, `OpenAI`), or shows a clear notice suggesting a configured vision model when the active model is text-only.
  - Direct reading for text/code uploads (`.py`, `.js`, `.ts`, `.json`, `.md`, etc.) and multimodal forwarding for uploaded chat images.
- **PDF Generation Tool:**
  - Convert Markdown/text into styled, paginated A4 PDFs with headings, lists, tables, code blocks, and `Page X of Y` footers via `pymupdf.Story`, saved to **`pdfs/`** with inline download cards in chat.
- **Image Generation & Editing (`images/`):**
  - Local Stable Diffusion (`realistic-vision-v51`) with **VRAM-aware resolution caps** (`512` on `< 4.5 GB` VRAM, `768` on `4.5–8 GB`, `1024` on `>= 8 GB`), automatic `enable_model_cpu_offload()` on `< 6 GB` GPUs, and shared pipeline reuse between text-to-image and img2img.
  - Supports **natural-language prompts** directly in chat (e.g., *"i want to create an image of a persian cat"*), plus a Pillow-based classic editor (crop, resize, rotate, flip, blur, sharpen, brightness/contrast, grayscale, text, borders).
- **Self-Verifying Coding Agent:**
  - Automatic **Project Map** injection (stack, entrypoints, tests, clean file tree).
  - Tools: `list_directory`, `find_files`, `grep_search`, line-range `read_file`, `write_file`, `patch_file`, `undo_file_edit`, `execute_shell` (runs in `cwd=work_dir` with approval), `git_status`, `git_diff`, `git_commit`, `git_undo` (requires approval), `git_redo`.
  - Automatic syntax checking (`.py`, `.json`, `.yaml`), fuzzy mismatch hints on `patch_file`, per-file snapshot rollback, and strict symlink-safe `work_dir` jailing.
- **Standard Mode Tools & SSRF-Hardened Web Search:**
  - Tools: `web_search`, `fetch_url`, `generate_image`, `generate_pdf`.
  - DNS-checked public-IP-only URL fetching on every redirect hop with a `512 KB` byte cap, plus smart `should_auto_search()` routing so greetings and coding prompts don't trigger unnecessary web searches.
- **Token-Aware Auto Model Routing & Failover:**
  - Defaults to `auto` mode (`app/core/providers/model_router.py`), ranking available models by **remaining token headroom**, live cooldown state, reliability, vision capability, and native tool support.
  - Captures live `x-ratelimit-*` / `anthropic-ratelimit-*` / `retry-after` headers via SDK `.with_raw_response.create()` (OpenAI, OpenAI-compatible, Anthropic), with SQLite-persisted daily/1-minute usage tracking and smart error-message cooldown parsing.
  - Pre-token automatic failover retries on the next healthy model on `429`, `503`, network, timeout, auth, or `404` errors; cooldowns and budgets are manageable via `/models/status`, `/models/budget`, and `/models/reset-cooldown`.
- **SQLite Persistence, Full History, Rolling Summaries & Fact Memory:**
  - Thread-safe local SQLite store (`data/doremon.db`, WAL mode, foreign keys + cascade deletes) for sessions, messages, attachments, recent projects, and pinned user facts — with one-time non-destructive migration from legacy JSON files.
  - **Full chat transcripts are preserved forever** (only the LLM prompt window is bounded to `STM_WINDOW` with an `[Earlier Conversation Summary]` of older turns).
  - Explicit cues (*"remember that..."*, *"always use..."*) promote to Fact Memory.
- **Minimal Obsidian Web UI (Hermes-Inspired):**
  - Matte obsidian/amber dark theme with thin-stroke inline SVGs, collapsible sidebar with **thread search** and **`⋯` Rename / Delete** menu, clickable active model pill with live token/cooldown badges and **Budget** editor, unified tabbed **Memory** (`Pinned Facts` | `Recent Vectors`) and **Settings** (`Models` | `Providers` | `Bots` | `System`) modals, **Library** modal (`Images` | `PDFs`), **`+` composer menu** (Upload file, Generate image, Generate PDF, Edit image), and morphing **Send / Stop** button.
- **Multi-Tenancy, Embeddable Website Widget & Docker:**
  - SQLite-backed tenants, bots, **SHA-256 hashed API keys** (`sk_live_` admin, `pk_live_` widget), sliding-window RPM rate limiting, monthly token quotas, and usage metering under `/v1/*`.
  - Self-contained Shadow DOM widget (`static/widget.js`) with **SSE streaming**, **page-aware context (`page_url` / `page_title`)**, **clickable source citations**, Origin allowlisting, dynamic CORS middleware, persistent multi-turn widget sessions, **pre-token `auto` failover**, **BYOK encrypted per-tenant provider keys**, and tenant-scoped `strict_rag` retrieval (vector + offline BM25 fallback).
  - Controlled same-domain **website crawler** (`app/services/crawler_service.py`: `sitemap.xml` + BFS, `robots.txt`, SSRF public-IP checks, SHA-256 skip unchanged pages, include/exclude paths) + bot **guardrails** (`fallback_message`, `blocked_topics`, `max_reply_sentences`).
  - Standalone 3-step customer onboarding UI at **`/portal`** (`static/portal.html` + `static/portal.js`).
  - Includes `Dockerfile` (CPU), `Dockerfile.gpu` (CUDA 12.4), `docker-compose.yml`, and `.github/workflows/ci.yml`.

## Tech Stack

- **Backend:** FastAPI, Uvicorn, Pydantic v2, `pydantic-settings`, SQLite (stdlib), structured logging
- **LLM Providers:** Ollama, OpenAI, Anthropic, Google Gemini, Mistral, Cohere, OpenAI-compatible SDKs
- **RAG & Documents:** ChromaDB, pure-Python BM25 + RRF, PyMuPDF (`pymupdf`), `pypdf`
- **Image Studio:** PyTorch (CUDA), Diffusers, Transformers, Accelerate, Pillow
- **Web Research:** DuckDuckGo Search (`ddgs`), BeautifulSoup4, Requests, httpx
- **Security:** Fernet encrypted key store (`cryptography`), path-traversal/symlink guards, SSRF checks, XSS escaping
- **Frontend:** HTML5, CSS3, vanilla JavaScript (`static/App.js`), SSE via `EventSource`

## Project Structure

```text
AI-Bot/
├── app/
│   ├── main.py                           # FastAPI app, REST/SSE routes, /health, module guards
│   ├── core/
│   │   ├── agent.py                      # Orchestrator, lazy loaders, tool loop, circuit breaker
│   │   ├── config.py                     # pydantic-settings config (DOREMON_* / .env)
│   │   ├── database.py                   # ChromaDB vector store + SHA-256 deduplication
│   │   ├── logging_config.py             # Text / JSON structured logging
│   │   ├── memory_manager.py             # Rolling summaries, fact cues, noise filtering
│   │   ├── modules.py                    # Feature flags & FastAPI require_module() guard
│   │   ├── project_map.py                # Cached workspace map builder (mtime-signature invalidation)
│   │   ├── sandbox.py                    # Per-visitor sandbox dirs, tree ops, templates, safe shell & ZIP export
│   │   ├── security.py                   # Sandbox client IDs, path jail, safe filenames, session validation
│   │   ├── storage.py                    # SQLite persistence + one-time JSON migration
│   │   ├── tenancy.py                    # Multi-tenant registry, hashed API keys, RPM limiter
│   │   ├── understanding.py              # TurnPlan router, budgets, JSON repair, schema validation
│   │   ├── installer.py                  # Hardware probe, modular package setup, doctor
│   │   └── widget_installer.py           # Auto-inject widget snippet into HTML/React/Next/WP sites
│   │   └── providers/
│   │       ├── base.py                   # LLMProvider ABC, retries, raw-header helper, error classifier
│   │       ├── manager.py                # Model ID -> provider resolution
│   │       ├── model_router.py           # Token-aware auto-router, cooldowns, SQLite budgets
│   │       ├── key_store.py              # Atomic 0o600 Fernet-encrypted API key store
│   │       ├── ollama_provider.py
│   │       ├── openai_provider.py
│   │       ├── openai_compatible_provider.py
│   │       ├── anthropic_provider.py
│   │       ├── gemini_provider.py
│   │       ├── mistral_provider.py
│   │       └── cohere_provider.py
│   ├── personalities/
│   │   ├── base.py                       # BasePersonality interface
│   │   ├── registry.py                   # Personality registry
│   │   ├── standard.py                   # Standard mode + web/url/image/pdf tools
│   │   └── coding_agent.py               # Self-verifying coding agent tools
│   ├── services/
│   │   ├── hybrid_search.py              # BM25, RRF fusion, SHA-256 hashing
│   │   ├── crawler_service.py            # Controlled same-domain website crawler (robots/sitemap/SSRF)
│   │   ├── image_service.py              # VRAM-aware Stable Diffusion txt2img / img2img
│   │   ├── image_editing.py              # Pillow CPU image editor
│   │   ├── pdf_gen_service.py            # Markdown -> styled multi-page PDF generator
│   │   ├── pdf_preview.py                # PDF metadata & thumbnails (pymupdf)
│   │   ├── pdf_service.py                # Smart extraction, sidecar cache, page rendering
│   │   └── scraper_service.py            # SSRF-safe web search & scraping
│   └── utils/
│       ├── compat.py                     # embed_or_none() & stream chunk helper
│       ├── image_intent.py               # Natural-language image prompt detector
│       └── search_intent.py              # Smart auto web-search detector
├── static/
│   ├── index.html                        # Responsive minimal obsidian SPA frontend
│   ├── styles.css                        # Unified design tokens, mobile drawer, 100dvh, safe-area insets
│   ├── App.js                            # Composer, streaming, modals, router badges, tab-only BYOK
│   ├── playground.html                   # Responsive 3-pane / tabbed Coding Sandbox Playground
│   ├── playground.js                     # Collapsible folder tree, scaffold, rename/mkdir/del, live preview, ZIP
│   ├── portal.html                       # Standalone 3-step website bot customer portal
│   ├── portal.js                         # Portal crawl, guardrails, BYOK, and embed logic
│   └── widget.js                         # Self-contained Shadow DOM embeddable chat widget
├── tests/                                # 23 unit test suites (145 tests)
├── integrations/wordpress/               # Ready-to-zip WordPress auto-embed plugin
├── install.sh                            # One-line Linux/macOS modular installer
├── install.ps1                           # One-line Windows PowerShell modular installer
├── install-server.sh                     # One-line Linux server installer (Docker + Caddy SSL)
├── docker-compose.prod.yml               # Production compose stack with optional Caddy SSL profile
├── render.yaml                           # Render Docker blueprint
├── .env.example                          # Production environment template
├── .github/workflows/ci.yml              # GitHub Actions CI (tests + chat-only boot check)
├── Dockerfile                            # CPU image (python:3.13-slim)
├── Dockerfile.gpu                        # GPU image (CUDA 12.4 runtime)
├── docker-compose.yml                    # Local persistent compose stack
├── .dockerignore
├── cli.py                                # Terminal chat client with interactive approvals
├── pyproject.toml                        # Optional extras: rag, images, dev, all
├── requirements.txt                      # Full Python dependency list
├── .gitignore
├── LICENSE
└── README.md
```

*(Runtime-generated and gitignored: `data/`, `sessions/`, `projects/`, `chroma_db/`, `uploads/`, `images/`, `pdfs/`, `static/thumbnails/`, `provider_keys.json`, `.secret_key`, `.venv/`.)*

## Download Project & Quick Install

**Download full source as ZIP:**
- Direct download: https://github.com/The-VibeCoders/AI-Bot/archive/refs/heads/main.zip
- Or inside the app: **Settings → System → Download Engine ZIP** (or **`/playground` → Download ZIP** to export your private Coding Sandbox project with full folder structure).

**Git clone:**
```bash
git clone https://github.com/The-VibeCoders/AI-Bot.git
cd AI-Bot
```

**Linux / macOS (One-Line Modular Installer):**
```bash
curl -fsSL https://raw.githubusercontent.com/The-VibeCoders/AI-Bot/main/install.sh | bash
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/The-VibeCoders/AI-Bot/main/install.ps1 | iex
```

**Linux Server (Docker + Automatic HTTPS via Caddy + Nightly Backups):**
```bash
curl -fsSL https://raw.githubusercontent.com/The-VibeCoders/AI-Bot/main/install-server.sh | sudo bash -s -- --domain bot.yourdomain.com --preset website-bot
```
*(Omit `--domain` for local/IP-only mode on `127.0.0.1:8000`; pass `--preset full` on an NVIDIA GPU server to use `Dockerfile.gpu`. Server state including `.secret_key` persists inside `./data`.)*

The interactive installer detects your OS, Python, `uv`, GPU/VRAM, disk space, and Ollama status, then lets you pick **only the features you want** (or pass a preset: `--preset minimal | website-bot | developer | full`):

```bash
doremon setup --preset website-bot   # Choose modules & write .env
doremon doctor                       # Check health, GPU, DB & installed extras
doremon modules list                 # Inspect enabled vs. installed modules
doremon modules enable pdf_gen --install-deps
doremon start --open                 # Launch web UI (+ /portal if enabled)
doremon update                       # Backup data, git pull, sync extras, doctor
doremon chat                         # Launch terminal CLI client
doremon server init --domain bot.yourdomain.com --preset website-bot
doremon server bootstrap-admin       # Create initial admin tenant & sk_live_ key
doremon server status                # Check local /ready health probe
doremon server quick-bot --url https://mysite.com --inject ./site
doremon widget inject ./my-site --server https://bot.yourdomain.com --key pk_live_...
doremon widget snippet --server https://bot.yourdomain.com --key pk_live_... --platform nextjs
```

## Setup & Installation (Manual)

**Python 3.11–3.14** is recommended (Python 3.13 works best for `chromadb` / `onnxruntime` / `torch` prebuilt wheels).

```bash
# Create virtual environment with uv (recommended)
uv venv --python 3.13 .venv
uv pip install -r requirements.txt
```

*(Or use optional extras from `pyproject.toml`: e.g. `uv pip install -e ".[rag]"` for a lightweight CPU chat + RAG install without `torch`/`diffusers`.)*

### Optional: Local Models with Ollama

```bash
# Required for local vector embeddings (semantic RAG)
ollama pull nomic-embed-text

# Compact chat models suited for 4 GB GPUs
ollama pull llama3.2
ollama pull qwen2.5-coder:3b
```

Without Ollama, Doremon still works cleanly using cloud providers, cached PDF/file text, and BM25 hybrid retrieval (no zero vectors written to ChromaDB).

## Running the App

```bash
# Web UI + API (defaults to http://127.0.0.1:8000)
.venv/bin/python -m app.main

# Lightweight chat-only mode (never imports torch/diffusers/chromadb)
DOREMON_ENABLED_MODULES=chat .venv/bin/python -m app.main

# Terminal CLI client
.venv/bin/python cli.py
```

### Configuration (Environment Variables / `.env`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `DOREMON_HOST` | `127.0.0.1` | Server bind host |
| `DOREMON_PORT` | `8000` | Server port |
| `DOREMON_ALLOWED_ORIGINS` | `http://127.0.0.1:8000,http://localhost:8000` | Comma-separated CORS origins |
| `DOREMON_ENABLED_MODULES` | `all` | Comma-separated subset of `chat,rag,web,images,pdf_gen,coding_agent,website_bot` |
| `DOREMON_SANDBOX_MODE` | `false` | Isolate chats, PDFs, uploads, and coding workspace per visitor (`sbx_<id>`) |
| `DOREMON_SANDBOX_TTL_HOURS` | `24` | Auto-prune idle sandbox directories older than this many hours |
| `DOREMON_AUTH_REQUIRED` | `false` | Require `sk_live_` admin API key on `/v1/*` and global mutating routes |
| `DOREMON_RATE_LIMIT_RPM` | `60` | Default sliding-window RPM rate limit |
| `DOREMON_LOG_LEVEL` | `INFO` | Logging verbosity |
| `DOREMON_LOG_FORMAT` | `text` | `text` or `json` |
| `DOREMON_APPROVAL_TIMEOUT` | `120` | Seconds before pending tool approvals expire |
| `DOREMON_MAX_DOC_CONTEXT_CHARS` | `24000` | Document context character budget |
| `DOREMON_MAX_PDF_VISION_PAGES` | `5` | Max scanned PDF pages rendered for vision models |
| `DOREMON_EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `DOREMON_SD_MODEL_ID` | `stablediffusionapi/realistic-vision-v51` | Stable Diffusion model ID |

## Key API Endpoints

- **Chat, Health & Sandbox:** `GET /health`, `GET /ready`, `GET /portal`, `GET /playground`, `GET /chat` (SSE, supports tab-only `X-User-API-Key`), `POST /cancel`, `GET /sandbox/info`, `GET /sandbox/files`, `GET/PUT/DELETE /sandbox/file`, `POST /sandbox/mkdir`, `POST /sandbox/rename`, `DELETE /sandbox/dir`, `POST /sandbox/scaffold`, `GET /sandbox/export` (ZIP)
- **Models, Routing & Providers:** `GET /models`, `GET /models/status`, `POST /models/switch`, `POST /models/budget`, `POST /models/reset-cooldown`, `POST /models/add`, `POST /models/remove`, `POST /models/pull`, `GET /providers`, `POST /providers/add`, `POST /providers/remove`
- **Files, Library, PDFs & Memory:** `POST /upload`, `GET /uploads/{filename}`, `GET /images`, `GET /pdfs`, `POST /pdf/generate`, `GET /pdfs/{filename}`, `GET /memory/stats`, `GET /memory/recent`, `DELETE /memory/context`, `DELETE /memory/wipe`, `GET/POST /memory/facts`, `DELETE /memory/facts/{fact_id}`
- **Images:** `POST /draw`, `GET /images/{filename}`, `POST /image/upload`, `POST /image/edit`, `POST /image/ai-edit`
- **Sessions, Projects & Coding Agent:** `GET /sessions`, `POST /sessions/new`, `POST/PATCH/DELETE /sessions/{session_id}`, `GET /personalities`, `POST /personalities/switch`, `GET /work-dir`, `POST /work-dir/set`, `GET /projects`, `POST /projects/switch`, `DELETE /projects/{project_id}`, `POST /git/undo`, `POST /git/redo`, `POST /approve/{req_id}`
- **Multi-Tenancy, Crawler & Embeddable Widget:** `GET/POST /v1/tenants`, `GET /v1/tenants/{tenant_id}`, `GET/POST /v1/tenants/{tenant_id}/keys`, `DELETE /v1/keys/{key_id}`, `GET/POST /v1/tenants/{tenant_id}/providers`, `DELETE /v1/tenants/{tenant_id}/providers/{provider_name}`, `GET/POST /v1/bots`, `PATCH /v1/bots/{bot_id}`, `POST /v1/bots/{bot_id}/crawl`, `GET /v1/bots/{bot_id}/crawl/{job_id}`, `GET /v1/bots/{bot_id}/pages`, `DELETE /v1/bots/{bot_id}/pages/{page_id}`, `GET/POST /v1/bots/{bot_id}/documents`, `DELETE /v1/bots/{bot_id}/documents/{filename}`, `GET /v1/bots/{bot_id}/usage`, `GET /v1/widget/config`, `POST /v1/widget/chat`, `POST /v1/widget/chat/stream`

## CLI Commands

```text
/draw <prompt>    - Generate an image (saved in images/)
/read <path>      - Ingest a PDF into memory
/model <name>     - Switch LLM model
/list             - List all available models
/clear            - Clear current chat context
/wipe             - Wipe all vector memory
/help             - Show command guide
/quit             - Exit
```

## Running Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Currently **145 unit tests** covering security/path guards, private per-visitor web sandbox & directory/template/ZIP export, `ModelRouter` latency/task scoring & exponential cooldown backoff, modular installer/`doremon` CLI/hardware probe/doctor/widget auto-injector/`quick-bot`, provider adapters & native tool calling, env-var provider fallback, raw rate-limit header capture, multi-tenancy/BYOK encrypted keys/same-domain website crawler/SHA-256 dedup/guardrails/page-aware citations/bot doc upload & deletion/BM25 `strict_rag`/widget CORS/SSE streaming/pre-token failover, 4-tier PDF fallback & generation, BM25/RRF search, `TurnPlan` & tool validation, Coding Agent verification & rollback, SQLite persistence & migration, full-history preservation, memory summarization, feature-flag gating, image intent & VRAM optimization, and CLI events.

## License

See [LICENSE](LICENSE) for details.
