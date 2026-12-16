# Technology Stack — DMax Assistant

**DMax is a fictional store created for demonstration and software evaluation.**
All dependencies listed below are verified from repository dependency files and source code. Declared version ranges are distinguished from installed/locked versions observed in the workspace.

---

## 1. Frontend

| Category | Technology | Declared Version (`frontend/package.json`) | Locked Version (`frontend/package-lock.json`) | Purpose & Source Reference |
|---|---|---|---|---|
| Frontend Framework | Next.js (App Router) | `^15.3.0` | `15.5.29` | Page routing (`/`, `/staff`), React rendering, production build (`frontend/src/app/`, `frontend/next.config.ts`) |
| UI Library | React / React DOM | `^19.1.0` | `19.3.1` | Component UI for customer chat and staff portal (`frontend/src/components/`) |
| Frontend Language | TypeScript | `^5.8.2` | `5.9.3` | Static typing (`frontend/tsconfig.json`, `frontend/src/**/*.ts*`) |
| Styling / UI | Tailwind CSS + `@tailwindcss/postcss` | `^4.1.0` | `4.3.5` | Utility styling paired with CSS custom properties (`frontend/src/app/globals.css`, `frontend/src/styles/tokens.css`) |

### Frontend Development & Build Tools

| Category | Technology | Declared Version (`frontend/package.json`) | Locked Version (`frontend/package-lock.json`) | Purpose & Notes |
|---|---|---|---|---|
| Build Tool | `next build` (Next.js CLI) | `^15.3.0` | `15.5.29` | Compiles production bundle and runs Next.js build-time type/lint checks |
| Linting (configured) | ESLint + `eslint-config-next` | `^9.24.0` / `^15.3.0` | `9.39.5` / `15.5.29` | Configured in `frontend/eslint.config.mjs` (`npm.cmd run lint`); standalone script was not run in this verification pass |
| Type Checking (configured) | `tsc --noEmit` | `^5.8.2` | `5.9.3` | Configured in `frontend/package.json` (`npm.cmd run typecheck`); standalone script was not run in this verification pass |
| Type Definitions | `@types/node`, `@types/react`, `@types/react-dom` | `^22.14.0`, `^19.1.0`, `^19.1.0` | `22.20.7`, `19.3.3`, `19.3.0` | TypeScript definitions for Node and React |
| Frontend Testing | Node.js built-in test runner (`node --test`) | — | — | Unit/static invariant tests in `frontend/scripts/chat-ui.test.mjs` and `frontend/scripts/staff-ui.test.mjs` (no browser test framework such as Playwright/Cypress is installed) |
| Accessibility Helper | `check-contrast.mjs` | — | — | Custom Node script checking WCAG contrast ratios on `tokens.css` (`frontend/scripts/check-contrast.mjs`) |

---

## 2. Backend

| Category | Technology | Declared Version (`backend/requirements.txt`) | Installed Version (`backend/.venv`) | Purpose & Source Reference |
|---|---|---|---|---|
| Backend Language | Python | `3.11+` (per `README.md`) | `3.14.6` | Backend runtime (`backend/.venv/Scripts/python.exe`) |
| Backend Framework | FastAPI | `>=0.115.0` | `0.165.2` | HTTP/SSE API, dependency injection, OpenAPI/Pydantic integration (`backend/app/main.py`, `backend/app/routers/`) |
| ASGI Server | Uvicorn | `>=0.32.0` | `0.55.0` | Local ASGI server (`uvicorn app.main:app`) |
| Configuration | `pydantic-settings` + `python-dotenv` | `>=2.6.0`, `>=1.0.1` | `2.16.4`, `1.2.4` | Typed `.env` loading and validation (`backend/app/config.py`) |
| Database | SQLite | Python stdlib `sqlite3` | — | File-backed relational store (`backend/data/dmax_support.db`, WAL mode + foreign keys) |
| ORM / Migrations | SQLAlchemy + Alembic | `>=2.0.36`, `>=1.14.0` | `2.1.10`, `1.20.1` | ORM models (`backend/app/models.py`) and schema migrations `0001`–`0009` (`backend/alembic/versions/`) |
| AI / Model Provider | Google Gemini via `google-genai` | `>=1.0.0` | `3.7.0` | Streaming chat generation and function calling (`backend/app/llm/gemini.py`) |
| Embedding Technology | `gemini-embedding-001` (via `google-genai`) | `>=1.0.0` | `3.7.0` | 768-dim L2-normalized query and document embeddings (`GeminiEmbeddingProvider` in `backend/app/llm/gemini.py`) |
| Vector Database / Store | Qdrant (`qdrant-client`, embedded local mode) | `>=1.20.0` | `1.20.0` | Local filesystem vector storage (`LocalQdrantVectorStore` in `backend/app/rag/vector_store.py`) |
| Authentication & Crypto | Python stdlib (`hashlib`, `hmac`, `secrets`, `base64`) | Python stdlib | — | HMAC-SHA256 customer session/action tokens, `scrypt` PIN/password hashing, SHA-256 opaque staff tokens (`backend/app/security.py`, `backend/app/auth.py`) |
| HTTP Client | `httpx` | `>=0.27.0` | `0.29.0` | TestClient transport and CLI/eval HTTP requests (`backend/app/tools/measure_latency.py`, `backend/tests/`) |
| Testing Framework | `pytest` | `>=8.3.0` | `9.2.0` | Backend automated test suite (`backend/tests/`) |

---

## 3. Verification & Evaluation Tools (Repository Scripts)

- **Secret scanner**: `scripts/check_no_secrets.py` (scans tracked files and staged diffs for key/secret patterns).
- **Dataset validator**: `backend/app/tools/validate_india_eval.py` (validates `eval/india_store/dataset.json` against `eval/india_store/schema.json`).
- **Evaluation runner**: `eval/india_store/runner.py` and `eval/india_store/grader.py` (supports `--dry-run` mocked runs and `--live` runs).
- **Admin / Utility CLIs**: `backend/app/tools/seed_data.py`, `backend/app/tools/staff.py`, `backend/app/tools/tickets.py`, `backend/app/tools/stats.py`, `backend/scripts/check_key.py`, `backend/scripts/list_models.py`.
