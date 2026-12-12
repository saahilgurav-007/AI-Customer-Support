# DMax Assistant (Phase 1)

AI customer support web chat assistant for **DMax**, a fictional B2C online electronics store (portfolio project, synthetic data only).

> **Note:** Phase 1 implements the foundation: signed anonymous session tokens, basic AI streaming via Gemini (`google-genai`), traffic control, PII redaction, prompt injection defense, output guard, SQLite + Alembic persistence, and a mobile-first Next.js chat UI. Phase 2+ features (RAG, Qdrant, human handoff, real auth) are intentionally excluded.

---

## Tech Stack

- **Backend:** Python 3.11+, FastAPI, `google-genai` SDK, SQLAlchemy 2 + SQLite + Alembic, `pydantic-settings`, `pytest`
- **Frontend:** Next.js App Router, React, TypeScript, Tailwind CSS + semantic CSS variables (`src/styles/tokens.css`)

---

## Windows Setup (PowerShell)

### 1. Backend Setup

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `backend\.env` from `backend\.env.example`:

```powershell
Copy-Item .env.example .env
```

> **Windows Tip (Show File Extensions):** In Windows File Explorer, open **View → Show → File name extensions** (or **View → File name extensions** on Windows 10) so you don't accidentally save the file as `.env.txt`. The backend will fail with a clear error if `.env.txt` exists beside `.env.example` and `.env` is missing.

Edit `backend\.env` and set at least:
- `GEMINI_API_KEY` — your Google AI Studio Gemini API key (can start with `AQ.` or `AIza`). Get one in [Google AI Studio](https://aistudio.google.com/apikey), click **Copy key**, and paste it without quotes or spaces.
- `SESSION_SECRET` — a random secret at least 32 characters long (e.g. `python -c "import secrets; print(secrets.token_urlsafe(32))"`)
- `GEMINI_MODEL` — discovered via `list_models.py` below (prefer a Flash-Lite model)

Verify your API key with one minimal call (`OK` / category, length, and key type — never prints the key):

```powershell
python scripts/check_key.py
```

Discover available Gemini models and set `GEMINI_MODEL` in `backend\.env`:

```powershell
python scripts/list_models.py
```

### Database Creation & Migrations

The backend automatically creates `backend/data/` and runs Alembic migrations on first startup if the database schema is not initialized yet. You can also run migrations manually from `backend\`:

```powershell
alembic upgrade head
```

Both the FastAPI app and Alembic resolve `DATABASE_URL` to the exact same absolute path (`backend/data/dmax_support.db` by default) regardless of working directory.

Start the backend server:

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 3
```

Check today's usage stats:

```powershell
python -m app.tools.stats
```

Scan tracked files and staged changes for accidental secrets before committing (from repo root):

```powershell
.\backend\.venv\Scripts\python.exe scripts/check_no_secrets.py
```

### Effective Defaults

| Setting | Default | Notes |
|---|---|---|
| `RATE_LIMIT_PER_MIN` | `15` | Per-session and per-IP token bucket capacity/refill per minute |
| `GLOBAL_DAILY_REQUEST_CAP` | `500` | Persisted in `usage_log` (resets midnight PT); **must be set below the Gemini free-tier daily limit shown in AI Studio** |
| `SESSION_TOKEN_BUDGET` | `30000` | Max input + output tokens per anonymous session |
| `SESSION_TTL_MINUTES` | `60` | Signed session token lifetime (`1`–`1440`) |
| `MAX_CONCURRENT_LLM_CALLS` | `3` | Async semaphore limit for concurrent Gemini streams |
| `HISTORY_TOKEN_BUDGET` | `4000` | Max conversation history tokens sent per request |
| `ALLOWED_ORIGINS` | `http://localhost:3000` | CORS allowed origins (comma-separated or JSON array) |
| `APP_NAME` | `DMax Assistant` | Assistant display name |
| `COMPANY_NAME` | `DMax` | Store name used in system prompt and fallbacks |

### 2. Frontend Setup

If PowerShell blocks `npm.ps1`, use `npm.cmd` and `npx.cmd`:

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Open [http://localhost:3000](http://localhost:3000).

Optional frontend env vars (`frontend\.env.local`):
- `NEXT_PUBLIC_API_BASE_URL=http://localhost:8000`
- `NEXT_PUBLIC_APP_NAME=DMax Assistant`

### Demoing Store, Verification & Escalation Flows

1. Seed synthetic store data (idempotent; writes fictional order IDs & 6-digit PINs to `docs/DEMO_DATA.md`):
   ```powershell
   cd backend; .\.venv\Scripts\python.exe -m app.tools.seed_data; cd ..
   ```
2. Start the backend (`uvicorn app.main:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 3`) and frontend (`cd frontend; npm.cmd run dev`), then open [http://localhost:3000](http://localhost:3000).
3. Try the Phase 3A/3B flows using fictional items/orders from `docs/DEMO_DATA.md`:
   - **Stock check**: `"Is the DMax TitanCell 20000mAh Power Bank in stock?"` (shows `"Checking stock..."` indicator, returns live DB stock/restock ETA).
   - **Verified order lookup**: `"What is the status of order DMX-100001?"` -> opens the inline verification form (`needs_verification`) -> enter `DMX-100001` and its 6-digit PIN from `docs/DEMO_DATA.md` -> form clears PIN, closes, and sends `"Please check the status of order DMX-100001."` -> returns status from `get_order_status`.
   - **Handoff & ticket confirmation**: Click the `"Talk to a person"` chip (or ask `"I was charged twice for my order"` / safety triggers) -> displays empathetic lead-in and confirmation card (`Confirm` / `Cancel`) -> confirming displays the created `DMX-T-XXXXXX` ticket ID.
   - **Admin ticket inspection**: `cd backend; .\.venv\Scripts\python.exe -m app.tools.tickets list`.

### Staff Portal (`/staff`)

1. Create a staff account from `backend\` (interactive password prompt):
   ```powershell
   cd backend; .\.venv\Scripts\python.exe -m app.tools.staff create --username agent1 --role agent; cd ..
   ```
   (Use `--role admin` for an administrator account that can also view the Audit Log.)
2. Start the backend (`uvicorn app.main:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 3`) and frontend (`cd frontend; npm.cmd run dev`).
3. Open [http://localhost:3000/staff](http://localhost:3000/staff) and sign in to filter tickets, inspect details, update ticket statuses, and (for admins) review the staff audit log.

---

## Testing

### Backend (Mocked Provider)

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

### Backend (Live Smoke Test)

```powershell
cd backend
$env:RUN_LIVE="1"
.\.venv\Scripts\python.exe -m pytest tests/test_live_smoke.py -v
```

### Frontend Verification

```powershell
cd frontend
npm.cmd run lint
npm.cmd run typecheck
npm.cmd run check-contrast
node --test scripts/chat-ui.test.mjs scripts/staff-ui.test.mjs
npm.cmd run build
```
