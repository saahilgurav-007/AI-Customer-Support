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

Edit `backend\.env` and set at least:
- `GEMINI_API_KEY` — your Google AI Studio Gemini API key
- `SESSION_SECRET` — a long random string (e.g. `python -c "import secrets; print(secrets.token_urlsafe(32))"`)
- `DATABASE_URL=sqlite:///./dmax_support.db`
- `ALLOWED_ORIGINS=http://localhost:3000`
- `APP_NAME=DMax Assistant`
- `COMPANY_NAME=DMax`

Discover available Gemini models and set `GEMINI_MODEL` (prefer a Flash-Lite model):

```powershell
python scripts/list_models.py
```

Run database migrations:

```powershell
alembic upgrade head
```

Start the backend server:

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Check today's usage stats:

```powershell
python -m app.tools.stats
```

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
npm.cmd run build
```
