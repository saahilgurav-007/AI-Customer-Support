# DMax Assistant

**DMax is a fictional store created for demonstration and software evaluation.**

- DMax is not a real commercial retailer.
- All store, customer, order, product, and ticket data is synthetic.
- This project is **not deployed** and must not be represented as a production e-commerce service.
- Demonstration records are documented in [docs/DEMO_DATA.md](docs/DEMO_DATA.md).
- No real customer information should be used in demonstrations.

**Status: Not deployed. Demonstration and evaluation project.**

---

## A. Project Overview

DMax Assistant is a local-first AI customer support web application and staff portal for the fictional **DMax** online electronics store (localized for Indian Rupee `INR` / `₹` pricing, `Asia/Kolkata` `IST` dates, and synthetic carriers).

### Intended Users and Use Cases

- **Customers / Evaluators (`/`)**: Ask product, policy, and troubleshooting questions; check product stock; verify synthetic orders using an Order ID and 6-digit PIN; and confirm support ticket creation or human-support handoffs.
- **Support Staff (`agent` role on `/staff`)**: Sign in to view, filter, and update support ticket statuses (`open`, `in_progress`, `resolved`, `closed`).
- **Administrators (`admin` role on `/staff`)**: Perform all agent actions, inspect the staff audit log, and upload, inspect, approve, reject, or revoke custom knowledge-base documents.

---

## B. Current Feature Overview

| Feature Area | Implementation Status | Verification Status | Notes |
|---|---|---|---|
| Customer-facing chat (`/`) | **IMPLEMENTED** | **TESTED** (mocked backend SSE + Node UI tests) | Streaming SSE chat with citation rendering (`[S#]`), suggestion chips, and retry/error banners (`frontend/src/components/ChatApp.tsx`, `backend/app/routers/chat.py`). |
| Product information & stock check | **IMPLEMENTED** | **TESTED** (mocked `pytest`) | Allowlisted `check_stock` tool queries SQLite `products` table (`backend/app/store_tools.py`). |
| Order lookup & PIN verification | **IMPLEMENTED** | **TESTED** (mocked `pytest` + Node UI tests) | Inline `VerificationForm` posts to `POST /api/orders/verify`; salted `scrypt` + `hmac.compare_digest`, 5 attempts/15 min per session, 10 failures/h per order, 30-minute session-bound `OrderVerification` (`backend/app/routers/store.py`). |
| Order status handling & overdue detection | **IMPLEMENTED** | **TESTED** (mocked `pytest`) | `get_order_status` requires active session `OrderVerification` and computes `overdue` in `Asia/Kolkata` (`backend/app/store_tools.py`). |
| Support tickets & deterministic handoff | **IMPLEMENTED** | **TESTED** (mocked `pytest` + Node UI tests) | `handoff.py` routes safety, legal, payment, account, explicit human, lockout, and 2x-deflection turns without an LLM call; `PendingActionCard` confirms via `POST /api/actions/confirm`. |
| Staff dashboard (`/staff`) | **IMPLEMENTED** | **TESTED** (mocked `pytest` + Node UI tests) | Login, ticket list/filter/status updates, and admin-only audit log (`frontend/src/components/StaffApp.tsx`, `backend/app/routers/staff.py`). |
| Staff document review (`Documents` tab) | **IMPLEMENTED** | **PARTIALLY TESTED** (backend `pytest` + Node unit tests; **NOT TESTED** in browser) | Admin-only upload, view, approve, reject, and revoke (`AdminDocumentsPanel.tsx`). Approve/reject/revoke buttons have not been browser-tested. |
| RAG retrieval & ingestion | **IMPLEMENTED** | **TESTED** (mocked `pytest`) | Local embedded Qdrant (`LocalQdrantVectorStore`) + `GeminiEmbeddingProvider`, floor gating, lexical boost, and DB-gated approved uploads (`backend/app/rag/`). |
| Authentication & authorization | **IMPLEMENTED** | **TESTED** (mocked `pytest`) | Customer HMAC-SHA256 anonymous session tokens (`POST /api/session`) isolated from staff opaque SHA-256-hashed bearer tokens (`POST /api/staff/login`) with `agent`/`admin` RBAC. |
| Database persistence | **IMPLEMENTED** | **TESTED** (mocked `pytest`) | SQLite with SQLAlchemy 2 ORM and Alembic migrations `0001`–`0009` (`backend/app/models.py`, `backend/alembic/versions/`). |

---

## C. Architecture Overview

DMax Assistant uses a decoupled Next.js frontend and FastAPI backend running locally without Docker or Redis:

- **Frontend (`frontend/`)**: Next.js App Router (React + TypeScript + Tailwind CSS) serving `/` (customer chat) and `/staff` (staff portal). Communicates with the backend via REST and Server-Sent Events (SSE).
- **Backend (`backend/`)**: FastAPI application (`app/main.py`) handling session/staff auth, per-session and per-IP rate limiting, PII redaction, prompt-injection flagging, deterministic handoffs (`app/handoff.py`), RAG orchestration (`app/rag/pipeline.py`), intent-gated tool calling (`app/store_tools.py`), and output guards (`OutputGuard`, `InternalMarkupSanitizer`, `TicketClaimGuard`).
- **Data Storage**: SQLite (`backend/data/dmax_support.db`) managed via SQLAlchemy 2 and Alembic; embedded local Qdrant (`backend/data/qdrant`) for vector storage.
- **Model & Embedding Integration**: `google-genai` SDK via `GeminiProvider` and `GeminiEmbeddingProvider` (`backend/app/llm/gemini.py`).

For full details, see:
- [ARCHITECTURE.md](ARCHITECTURE.md)
- [TECH_STACK.md](TECH_STACK.md)
- [SECURITY.md](SECURITY.md)
- [TEST_REPORT.md](TEST_REPORT.md)
- [DEPLOYMENT.md](DEPLOYMENT.md)
- [ROADMAP.md](ROADMAP.md)

---

## D. Technology Overview

- **Frontend**: Next.js (`^15.3.0` declared, `15.5.29` locked), React (`^19.1.0` declared, `19.3.1` locked), TypeScript (`^5.8.2` declared, `5.9.3` locked), Tailwind CSS (`^4.1.0` declared, `4.3.5` locked).
- **Backend**: Python (`3.14.6` in `.venv`), FastAPI (`>=0.115.0` declared, `0.165.2` installed), Uvicorn (`>=0.32.0` declared, `0.55.0` installed), Pydantic Settings (`>=2.6.0` declared, `2.16.4` installed).
- **Database & Vector Store**: SQLite, SQLAlchemy (`>=2.0.36` declared, `2.1.10` installed), Alembic (`>=1.14.0` declared, `1.20.1` installed), `qdrant-client` (`>=1.20.0` declared, `1.20.0` installed).
- **AI / Embeddings**: `google-genai` (`>=1.0.0` declared, `3.7.0` installed).
- **Testing**: `pytest` (`>=8.3.0` declared, `9.2.0` installed) for backend; Node.js built-in test runner (`node --test`) for frontend helper/static checks.

---

## E. Local Setup (Windows PowerShell)

### 1. Backend Setup

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `backend\.env` and configure the required variables (never commit real secrets):

```env
GEMINI_API_KEY=YOUR_API_KEY_HERE
GEMINI_MODEL=YOUR_GEMINI_MODEL_HERE
SESSION_SECRET=YOUR_RANDOM_32_PLUS_CHAR_SECRET_HERE
```

Optional verification and model discovery scripts (run from `backend\`):

```powershell
.\.venv\Scripts\python.exe scripts/check_key.py
.\.venv\Scripts\python.exe scripts/list_models.py
```

Initialize/migrate the database, seed synthetic store data, and (when `GEMINI_API_KEY` is configured) ingest the corpus into local Qdrant:

```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m app.tools.seed_data
.\.venv\Scripts\python.exe -m app.rag.ingest
```

Create a local staff account if using `/staff` (prompts interactively for password):

```powershell
.\.venv\Scripts\python.exe -m app.tools.staff create --username agent1 --role agent
```

Start the backend server on `http://127.0.0.1:8000`:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 3
```

### 2. Frontend Setup

If PowerShell blocks `npm.ps1`, use `npm.cmd`:

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Open `http://localhost:3000` for customer chat or `http://localhost:3000/staff` for the staff portal.

Optional frontend environment variables (`frontend\.env.local`):
- `NEXT_PUBLIC_API_BASE_URL=http://localhost:8000`
- `NEXT_PUBLIC_APP_NAME=DMax Assistant`

See [DEPLOYMENT.md](DEPLOYMENT.md) for full local setup details and troubleshooting.

---

## F. Testing

### Backend Test Suite (Mocked Provider)

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

Latest verified run: **254 passed, 1 skipped** (`test_live_gemini_smoke` skipped when `RUN_LIVE` is unset), exit code `0`.

### Frontend Build & Unit Checks

Production build verification (distinguish from a browser test suite):

```powershell
cd frontend
npm.cmd run build
```

Frontend Node unit/static tests (does not launch a browser):

```powershell
cd frontend
node --test scripts/chat-ui.test.mjs scripts/staff-ui.test.mjs
```

See [TEST_REPORT.md](TEST_REPORT.md) for raw outputs, dataset details, and testing limitations.

---

## G. Demo Data

All synthetic products, order IDs, and 6-digit demo PINs are documented in [docs/DEMO_DATA.md](docs/DEMO_DATA.md). Do not copy demo PINs or credentials into other documentation or use real customer data.

---

## H. Project Status

`Status: Not deployed. Demonstration and evaluation project.`

---

## I. Not Tested / Known Limitations

1. Responsive layout has not been checked at 360 px width.
2. Dark mode has not been tested.
3. Keyboard-only accessibility and navigation have not been tested.
4. Offline behaviour has not been tested.
5. Staff document screen approve, reject and revoke buttons have not been browser-tested.
6. Support tickets without an order ID can be duplicated. The current limit is three tickets per session per hour. (This is a per-session rate limit, not deduplication or guaranteed duplicate prevention.)
7. Order replies take approximately 7–8 seconds in two sampled runs. Most of the measured latency is attributed to Gemini model calls. This is a small sample, not a general performance guarantee.
8. No linters or type checkers have been run beyond the frontend build.
