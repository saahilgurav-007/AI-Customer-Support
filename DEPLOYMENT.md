# Deployment & Local Setup — DMax Assistant

**DMax is a fictional store created for demonstration and software evaluation.**
- DMax is not a real commercial retailer.
- This project is **not deployed**. No cloud or production hosting environment exists.

---

## A. Local Development on Windows (PowerShell)

### 1. Prerequisites

- **OS**: Windows (PowerShell 5.1+ or PowerShell 7+)
- **Python**: Python 3.11+ (verified with Python `3.14.6` in `backend\.venv`)
- **Node.js & npm**: Node.js LTS + npm (used by `frontend/`)
- **Google Gemini API Key**: Required for live chat/embedding calls (not required for mocked `pytest`)
- **Note**: Docker and Redis are **not** used in this repository.

### 2. Repository Setup

```powershell
git clone <YOUR_REPO_URL>
cd "AI Customer Support"
```

### 3. Python Environment & Backend Dependencies

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 4. Environment Configuration

Copy `backend\.env.example` to `backend\.env`:

```powershell
Copy-Item .env.example .env
```

Edit `backend\.env` and set the required variables (use your own values; never commit secrets):

```env
GEMINI_API_KEY=YOUR_API_KEY_HERE
GEMINI_MODEL=YOUR_GEMINI_MODEL_HERE
SESSION_SECRET=YOUR_RANDOM_32_PLUS_CHAR_SECRET_HERE
```

Optional verification and model discovery (from `backend\`):

```powershell
.\.venv\Scripts\python.exe scripts/check_key.py
.\.venv\Scripts\python.exe scripts/list_models.py
```

### 5. Database Initialization, Synthetic Data & Corpus Ingestion

1. **Run Alembic migrations** (also runs automatically on FastAPI startup via `ensure_database_migrated`):
   ```powershell
   .\.venv\Scripts\python.exe -m alembic upgrade head
   ```
   Creates/updates `backend\data\dmax_support.db`.

2. **Seed synthetic store products and orders** (idempotent; writes demo IDs/PINs to `docs\DEMO_DATA.md`):
   ```powershell
   .\.venv\Scripts\python.exe -m app.tools.seed_data
   ```

3. **Ingest corpus into local Qdrant** (requires valid `GEMINI_API_KEY`; stop the backend server first so Qdrant storage is not locked):
   ```powershell
   .\.venv\Scripts\python.exe -m app.rag.ingest
   ```

4. **Create a staff account** (optional, for `/staff`; prompts interactively for password):
   ```powershell
   .\.venv\Scripts\python.exe -m app.tools.staff create --username agent1 --role agent
   ```
   Use `--role admin` for audit log and document review access.

### 6. Backend Startup

From `backend\`:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 3
```

### 7. Frontend Dependencies & Startup

In a second terminal, from `frontend\`:

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Optional `frontend\.env.local`:
```env
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
NEXT_PUBLIC_APP_NAME=DMax Assistant
```

### 8. Local Access URLs

- **Customer Chat**: `http://localhost:3000`
- **Staff Portal**: `http://localhost:3000/staff`
- **Backend API / Health**: `http://127.0.0.1:8000/health`

### 9. Troubleshooting Common Startup Problems

- **`.env.txt` instead of `.env`**: Windows File Explorer may hide extensions. `backend/app/config.py` (`check_env_txt_mistake`) raises a clear `ValueError` if `.env.txt` exists beside `.env.example` without `.env`. Rename `.env.txt` to `.env`.
- **Qdrant local lock error (`VectorStoreLockError`)**: Embedded Qdrant (`backend/data/qdrant`) allows only one process at a time. Stop `uvicorn` before running `python -m app.rag.ingest`. If locked at startup, the backend logs a warning and falls back to `no_context` mode.
- **PowerShell blocks `npm.ps1`**: Use `npm.cmd` and `npx.cmd` instead of `npm` / `npx`.
- **Missing `GEMINI_MODEL`**: `Settings` intentionally has no default for `GEMINI_MODEL`. Run `scripts/list_models.py` and set `GEMINI_MODEL` in `backend\.env`.

---

## B. FUTURE HOSTING PLAN — NOT IMPLEMENTED

> **FUTURE HOSTING PLAN — NOT IMPLEMENTED**
> - No cloud deployment has been completed.
> - No production hosting environment exists.
> - No production deployment has been verified.
> Everything below is a **PLANNED** proposal only.

1. **Hosting Architecture (PLANNED)**: Separate frontend static/SSR hosting from a containerized FastAPI backend behind an HTTPS reverse proxy/load balancer.
2. **Backend Hosting (PLANNED)**: Managed container service (e.g., Cloud Run, ECS, or App Runner) running Uvicorn/Gunicorn workers with health checks on `GET /health`.
3. **Frontend Hosting (PLANNED)**: Managed Next.js host (e.g., Vercel or Cloud Run) configured with `NEXT_PUBLIC_API_BASE_URL` pointing to the HTTPS backend origin.
4. **Managed Database (PLANNED)**: Migrate from local SQLite (`dmax_support.db`) to a managed PostgreSQL instance; verify Alembic migrations (`0001`–`0009`, especially SQLite-specific partial index `uq_tickets_active_order_category` in `0009`) for PostgreSQL compatibility.
5. **Vector-Store Persistence (PLANNED)**: Replace embedded `LocalQdrantVectorStore` (`backend/data/qdrant`) with a managed Qdrant Cloud cluster or dedicated Qdrant service so multiple backend workers can share the index without file locks.
6. **Secret Management (PLANNED)**: Store `GEMINI_API_KEY`, `SESSION_SECRET`, and database credentials in a cloud secret manager (e.g., GCP Secret Manager or AWS Secrets Manager) rather than `.env` files.
7. **HTTPS and Domain (PLANNED)**: Enforce TLS/HTTPS termination at the load balancer/CDN, configure strict `ALLOWED_ORIGINS`, and add security headers (CSP, HSTS).
8. **Authentication and Access Controls (PLANNED)**: Review staff token storage (`HttpOnly; SameSite=Strict` cookies with CSRF protection vs `sessionStorage`), add per-IP rate limiting on `/api/orders/verify`, and replace in-memory rate limiters with a shared store (e.g., Redis).
9. **Logging and Monitoring (PLANNED)**: Ship structured JSON logs (`app.main`, `app.latency`) to centralized log aggregation with alerting on 5xx errors, 429 spikes, and provider timeouts.
10. **Backups and Recovery (PLANNED)**: Automated daily snapshots for managed PostgreSQL and Qdrant collections, with tested restore procedures.
11. **CI/CD (PLANNED)**: Automated pipeline running `pytest`, `npm run lint`, `npm run typecheck`, `npm run build`, secret scanning (`scripts/check_no_secrets.py`), and staging smoke checks before promotion.
12. **Security and Load Testing (PLANNED)**: Independent security audit, dependency vulnerability scanning, and load/latency benchmarking before any public traffic.
