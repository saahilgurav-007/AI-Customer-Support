# Architecture — DMax Assistant

**DMax is a fictional store created for demonstration and software evaluation.**
- DMax is not a real commercial retailer.
- All store, customer, order, product, and ticket data is synthetic (see [docs/DEMO_DATA.md](docs/DEMO_DATA.md)).
- This project is **not deployed** and must not be represented as a production e-commerce service.

---

## 1. System Architecture Diagram

```mermaid
flowchart LR
    subgraph Client["Frontend (Next.js App Router)"]
        ChatUI["/ (ChatApp)"]
        StaffUI["/staff (StaffApp + AdminDocumentsPanel)"]
    end

    subgraph API["FastAPI Backend (backend/app/main.py)"]
        Auth["Auth & Traffic Control\n(auth.py, traffic.py)"]
        Security["Input/Output Guards\n(security.py)"]
        Handoff["Deterministic Handoff\n(handoff.py)"]
        ChatOrch["Chat Orchestration\n(routers/chat.py)"]
        StoreRouter["Verification & Actions\n(routers/store.py)"]
        StaffRouter["Staff & Documents API\n(routers/staff.py)"]
        Tools["Allowlisted Store Tools\n(store_tools.py)"]
        RAG["RAG Pipeline\n(rag/pipeline.py, retriever.py)"]
    end

    subgraph Storage["Local Persistence"]
        SQLite[("SQLite + Alembic\n(dmax_support.db)")]
        Qdrant[("Local Qdrant\n(data/qdrant)")]
    end

    subgraph External["External Service"]
        Gemini["Google Gemini API\n(google-genai: LLM + Embeddings)"]
    end

    ChatUI -->|"POST /api/session\nPOST /api/chat (SSE)"| Auth
    ChatUI -->|"POST /api/orders/verify\nPOST /api/actions/confirm|cancel"| StoreRouter
    StaffUI -->|"POST /api/staff/login\n/api/staff/tickets*\n/api/staff/audit\n/api/staff/documents*"| StaffRouter

    Auth --> Security --> Handoff
    Handoff -->|"Trigger (skips LLM)"| ChatOrch
    Handoff -->|"No trigger"| RAG
    RAG -->|"Embed query"| Gemini
    RAG -->|"Vector search"| Qdrant
    RAG -->|"Verify uploaded doc status"| SQLite
    RAG --> ChatOrch

    ChatOrch -->|"Stream + Tool specs"| Gemini
    ChatOrch <-->|"check_stock\nget_order_status\ncreate_support_ticket"| Tools
    Tools <--> SQLite
    ChatOrch -->|"Messages, UsageLog"| SQLite
    StoreRouter <--> SQLite
    StaffRouter <--> SQLite
    StaffRouter -->|"Approve / Revoke embeddings"| Gemini
    StaffRouter -->|"Upsert / Delete vectors"| Qdrant
```

### Diagram Explanation

1. **Customer Chat (`/`)**: Obtains an anonymous HMAC-SHA256 session token via `POST /api/session` and streams responses from `POST /api/chat` over Server-Sent Events (SSE). Order verification (`POST /api/orders/verify`) and ticket confirmation/cancellation (`POST /api/actions/confirm`, `/api/actions/cancel`) are handled out-of-band by `routers/store.py`.
2. **Deterministic Handoff vs. RAG + LLM**: `handoff.py` evaluates safety, legal, payment, account-change, explicit human-request, verification-lockout, and 2x-deflection rules before calling the LLM. Otherwise, `RagPipeline` embeds the redacted query via `GeminiEmbeddingProvider`, searches `LocalQdrantVectorStore`, verifies uploaded document approval in SQLite, and passes `<retrieved_context>` to `GeminiProvider` with intent-gated tool declarations (`check_stock`, `get_order_status`, `create_support_ticket`).
3. **Staff Portal (`/staff`)**: Authenticates via `POST /api/staff/login` (opaque SHA-256-hashed bearer tokens in `staff_sessions`) to manage tickets, view admin audit logs, and upload/approve/reject/revoke knowledge-base documents.

---

## 2. Frontend Structure (`frontend/src/`)

- **Routes (`frontend/src/app/`)**:
  - `page.tsx` (`/`): Renders `ChatApp`.
  - `staff/page.tsx` (`/staff`): Renders `StaffApp`.
  - `layout.tsx` & `globals.css` & `styles/tokens.css`: Global layout, theme tokens (`prefers-color-scheme`), and base styles.
- **Customer Components (`frontend/src/components/`)**:
  - `ChatApp.tsx`: Session lifecycle, SSE stream handling, `VerificationForm` and `PendingActionCard` state, retry/error handling.
  - `Header.tsx`, `MessageList.tsx`, `MessageBubble.tsx`, `ChatInput.tsx`, `SuggestionChips.tsx`, `TypingIndicator.tsx`, `VerificationForm.tsx`, `PendingActionCard.tsx`.
- **Staff Components**:
  - `StaffApp.tsx`: Staff login, ticket list/filter/status update UI, and admin-only `Audit Log` tab.
  - `AdminDocumentsPanel.tsx`: Admin-only `Documents` tab for uploading `.txt`/`.md` or pasted text, viewing plain-text content, and triggering approve/reject/revoke actions.
- **Client Libraries (`frontend/src/lib/`)**:
  - `api.ts`, `chatUi.ts`, `staffApi.ts`, `staffUi.ts`, `types.ts`.

---

## 3. Backend Structure & Initialization Sequence (`backend/app/`)

### Application Factory (`backend/app/main.py` — `create_app`)

On startup, `create_app()` executes in this order:
1. Configures structured JSON logging (`setup_logging()` in `logging_config.py`).
2. Loads `Settings` via `pydantic-settings` (`config.py`) and registers `GEMINI_API_KEY` and `SESSION_SECRET` with `register_secret()`.
3. Creates the SQLAlchemy engine (`create_db_engine`) with SQLite `PRAGMA foreign_keys=ON` and `PRAGMA journal_mode=WAL`, and runs Alembic migrations to `head` (`ensure_database_migrated`).
4. Generates a per-process `CANARY` token and loads versioned prompt templates from `backend/prompts/` via `load_system_prompt()` (`prompts.py`): `support_v5_nocontext.md`, `support_v5.md`, and `support_v10.md` (with `PROMPT_MODE=unified` defaulting to `support_v10.md`). *(Prompt file contents are intentionally excluded from documentation.)*
5. Initializes `GeminiProvider` (`llm/gemini.py`).
6. Opens `LocalQdrantVectorStore` (`rag/vector_store.py`) and `GeminiEmbeddingProvider`, catching `VectorStoreLockError` or open errors so the app can still start in degraded `no_context` mode; constructs `RagPipeline` (`rag/pipeline.py`).
7. Initializes `TrafficController` (`traffic.py`) with per-session/per-IP token buckets, `AsyncSlidingWindowLimiter` for generation (`GEMINI_RPM`) and embeddings (`GEMINI_EMBED_RPM`), `MAX_CONCURRENT_LLM_CALLS` semaphore, and `GLOBAL_DAILY_REQUEST_CAP`.
8. Registers CORS middleware (`expose_headers=["Retry-After"]`), `X-Request-ID` middleware, exception handlers, and routers (`health`, `session`, `chat`, `store`, `staff`).

### API Boundaries

- `GET /health` (`routers/health.py`) — Health status and `APP_NAME`.
- `POST /api/session` (`routers/session.py`) — Issues anonymous HMAC-SHA256 session token.
- `POST /api/chat` (`routers/chat.py`) — Authenticated SSE chat stream (`meta`, `queued`, `tool_status`, `needs_verification`, `pending_action`, `handoff`, `delta`, `sources`, `done`, `error`).
- `POST /api/orders/verify` (`routers/store.py`) — Verifies Order ID + 6-digit PIN and creates 30-minute `OrderVerification`.
- `POST /api/actions/confirm`, `POST /api/actions/cancel` (`routers/store.py`) — Atomic single-use confirmation/cancellation of signed `PendingAction` tokens.
- `POST /api/staff/login`, `POST /api/staff/logout`, `GET /api/staff/me`, `GET /api/staff/tickets`, `GET /api/staff/tickets/{ticket_id}`, `PATCH /api/staff/tickets/{ticket_id}/status`, `GET /api/staff/audit`, `POST /api/staff/documents`, `GET /api/staff/documents`, `GET /api/staff/documents/{doc_id}`, `POST /api/staff/documents/{doc_id}/approve`, `POST /api/staff/documents/{doc_id}/reject`, `POST /api/staff/documents/{doc_id}/revoke` (`routers/staff.py`).

---

## 4. Chat Execution Flow (`POST /api/chat`)

1. **Auth & Traffic Control**: Validates customer Bearer token (`require_active_session`), checks per-session and per-IP rate limits (`RATE_LIMIT_PER_MIN`), checks `client_message_id` idempotency (replaying cached assistant replies if present), checks `GLOBAL_DAILY_REQUEST_CAP` (Pacific Time day boundary in `usage_log`), and checks `SESSION_TOKEN_BUDGET`.
2. **Input Defense**: Flags prompt-injection patterns (`detect_injection`) and redacts PII (`redact_pii`) before persistence or retrieval.
3. **History & Handoff**: Loads conversation messages trimmed to `HISTORY_TOKEN_BUDGET`, wraps user messages in `<user_message>` tags, strips internal markup from prior assistant turns, and calls `evaluate_handoff()` (`handoff.py`). If triggered, skips the LLM, optionally retrieves safety guidance from RAG, emits `handoff` + `pending_action` SSE events (creating a `PendingAction` for a support ticket), and streams a fixed reply.
4. **RAG Retrieval (`rag/pipeline.py`, `rag/retriever.py`)**: Under `embed_limiter`, embeds the redacted query (`GeminiEmbeddingProvider`) and queries `LocalQdrantVectorStore` (`COSINE` distance, `RAG_TOP_K=6`). Applies lexical token/compound/alias/fuzzy boost (`RAG_LEXICAL_BOOST_PER_TOKEN=0.03`, `RAG_LEXICAL_BOOST_CAP=0.06`), verifies `uploaded_documents.status == 'approved'` in SQLite for any uploaded chunks, and selects `context` vs `no_context` based on `RAG_FLOOR_SCORE=0.65` and `RAG_NOISE_FLOOR=0.5696`.
5. **Model & Tool Loop (`llm/gemini.py`, `store_tools.py`)**:
   - Automatic function calling in `google-genai` is disabled (`AutomaticFunctionCallingConfig(disable=True)`).
   - `should_attach_tools()` attaches allowlisted tools (`check_stock`, `get_order_status`, `create_support_ticket`) only when intent patterns match or the session has a verified order / prior verification or ticket offer.
   - Tool execution enforces Pydantic schemas, parameterized SQLAlchemy queries, a 5 s per-tool timeout, `untrusted_data` wrapping, and a `MAX_TOOL_ROUNDS = 2` cap.
   - `GeminiProvider` enforces a 30 s per-chunk stall timeout and 90 s total stream timeout.
6. **Output Guards & Citation Filtering**:
   - `OutputGuard` aborts if the `CANARY` or verbatim system prompt text leaks.
   - `InternalMarkupSanitizer` strips internal delimiters (`<retrieved_context>`, `<source>`, `<user_message>`, `<contact_card>`, `[untrusted_data]`, `[instruction_warning]`, `NO_RELEVANT_DOCUMENTS`) across chunk boundaries.
   - `TicketClaimGuard` blocks any `DMX-T-######` ticket number not issued in or typed by the current session.
   - `sources` SSE event is emitted after generation with only the `[S#]` sources actually cited.

---

## 5. Database & Evaluation Infrastructure

- **Database (`backend/app/models.py`, `backend/alembic/versions/0001`–`0009`)**:
  - Tables: `sessions`, `conversations`, `messages`, `usage_log`, `documents`, `index_meta`, `products`, `orders`, `order_items`, `tickets` (with partial unique index `uq_tickets_active_order_category` when `order_id IS NOT NULL AND status NOT IN ('closed', 'resolved')`), `pending_actions`, `order_verifications`, `verification_attempts`, `staff_users`, `staff_sessions`, `staff_login_attempts`, `staff_audit_log`, `uploaded_documents`.
- **Evaluation Infrastructure (`eval/india_store/`)**:
  - `dataset.json`: 30 source-grounded cases across 8 categories.
  - `schema.json`: JSON Schema for case structure and provenance.
  - `grader.py`: `DeterministicSemanticGrader` checking required behaviours/facts, forbidden behaviours, prohibited courier names, secret/PIN leaks, and stock-count fabrication.
  - `runner.py` & `mocks.py`: Supports `--dry-run` (mocked) and `--limit` / `--live` execution with isolated temp DB/Qdrant copies.

---

## 6. Trust Boundaries, External Services & Known Limitations

- **External Services**: Google Gemini API (`generateContent` and `embedContent` via `google-genai`).
- **Trust Boundaries**:
  - User input, retrieved corpus/uploaded chunks, and tool outputs are treated as untrusted data.
  - Customer session tokens (HMAC-SHA256) and staff bearer tokens (opaque SHA-256 in `staff_sessions`) are strictly isolated.
  - Admin document approval gates unreviewed uploads, but cannot verify factual truth of admin-approved text.
- **Known Architectural Limitations**:
  - Embedded local Qdrant (`LocalQdrantVectorStore`) uses a single-process file lock; running `app.rag.ingest` while the backend server is running raises `VectorStoreLockError`, and the backend falls back to `no_context` mode if Qdrant is locked at startup.
  - Traffic limiters (`session_limiter`, `ip_limiter`, `AsyncSlidingWindowLimiter`, `MAX_CONCURRENT_LLM_CALLS`) are in-memory per process (suitable only for single-process local runs).
  - Support tickets with `order_id IS NULL` are not deduplicated by the partial unique index and are bounded only by the 3-tickets-per-session-per-hour limit.
