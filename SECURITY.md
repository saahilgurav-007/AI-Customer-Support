# Security Documentation — DMax Assistant

**DMax is a fictional store created for demonstration and software evaluation.**
- DMax is not a real commercial retailer.
- This project is **not deployed** and has **not undergone a production security audit**.
- Do not claim or assume this system is production-secure solely because security controls exist in code.

---

## A. Data Classification

- All store, customer, order, product, and support ticket data in DMax is **synthetic demonstration data** (`backend/app/tools/seed_data.py`, `docs/DEMO_DATA.md`).
- The `orders` table stores no customer emails, phone numbers, or street addresses (`backend/app/models.py`).
- No real customer PII, real payment credentials, or real orders should be entered into demonstrations.

---

## B. Authentication

DMax implements two strictly isolated authentication mechanisms (`backend/app/auth.py`, `backend/app/security.py`):

1. **Customer Anonymous Sessions (`POST /api/session`)**:
   - Issues an HMAC-SHA256 signed token (`base64url(payload).base64url(sig)`) containing `sid` (UUID) and `exp` (`SESSION_TTL_MINUTES`, default `60`, range `1`–`1440`), signed with `SESSION_SECRET`.
   - `require_active_session()` verifies the signature with `hmac.compare_digest`, checks token expiry, and confirms the corresponding `SessionRecord` exists and has not expired in SQLite.
2. **Staff Sessions (`POST /api/staff/login`)**:
   - Staff accounts (`staff_users`) have no default seeded users; accounts are created locally via `python -m app.tools.staff create` using interactive `getpass.getpass()`.
   - Passwords are salted (16-byte random salt) and hashed with `hashlib.scrypt` (`n=16384, r=8, p=5, dklen=32`), storing parameters with the hash, and verified with `hmac.compare_digest`.
   - Login issues a high-entropy opaque bearer token (`dmax_staff_<urlsafe_32_bytes>`) with an **8-hour** TTL (`STAFF_SESSION_TTL_HOURS = 8`). Only the SHA-256 hex digest (`token_hash`) is stored in `staff_sessions`.
   - `POST /api/staff/logout` sets `revoked_at`; disabling a user revokes all active sessions.
   - **Token Isolation**: Customer endpoints accept only HMAC-signed customer tokens; staff endpoints accept only SHA-256-hashed opaque staff tokens (`401` otherwise).

---

## C. Authorization

- **Customer Data Scoping**: Conversations, `OrderVerification`, `PendingAction`, and `Ticket` creation/confirmation are scoped to the authenticated `session_id`. Cross-session order verification or action confirmation is rejected (`403` / `404`).
- **Staff Deny-by-Default RBAC (`require_staff_role`)**:
  - `agent` and `admin` roles: `/api/staff/me`, `/api/staff/logout`, `/api/staff/tickets`, `/api/staff/tickets/{ticket_id}`, `/api/staff/tickets/{ticket_id}/status`.
  - `admin` role only: `/api/staff/audit` and all `/api/staff/documents*` endpoints (`403 Insufficient permissions` for `agent`).
  - Frontend tab hiding in `StaffApp.tsx` is purely presentational; the backend enforces all role checks.

---

## D. PIN Protection

Order lookups (`get_order_status`) require an active session-scoped `OrderVerification` record (`backend/app/routers/store.py`, `backend/app/store_tools.py`):

- **Hashing & Storage**: 6-digit order PINs are salted (16-byte salt) and hashed with `hashlib.scrypt` (`n=16384, r=8, p=1, dklen=32` in production; `tests/conftest.py` lowers `_SCRYPT_N` to `256` during `pytest` only). Plaintext PINs are not stored in the `orders` table.
- **Constant-Time Comparison & Enumeration Defense**: `POST /api/orders/verify` compares hashes via `hmac.compare_digest`. When an `order_id` does not exist, it executes a dummy `scrypt` verification, adds uniform random jitter (`50–150 ms` in production), records a `VerificationAttempt` row, and returns a generic `401` (`"Invalid order ID or PIN."`).
- **Rate Limits & Lockouts**:
  - **5 attempts per 15 minutes per session** (`429`, `Retry-After: 900`).
  - **10 failures per hour per order ID** (`429`, `Retry-After: 3600`).
  - Successful verification grants a **30-minute** session-bound `OrderVerification` (`ORDER_VERIFICATION_TTL_MINUTES = 30`).
- **In-Chat Redaction**: `redact_pii()` blanks digit runs following `pin`, `otp`, `cvv`, or `password` before persistence or logging.

---

## E. Secret Management

- Required secrets (`GEMINI_API_KEY`, `SESSION_SECRET`) are loaded from environment variables or `backend/.env` via `pydantic-settings` (`backend/app/config.py`). `backend/.env` is gitignored.
- `register_secret()` registers `GEMINI_API_KEY` and `SESSION_SECRET` for exact-match redaction (`[REDACTED_SECRET]`) in `SecretRedactingFilter` (`logging_config.py`) and `sanitize_error_text()` (`security.py`), alongside regex scrubbing for `AIza...` and `AQ....` key patterns.
- `scripts/check_no_secrets.py` scans tracked files and staged diffs for key/secret patterns before commits.

---

## F. API Security

- **CORS (`backend/app/main.py`)**: Restricted to `ALLOWED_ORIGINS` (default `http://localhost:3000`), `allow_credentials=False`, methods `GET`, `POST`, `PATCH`, `OPTIONS`, headers `Authorization`, `Content-Type`, exposing `Retry-After`.
- **Input Validation**: Pydantic models enforce field lengths, `DMX-######` order ID format, `client_message_id` non-empty checks, and strict tool argument validation (`ALLOWED_TOOLS = frozenset({"check_stock", "get_order_status", "create_support_ticket"})`).
- **Prompt Injection & Output Guards (`security.py`, `routers/chat.py`)**:
  - User messages are wrapped in `<user_message>` with tag escaping (`wrap_user_message`); retrieved context is XML-escaped (`escape_context_text`); tool results are wrapped as `untrusted_data`.
  - `OutputGuard` aborts streams if the per-process `CANARY` or verbatim system prompt appears.
  - `InternalMarkupSanitizer` strips internal delimiters (`<retrieved_context>`, `<source>`, `<user_message>`, `<contact_card>`, `[untrusted_data]`, `[instruction_warning]`, `NO_RELEVANT_DOCUMENTS`) across streaming chunks.
  - `TicketClaimGuard` blocks unverified/fabricated `DMX-T-######` ticket numbers from model output.
- **Confirmation Tokens (`/api/actions/confirm`, `/api/actions/cancel`)**: HMAC-SHA256 signed, `session_id`-bound, 10-minute TTL (`PENDING_ACTION_TTL_MINUTES = 10`), redeemed via atomic conditional `UPDATE pending_actions SET used_at = :now WHERE token_id = :tid AND session_id = :sid AND used_at IS NULL` (`409` on replay).
- **Traffic Limits**: Per-session and per-IP token buckets (`RATE_LIMIT_PER_MIN`, default `6`), `GLOBAL_DAILY_REQUEST_CAP` (default `500` in `usage_log`), `SESSION_TOKEN_BUDGET` (default `30000`), `MAX_CONCURRENT_LLM_CALLS` (default `3`), and `MAX_TICKETS_PER_SESSION_PER_HOUR = 3`.
- **Staff Login Lockout**: `5` failed attempts per 15 minutes per account and `10` failed attempts per 15 minutes per IP (`429`, `Retry-After: 900`), plus dummy `scrypt` and `50–150 ms` failure jitter.

---

## G. Staff Operations & Document Lifecycle

- **Admin Document Endpoints (`/api/staff/documents*`)**:
  - Restricted to `admin` role (`401`/`403` otherwise).
  - Enforces 100 KB UTF-8 payload limit (`413`), rejects null bytes (`\x00`), `U+FFFD`, control characters, `<`, `>`, `[S#]` citation lookalikes (`400`), and duplicate titles/hashes including the 25 built-in corpus documents (`409`).
  - Uploaded content is immutable; `pending`, `rejected`, and `revoked` documents are never written to Qdrant.
  - `Retriever` (`backend/app/rag/retriever.py`) verifies `uploaded_documents.status == 'approved'` in SQLite on every retrieval path.
  - `revoke` commits `status = 'revoked'` in SQLite before deleting vectors from Qdrant.
- **Browser Testing Gap**: The staff document screen's **approve, reject, and revoke buttons have not been browser-tested** (only backend `pytest` and Node unit/static tests exist).

---

## H. Data and Logging

- **SQLite (`backend/data/dmax_support.db`)**: Stores sessions, conversations, redacted messages, `usage_log` (tokens, timings, status, `flagged`, `outcome`), `documents`, `index_meta`, `products`, `orders` (salted `scrypt` PIN hashes), `order_items`, `tickets` (redacted summaries), `pending_actions`, `order_verifications`, `verification_attempts` (with `hash_ip`), `staff_users`, `staff_sessions` (`token_hash` only), `staff_login_attempts`, `staff_audit_log`, and `uploaded_documents`.
- **Application Logs (`backend/logs/app.log` + console)**: Structured JSON logs with `request_id`, `SecretRedactingFilter`, and `app.latency` allowlist-only timing events. Passwords, PINs, tokens, and ticket/chat message bodies are not logged by staff audit or latency loggers.

---

## I. Known Security Limitations

1. **Per-Order Lockout Griefing**: Because order IDs follow `DMX-XXXXXX`, the global 10-failures/hour per-order lockout allows someone who guesses an order ID to temporarily lock out self-service verification for that order. `POST /api/orders/verify` does not enforce a per-IP rate limit (it hashes IP for audit logging and rate-limits by `session_id` + `order_id`).
2. **Staff `sessionStorage` Trade-Off**: `/staff` stores the staff bearer token in memory and `sessionStorage` (`dmax_staff_token`). While isolated from customer tokens and cleared on tab close, `sessionStorage` is readable by same-origin JavaScript if an XSS flaw existed.
3. **Admin Content Trust Boundary**: Approval gates prevent unreviewed uploads from entering Qdrant, but the system does not verify factual accuracy of admin-approved documents.
4. **In-Memory Rate Limiting**: `session_limiter`, `ip_limiter`, and sliding-window limiters live in process memory and reset on restart.
5. **Tickets Without `order_id`**: Support tickets without an `order_id` can be duplicated; the current limit is 3 tickets per session per hour.
6. **Untested UI Security Flows**: Staff document approve/reject/revoke buttons, dark mode, 360 px layout, keyboard-only navigation, and offline behaviour have not been browser-tested.

---

## J. Production Readiness

- **Not Deployed**: DMax Assistant has no deployed cloud or staging environment.
- **No Security Audit**: The codebase has not undergone an independent production security audit or penetration test. It must not be deployed to production as-is without addressing the limitations above (e.g., `HttpOnly` cookies/CSP, per-IP verify limits, centralized rate limiting, secret manager, and production audit).
