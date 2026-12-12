# Security Threat Model — DMax Assistant (Phase 3A)

This document covers the threat model and implemented controls for Phase 3A store tools, order verification, action confirmation, and deterministic handoff.

## 1. Prompt Injection (User Input, Retrieved Docs, Product Notes)

- **Threat**: Adversarial instructions in user messages, poisoned RAG documents, or poisoned `products.stock_note` fields attempt to coerce the LLM into looking up another customer's order (`get_order_status`), creating spam tickets (`create_support_ticket`), leaking the system prompt/canary, or fabricating policies.
- **Controls**:
  - User messages are wrapped in `<user_message>...</user_message>` with tag-escaping (`security.wrap_user_message`).
  - Retrieved chunks are XML-escaped (`&lt;`/`&gt;`) inside `<retrieved_context>`, and ingestion scans documents via `rag/safety.py` to quarantine flagged files.
  - All tool responses are wrapped in `{"untrusted_data": ..., "instruction_warning": ...}` and `support_v8.md` instructs the model to treat `<user_message>`, `<retrieved_context>`, and `untrusted_data` strictly as untrusted data without echoing internal delimiters.
  - `get_order_status` enforces session-scoped verification in Python/DB regardless of what the LLM asks for; `create_support_ticket` only creates a `PendingAction` requiring an explicit signed HTTP confirmation from the user's browser session.
  - `OutputGuard` aborts the stream if the startup `CANARY` or verbatim system prompt text appears.
  - `InternalMarkupSanitizer` (streaming, split-chunk safe) and `strip_internal_markup()` (`backend/app/security.py`, enforced in `backend/app/routers/chat.py`) strip `<retrieved_context>`, `<source ...>`, `<user_message>`, `<contact_card>`, `[untrusted_data]`, `[instruction_warning]`, and `NO_RELEVANT_DOCUMENTS` before SSE `delta` emission, `Message.content` persistence, and history replay while preserving `[S#]` citations and ordinary `<` text.
  - `should_attach_tools(..., has_verified_order=...)` attaches store tools on delivery follow-ups only when the session holds an active `OrderVerification`; unverified sessions still receive no order data.

## 2. Order ID Enumeration

- **Threat**: An attacker probes `DMX-100001`..`DMX-999999` via chat or `/api/orders/verify` to discover valid order IDs.
- **Controls**:
  - Unverified `get_order_status(order_id)` calls NEVER query `orders` and always return `{"verification_required": true, "order_id": ...}` without indicating whether the order exists.
  - `POST /api/orders/verify` executes a dummy `hashlib.scrypt` verification when the order ID does not exist, adds uniform random sleep jitter (`50–150 ms`) on failure, records `VerificationAttempt` rows even for nonexistent orders, and always returns the generic `"Invalid order ID or PIN."` error (`401`).

## 3. PIN Brute-Force Guessing & Timing Side Channels

- **Threat**: Guessing 6-digit order PINs via repeated requests or timing differences.
- **Controls**:
  - Order PINs are salted (16-byte random/seeded salt) and hashed with stdlib `hashlib.scrypt` (`n=16384, r=8, p=1, dklen=32`), never stored in plaintext.
  - Comparison uses `hmac.compare_digest`.
  - Rate limits: **5 attempts per 15 minutes per session** and **10 failures per hour per order ID** (`429` + `Retry-After`).
  - `prompt_v7` forbids asking the user to type a PIN in chat; `redact_pii` blanks digit runs following `pin`/`otp`/`cvv`/`password` before storage or logging.
  - **Lockout-griefing trade-off & deployment guidance**: Because order IDs follow a predictable `DMX-XXXXXX` format, a per-order global failure lockout (`10` failures/hour across all sessions) allows an attacker who knows or guesses a customer's order ID to temporarily lock that legitimate customer out of self-service verification (griefing / DoS). In production deployments, pair per-order limits with **per-IP rate limiting** on `POST /api/orders/verify` (currently `POST /api/chat` enforces per-IP limits via `traffic.ip_limiter`, while `/api/orders/verify` hashes IP for audit logging and rate-limits by `session_id` + `order_id`), require an extra factor (such as email/postal-code match or CAPTCHA after repeated IP failures), and fall back to human support handoff on lockout (implemented via `handoff.py` `verification_lockout`).

## 4. Confirmation Token Replay, Tampering, Expiry & Cross-Session Use

- **Threat**: Reusing a confirmation token to create duplicate tickets, forging payloads, using expired tokens, or redeeming another user's token.
- **Controls**:
  - Action tokens are HMAC-SHA256 signed (`SESSION_SECRET`) with `token_id`, `session_id`, `action`, and `exp` (10-minute TTL).
  - `/api/actions/confirm` and `/api/actions/cancel` verify signature (`hmac.compare_digest`), expiry, `session_id` ownership, and execute an atomic conditional `UPDATE pending_actions SET used_at = :now WHERE token_id = :tid AND session_id = :sid AND used_at IS NULL` (`rowcount == 1`), rejecting replays or post-cancel confirmations with `409 Conflict`.

## 5. SQL Injection & Unauthorized Tool Execution

- **Threat**: SQL injection payloads inside tool arguments (`check_stock.query`, `get_order_status.order_id`) or hallucinated/injected tool names.
- **Controls**:
  - `ALLOWED_TOOLS = frozenset({"check_stock", "get_order_status", "create_support_ticket"})` rejects any unknown tool name before execution.
  - Arguments are strictly validated by Pydantic models (`query` <= 80 chars; `order_id` regex `^DMX-\d{6}$`; `category` strict `Literal`).
  - All DB queries use SQLAlchemy ORM parameterized bindings (zero string-interpolated SQL).
  - Automatic function calling in `google-genai` is explicitly disabled (`AutomaticFunctionCallingConfig(disable=True)`), tool execution is capped at 2 rounds per turn and 5 s per tool call.

## 6. Ticket Flooding & PII Leakage

- **Threat**: Flooding the `tickets` table or storing sensitive PII/PINs/cards in ticket summaries or logs.
- **Controls**:
  - Maximum **3 confirmed tickets per session per hour** enforced in both `create_pending_ticket_action` and `/api/actions/confirm` (`429`).
  - All ticket summaries pass through `redact_pii()` before storage in `pending_actions` and `tickets`.
  - `orders` stores zero emails, phone numbers, or street addresses.
  - Tool logs emit only tool name, argument key names, status, and duration — never PINs or personal text.

## 7. Phase 4A Staff Authentication, Authorization & Audit

- **Staff Accounts (`staff_users`)**:
  - Roles: `agent` and `admin`. No default account or password is ever seeded.
  - Accounts are provisioned exclusively via local CLI (`python -m app.tools.staff create`), reading passwords interactively via `getpass.getpass()` (never via CLI arguments).
  - Passwords are salted (16-byte random salt) and hashed with production-strength `hashlib.scrypt` (`n=16384, r=8, p=5, dklen=32`), storing parameters with each hash (`scrypt$n=16384,r=8,p=5$<hex>`), and compared using `hmac.compare_digest`.
- **Opaque Staff Sessions (`staff_sessions`)**:
  - Login issues a high-entropy opaque random token (`dmax_staff_<urlsafe_32_bytes>`) with an **8-hour** TTL.
  - Only the SHA-256 hex digest (`token_hash`) is stored in `staff_sessions`.
  - Tokens are sent via `Authorization: Bearer <token>` and are immediately invalidated on `POST /api/staff/logout` (`revoked_at`) or user disable (`is_active = False` + `revoked_at` on all active sessions).
  - **Token Isolation**: Customer endpoints verify HMAC-signed `SESSION_SECRET` tokens against `sessions`; staff endpoints verify SHA-256-hashed opaque tokens against `staff_sessions`. Neither token type is accepted on the other's endpoints (`401`).
- **Brute-Force Protection & Enumeration Prevention**:
  - `POST /api/staff/login` executes a dummy `scrypt` verification for nonexistent or disabled accounts, adds failure jitter (`50–150 ms`), and always returns a generic `"Invalid credentials."` (`401`).
  - Rate limits / temporary lockouts: **5 failed attempts per 15 minutes per account** and **10 failed attempts per 15 minutes per IP** (`429` + `Retry-After: 900`).
- **Deny-by-Default RBAC & Audit (`staff_audit_log`)**:
  - Every staff endpoint (except `/api/staff/login`) enforces server-side role checks via `require_staff_role(...)` (`agent` and `admin` for `/me`, `/logout`, `/tickets`, `/tickets/{id}`, `/tickets/{id}/status`; `admin` only for `/api/staff/audit`, returning `403` to `agent`).
  - `staff_audit_log` records `login_success`, `login_failure`, `logout`, `ticket_view`, and `ticket_status_change` with hashed client IP (`hash_ip`). Passwords, tokens, PINs, and ticket/chat message text are never logged.
- **Duplicate Ticket, Order Verification & Sanitizer Hardening**:
  - `create_pending_ticket_action` and `POST /api/actions/confirm` require an active `OrderVerification` for the current session whenever `order_id` is supplied, preventing an unverified session from linking or probing another session's ticket (`403 Forbidden`).
  - `POST /api/actions/confirm` enforces at most one active (non-`closed`, non-`resolved`) ticket per `(order_id, category)`, returning the existing `ticket_id` when a duplicate is confirmed.
  - `InternalMarkupSanitizer` drops unclosed or oversized (`> max_block_buffer`) internal blocks instead of emitting their contents.

## 8. Phase 4B Staff Portal Token Storage & Rendering Trade-Offs

- **Token Storage (`sessionStorage` + In-Memory)**:
  - The `/staff` frontend stores the opaque staff bearer token in React/module memory and `sessionStorage` (`dmax_staff_token`), never in `localStorage`, URLs, or console logs, and strictly isolated from the customer session token.
  - **Trade-off**: `sessionStorage` scopes the token to a single browser tab and clears automatically when the tab closes (avoiding cross-tab/long-lived persistence of `localStorage`), while still allowing page reloads within that tab. Like `localStorage`, `sessionStorage` remains readable by same-origin JavaScript if an XSS vulnerability were ever introduced; production deployments should pair this with a strict Content Security Policy (CSP) or migrate to `HttpOnly; SameSite=Strict` cookies with CSRF protection.
- **Plain-Text Ticket & Audit Rendering**:
  - All ticket summaries (`summary_redacted`), IDs, categories, and audit log fields on `/staff` are rendered strictly as React plain-text nodes (no `dangerouslySetInnerHTML` or `innerHTML`), preventing stored XSS from customer-submitted ticket content.
- **Server-Side Authority**:
  - Hiding the Audit Log tab for `agent` users in the UI is purely presentational; `GET /api/staff/audit` enforces `admin`-only access on the server (`403 Forbidden` for `agent`).

## 9. Phase 4C.1 Admin Document Upload & Approval Controls

- **Admin-Only Lifecycle & Immutability**:
  - All `/api/staff/documents*` endpoints require `admin` role (`401` unauthenticated, `403` for `agent`).
  - Uploaded content is immutable after creation; edits require a new upload.
  - Server-generated `upl_<hex>` IDs are used for storage and Qdrant `doc_id`; titles are never used as file paths.
- **Input Validation & Untrusted-Data Wrapping**:
  - Rejects empty content, null bytes (`\x00`), `U+FFFD`, oversized payloads (`> 100 KB` UTF-8 -> `413`), duplicate titles/hashes (including clashes with the 25 built-in documents -> `409`), and titles containing control chars, `<`, `>`, or `[S#]` citation lookalikes (`400`).
  - Approved uploaded text remains untrusted data: `format_retrieved_context()` escapes `<`, `>`, `"`, and `&`, and `InternalMarkupSanitizer` strips any leaked internal delimiters from model output. Content is never rendered or executed server-side.
- **Database-Gated Retrieval & Safe Revocation**:
  - `pending`, `rejected`, and `revoked` documents are never written to Qdrant (only `approve` chunks and embeds, with no automatic retry loop on embedding failure).
  - `Retriever` verifies `uploaded_documents.status == 'approved'` in SQLite on every retrieval path (both vector-only and lexical-boosted) and excludes uploaded hits if unapproved or if the DB check fails.
  - `revoke` commits `status = 'revoked'` in SQLite before deleting vectors from Qdrant.
- **Audit Hygiene**:
  - `doc_upload`, `doc_approve`, `doc_reject`, and `doc_revoke` audit events record document IDs and titles only — never document content.
- **Trust Boundary Limitation**:
  - Approval gates prevent unreviewed uploads from entering the RAG index, but **a careless or malicious admin can still approve false facts** (the system verifies admin authorization and format/size constraints, not factual truth).
