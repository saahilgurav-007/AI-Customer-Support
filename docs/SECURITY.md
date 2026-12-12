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
