# Architecture — DMax Assistant (Phase 3A)

## Overview

DMax Assistant is a mobile-first AI customer support web application designed for local deployment on low-spec hardware (Windows, 8 GB RAM, no Docker, no Redis, no local LLMs). Phase 3A adds synthetic store data, allowlisted function-calling tools, PIN-verified order lookups, single-use confirmed support tickets, deterministic handoff rules, and stream stall/total timeout hardening on the backend.

## System Diagram (RAG, Tools, Verification & Handoff)

```
+---------------------------+     POST /api/session           +----------------------------------------+
|  Frontend / Client        | ------------------------------> |  FastAPI Backend                       |
|                           | <------------------------------ |                                        |
|                           |  HMAC-SHA256 Session Token      |  1. Auth + Session/IP Token Bucket     |
|                           |                                 |  2. Idempotency + Token Budget         |
|                           |     POST /api/chat (SSE)        |  3. Injection Flagging + PII Redaction |
|                           | ------------------------------> |  4. Deterministic Handoff Check        |
|                           | <------------------------------ |     (handoff.py — skips LLM!)          |
|                           |  SSE: meta|sources|queued|      |     -> safety | legal | payment |      |
|                           |       tool_status|            |        account | human | lockout |     |
|                           |       needs_verification|       |        2x deflection                   |
|                           |       pending_action|handoff|   |  5. RAG (Local Qdrant + Embed Limiter) |
|                           |       delta|done|error          |  6. Intent-Gated LLM + Tool Loop       |
|                           |                                 |     (max 2 rounds, 5s tool timeout)    |
|                           |  POST /api/orders/verify        |  7. OutputGuard (canary + verbatim)    |
|                           | ------------------------------> |  8. Stall (30s) & Total (90s) Timeouts |
|                           |  POST /api/actions/confirm|cancel+-------------------+------------------+
+---------------------------+ ------------------------------>                      |
                                                    +------------------------------+------------------------------+
                                                    |                                                             |
                                                    v                                                             v
                                    +-------------------------------+                             +-------------------------------+
                                    |  SQLite + SQLAlchemy 2        |                             |  LLMProvider (base.py)        |
                                    |  (Alembic 0001..0006)         |                             |  -> GeminiProvider (gemini.py)|
                                    |  - sessions, conversations    |                             |     - google-genai SDK only   |
                                    |  - messages, usage_log        |                             |     - FunctionDeclaration     |
                                    |  - documents, index_meta      |                             |     - AFC disabled (explicit) |
                                    |  - products, orders, items    |                             |     - Stall 30s / Total 90s   |
                                    |  - order_verifications        |                             +-------------------------------+
                                    |  - verification_attempts      |
                                    |  - pending_actions, tickets   |
                                    +-------------------------------+
```

## Tool & Handoff Request Flow (`POST /api/chat`)

1. **Auth & Traffic Control**: Verifies HMAC-SHA256 signed session token, DB session expiry, per-session & per-IP rate limits, idempotency, and session token budget.
2. **Input Defense**: Flags prompt injection patterns (`usage_log.flagged = True`) and redacts PII (emails, phones, card numbers, and digits after `pin`/`otp`/`cvv`/`password`).
3. **Deterministic Handoff (`app/handoff.py`)**: Checks safety, legal threats, payment issues, account changes, explicit human requests, order-verification lockouts, and two consecutive `refused`/`clarified` turns. On a trigger, skips the LLM, shows retrieved safety guidance first for safety triggers, emits `handoff` and `pending_action` SSE events, and writes a short fixed reply.
4. **RAG Context (`app/rag/pipeline.py`)**: Embeds the redacted query (under `embed_limiter`), queries local Qdrant, and formats `<retrieved_context>` with `support_v7.md` in `unified` mode (keeping `PROMPT_MODE=unified` per Phase 3A Step 0 latency evidence).
5. **Intent-Gated Function Calling (`app/store_tools.py`)**:
   - Tools (`check_stock`, `get_order_status`, `create_support_ticket`) are attached only when the user message matches a store/order/ticket intent pattern or the previous assistant turn requested verification.
   - Tool execution enforces a strict allowlist, Pydantic argument validation, parameterized SQLAlchemy queries, a 5 s per-tool timeout, and untrusted-data wrapping (`untrusted_data`), capped at 2 tool rounds per turn. Each round counts against `gen_limiter` and `daily_cap`.
6. **Provider Hardening (`app/llm/gemini.py`)**: Enforces a 30 s per-chunk stall timeout and 90 s total stream timeout; on timeout, saves partial output (`status="partial"`), emits a friendly `provider_error` SSE event, and releases semaphore/limiter slots.
7. **Verification & Confirmation Endpoints (`app/routers/store.py`)**:
   - `POST /api/orders/verify`: Validates 6-digit PINs with stdlib `scrypt` + `hmac.compare_digest` (with dummy `scrypt` + jitter on nonexistent orders), enforces 5 attempts/15 min per session and 10 failures/hour per order, and grants a 30-minute session-bound `OrderVerification`.
   - `POST /api/actions/confirm` & `/api/actions/cancel`: Validates signed, single-use, 10-minute `session_id`-bound tokens atomically and enforces max 3 tickets per session per hour.
