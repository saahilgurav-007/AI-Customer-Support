# Architecture — DMax Assistant (Phase 1)

## Overview

Phase 1 provides a lightweight, mobile-first AI customer support web chat application designed to run locally on low-spec hardware (Windows, 8 GB RAM, no Docker, no Redis, no local LLMs) and serve low-spec mobile devices cleanly.

## System Diagram

```
+---------------------------+          POST /api/session           +-----------------------------+
|  Next.js App Router UI    | -----------------------------------> |  FastAPI Backend            |
|  (Mobile-first, 360px+)   | <----------------------------------- |                             |
|                           |   Signed HMAC-SHA256 Session Token   |  - CORS (ALLOWED_ORIGINS)   |
|  - tokens.css (light/dark)|                                      |  - Request ID middleware    |
|  - 50-msg window          |          POST /api/chat (SSE)        |  - Token-bucket rate limit  |
|  - Suggestion chips       | -----------------------------------> |    (per-session & per-IP)   |
|  - Auto session refresh   | <----------------------------------- |  - Daily cap (Pacific TZ)   |
+---------------------------+   SSE: meta | delta | done | error   |  - Session token budget     |
                                                                   |  - Idempotency lookup       |
                                                                   |  - Injection flagging       |
                                                                   |  - PII redaction (regex)    |
                                                                   |  - History trim (token cap) |
                                                                   |  - Output guard (canary)    |
                                                                   +--------------+--------------+
                                                                                  |
                                                      +---------------------------+---------------------------+
                                                      |                                                       |
                                                      v                                                       v
                                      +-------------------------------+                       +-------------------------------+
                                      |  SQLite + SQLAlchemy 2        |                       |  LLMProvider (base.py)        |
                                      |  (Alembic migrations)         |                       |  -> GeminiProvider (gemini.py)|
                                      |                               |                       |     - google-genai SDK only   |
                                      |  - sessions                   |                       |     - Concurrency semaphore   |
                                      |  - conversations              |                       |     - 429 exponential backoff |
                                      |  - messages (complete|partial)|                       |     - Safety/empty handling   |
                                      |  - usage_log                  |                       +-------------------------------+
                                      +-------------------------------+
```

## Request Lifecycle (`POST /api/chat`)

1. **Authentication**: Verifies HMAC-SHA256 signed session token (`Authorization: Bearer <token>`) and checks DB session expiry.
2. **Traffic Control**: Checks in-memory token-bucket rate limiters per `session_id` and per client IP (`429` + `Retry-After`).
3. **Idempotency**: Checks if `(session_id, client_message_id)` already exists in `messages`. If found, replays the stored assistant response via SSE without invoking the LLM.
4. **Budgets & Caps**: Verifies `session.tokens_used < SESSION_TOKEN_BUDGET` and increments the global daily request counter (resetting at midnight Pacific Time).
5. **Input Defense**:
   - Flags prompt injection patterns (log-only + `usage_log.flagged = True`).
   - Redacts emails, phone numbers, and card-like digit runs before DB storage and logging.
   - Escapes `<user_message>` / `</user_message>` tags and wraps user messages inside `<user_message>` delimiters.
6. **History Trimming**: Loads prior conversation messages chronologically, trimming oldest turns to stay within `HISTORY_TOKEN_BUDGET`.
7. **Streaming & Output Guard**: Acquires `asyncio.Semaphore(MAX_CONCURRENT_LLM_CALLS)`, streams chunks from `LLMProvider`, and inspects accumulated output on every chunk against the startup `CANARY` token and verbatim system prompt chunks.
8. **Persistence & Telemetry**: Stores assistant message (`complete`, `partial` on mid-stream drop/disconnect, or `error`), updates `session.tokens_used`, and writes `usage_log` (recording exact `usage_metadata` tokens when provided, or `NULL`).
