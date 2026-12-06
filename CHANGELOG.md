# Changelog

## Phase 1 (2026-12-06)

- **Backend Foundation**: FastAPI app factory, `pydantic-settings` configuration (`GEMINI_MODEL` required with no default), structured JSON logging with `request_id` to console and rotating `logs/app.log`, CORS restricted to `ALLOWED_ORIGINS`.
- **LLM Provider Abstraction**: `LLMProvider` interface (`app/llm/base.py`) and `GeminiProvider` (`app/llm/gemini.py`) using `google-genai` with exponential backoff on 429, safety/empty response handling, and timeout/network error mapping.
- **Security & Traffic Control**: HMAC-SHA256 signed short-lived anonymous sessions (`POST /api/session`), per-session & per-IP token-bucket rate limiting, Pacific-time global daily cap, per-session token budget, concurrency semaphore, PII redaction, prompt injection flagging & delimiter escaping, and canary/verbatim output guard.
- **Persistence & CLI**: SQLAlchemy 2 + SQLite + Alembic migrations (`sessions`, `conversations`, `messages`, `usage_log`), idempotent `client_message_id` handling, partial-stream saving, and `python -m app.tools.stats` CLI.
- **Frontend**: Mobile-first Next.js App Router chat UI (`360px+`), semantic `tokens.css` with light/dark `prefers-color-scheme`, WCAG AA contrast verification script, CSS-only animations, suggestion chips, 50-message render window, and accessible controls.
