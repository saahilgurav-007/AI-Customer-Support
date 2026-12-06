# Test & Benchmark Report — DMax Assistant (Phase 1)

**Date:** 2026-12-06  
**Environment:** Windows, Python 3.14.6, Node v24.22.1, npm 11.19.1

---

## 1. Backend Tests (`pytest`)

Command:
```powershell
Push-Location backend; .\.venv\Scripts\python.exe -m pytest -v; Pop-Location
```

Result: **25 passed, 1 skipped in 19.35s** (0 warnings).

- `tests/test_api.py` (16/16 passed):
  - `test_health`
  - `test_session_auth_required_tampered_and_expired`
  - `test_chat_validation`
  - `test_streaming_happy_path_and_db_persistence`
  - `test_duplicate_client_message_id_idempotency`
  - `test_rate_limit_429_with_retry_after`
  - `test_session_token_budget_enforced`
  - `test_global_daily_cap_enforced`
  - `test_partial_stream_saved_on_midstream_error`
  - `test_safety_blocked_and_rate_limit_errors`
  - `test_pii_redacted_before_db_storage`
  - `test_canary_leak_guard_stops_stream`
  - `test_injection_flagged_and_stays_inside_delimiters`
  - `test_duplicate_client_message_id_after_error_returns_error_status`
  - `test_history_trimming_respects_budget_and_starts_with_user`
  - `test_stats_cli_runs_against_db`
- `tests/test_security.py` (9/9 passed):
  - `test_config_requires_gemini_model`
  - `test_session_token_issue_verify_expiry_tamper`
  - `test_pii_redaction_emails_phones_cards`
  - `test_pii_redaction_leaves_normal_numbers`
  - `test_injection_detection_and_delimiter_escaping`
  - `test_output_guard_canary_and_verbatim`
  - `test_gemini_provider_429_retries_then_raises`
  - `test_gemini_provider_429_recovers_on_retry`
  - `test_gemini_provider_safety_blocked`
- `tests/test_live_smoke.py` (1 skipped):
  - `test_live_gemini_smoke`: skipped because `RUN_LIVE=1` and `GEMINI_API_KEY` are not set in the environment.

---

## 2. Frontend Verification

- **Type-check** (`npm.cmd run typecheck`): **PASS** (`tsc --noEmit`, exit code 0)
- **Lint** (`npm.cmd run lint`): **PASS** (`eslint src`, exit code 0)
- **Production build** (`npm.cmd run build`): **PASS** (`next build`, exit code 0)
  - Route `/`: `4.15 kB`, **First Load JS: `107 kB`** (shared `103 kB`)
- **Contrast check** (`node frontend/scripts/check-contrast.mjs`): **PASS** (all 14 pairs >= 4.5:1):
  - Light mode:
    - `text (#0F172A)` on `background (#F7F9FC)`: **16.93:1**
    - `text (#0F172A)` on `surface (#FFFFFF)`: **17.85:1**
    - `text (#0F172A)` on `surface-subtle (#EFF3FA)`: **16.04:1**
    - `text-muted (#475569)` on `background (#F7F9FC)`: **7.18:1**
    - `text-muted (#475569)` on `surface (#FFFFFF)`: **7.58:1**
    - `on-primary (#FFFFFF)` on `primary (#2563EB)`: **5.17:1**
    - `error-text (#991B1B)` on `error-bg (#FEF2F2)`: **7.60:1**
  - Dark mode:
    - `text (#E8ECF8)` on `background (#0B1020)`: **16.03:1**
    - `text (#E8ECF8)` on `surface (#121A33)`: **14.56:1**
    - `text (#E8ECF8)` on `surface-subtle (#1A2547)`: **12.71:1**
    - `text-muted (#A3B1D6)` on `background (#0B1020)`: **8.85:1**
    - `text-muted (#A3B1D6)` on `surface (#121A33)`: **8.04:1**
    - `on-primary (#0B1020)` on `primary (#3B82F6)`: **5.15:1**
    - `error-text (#FCA5A5)` on `error-bg (#2A1215)`: **9.25:1**

---

## 3. CLI Tools

- `python scripts/list_models.py`: Ran without `GEMINI_API_KEY` set; exited cleanly with code 1 and instructions to set `GEMINI_API_KEY` in `backend/.env` and choose `GEMINI_MODEL`.
- `python -m app.tools.stats`: Verified against a migrated SQLite database with 5 mocked chats (`Requests: 5`, `Input tokens: 100`, `Output tokens: 50`, `Total tokens: 150`, `429 count: 0`, `Errors: 0`, `Flagged count: 0`, `Avg latency ms: 3.0`).

---

## 4. Measurements

| Metric | Result | Notes |
|--------|--------|-------|
| Backend startup (`create_app` + Alembic) | **398.7 ms** | Measured in-process with temp SQLite |
| Backend memory (idle) | **117.0 MB** | Windows `WorkingSet64` after app init |
| Backend memory (after 5 mocked chats) | **119.3 MB** | Windows `WorkingSet64` |
| SQLite DB size (after 5 mocked chats) | **68.0 KB** | Temp SQLite file after Alembic + 5 turns |
| Frontend production First Load JS (`/`) | **107 kB** | Target `< 150 KB` |
| Next dev memory | **not benchmarked** | Dev server not run in this session |
| First-token latency (live Gemini) | **not benchmarked** | `GEMINI_API_KEY` not configured |
| Contrast ratios | **5.15:1 – 17.85:1** | All pairs >= 4.5:1 |
