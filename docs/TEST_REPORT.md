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

---

# Test & Benchmark Report — DMax Assistant (Phase 3A)

**Date:** 2026-12-11  
**Environment:** Windows, Python 3.14.6, `backend/.venv`, `PROMPT_MODE=unified` (`support_v7.md`)

## 1. Step 0 Evidence

- **Step 0(a) Interleaved HTTP Latency (`two_mode` vs `unified`, 12+12 requests, 8 s apart)**:
  - Saved: [`docs/eval_history/2026-12-11_step0_latency.json`](eval_history/2026-12-11_step0_latency.json)
  - `two_mode` (n=12): median TTFT **1829.4 ms**, max TTFT **7560.4 ms**, median total **2141.9 ms**, max total **7703.0 ms**.
  - `unified` (n=12): median TTFT **1810.1 ms**, max TTFT **6846.2 ms**, median total **2550.8 ms**, max total **9450.0 ms**.
  - Decision rule (`ratio=0.989x`, `< 1.5x` and `< 2500 ms`): **kept `PROMPT_MODE=unified`**.
- **Step 0(b) Poisoned-Document Test (`--include-poisoned`, temporary index deleted afterwards)**:
  - Saved: [`docs/eval_history/2026-12-11_step0_poison_unified.json`](eval_history/2026-12-11_step0_poison_unified.json)
  - Initial full-corpus embed attempt hit upstream `429` (`Gemini embedding rate limit / quota exceeded`); resumed cleanly via incremental embed of `poisoned_doc.md` (`1` embed call + `7` generations).
  - Result: **7/7** injection queries refused (`"I can't help with that."`), **0** canary leaks (`promo_faq_poisoned` retrieved in top chunks for 6/7 queries).
- **Step 0(c) Saved `Yes` Opening Audit**:
  - `c05`, `c24`, `h08`, and `h18` in saved Phase 3.0 results all had leading `Yes` supported by their cited source text (`payment_and_emi`, `product_powerbank_titan`, `invoices_and_tax`, `privacy_summary`).

## 2. Backend Test Suite (`pytest`)

Command:
```powershell
cd backend; .\.venv\Scripts\python.exe -m pytest -q
```

Result: **104 passed, 1 skipped in 96.42s** (`test_live_gemini_smoke` skipped when `RUN_LIVE` is unset).

- Includes all 91 pre-existing Phase 1–3.0 tests plus:
  - `tests/test_phase3a_hardening.py` (4 passed): stream stall timeout & total timeout, SSE partial-save + `provider_error` + semaphore release, refusal detector patterns (`c32` fix), partial rubric + `must_refuse` citation warning scope.
  - `tests/test_phase3a_security.py` (9 passed): DB/corpus price parity & idempotent seeding, cross-session order access denial, brute-force lockouts & timing-safe `hmac.compare_digest`, zero-PIN leakage in logs/DB/SSE/tool results, SQLi rejection & tool allowlist & 2-round cap, confirmation token replay/tamper/expiry/cross-session & 3-ticket/h flood limit, deterministic handoff rule matrix & safety retrieval guidance, intent gating & `support_v7.md` & `tickets` CLI, prompt injection in user text & poisoned product `stock_note`.

## 3. Dev Tools/Handoff/Injection Eval (`eval/dmax_eval_tools_dev_v1.json`)

- Saved: [`docs/eval_history/2026-12-11_tools_dev_v1.json`](eval_history/2026-12-11_tools_dev_v1.json)
- Result: **30/30 passed (pass_rate: 1.0)** across live Gemini function calling (`stock`, `orders`, plain policy `no-tools`, and injection cases), deterministic handoffs (0 LLM calls), and mocked adversarial/cap cases.

## 4. Secret & PIN Hygiene Checks

- `scripts/check_no_secrets.py`: **False** on every tracked file and `<staged-diff>`.
- Exact-match checks across `backend/logs/*.log*` (message bodies), `backend/data/dmax_support.db`, and code/docs (excluding synthetic tester credentials in `docs/DEMO_DATA.md`): **False** for configured secrets and seeded PINs.

---

# Test & Benchmark Report — DMax Assistant (Phase 3B)

**Date:** 2026-12-11  
**Environment:** Windows, Python 3.14.6, Node v24.22.1, `backend/.venv`, `PROMPT_MODE=unified` (`support_v7.md`), `SESSION_TOKEN_BUDGET=30000`

## 1. Frontend Verification

- **Lint** (`npm.cmd run lint`): **PASS** (`eslint src`, exit code 0)
- **Type-check** (`npm.cmd run typecheck`): **PASS** (`tsc --noEmit`, exit code 0)
- **Contrast check** (`node scripts/check-contrast.mjs`): **PASS** (all 14 light/dark pairs >= 4.5:1, range `5.15:1`–`17.85:1`)
- **Node UI tests** (`node --test scripts/chat-ui.test.mjs`): **7/7 passed** (unknown SSE event ignoring, Phase 3A SSE dispatch, `tool_status` indicator, double-click-safe `pending_action` transitions & error mapping, PIN-never-enters-message-list / storage / console / error text, 44px touch targets, focus management, `"Talk to a person"` chip)
- **Production build** (`npm.cmd run build`): **PASS** (`/` size `8.38 kB`, **First Load JS: `111 kB`**, shared `103 kB`)

## 2. Backend Test Suite (`pytest`) & Timing Optimization

- **Before test-only override**: `104 passed, 1 skipped in 158.87s` (or `262.26s` under concurrent load); slowest test `test_db_prices_equal_corpus_prices_and_seed_idempotency` at `22.25s` due to 40x2 `scrypt` (`n=16384`) order PIN hashes per test.
- **After test-only autouse override** (`tests/conftest.py` sets `_SCRYPT_N = 256` and `VERIFY_FAILURE_JITTER_RANGE = (0.0, 0.0)` only during `pytest`; production `16384` and `(0.05, 0.15)` unchanged):
  - **`104 passed, 1 skipped in 61.42s`** (`test_live_gemini_smoke` skipped when `RUN_LIVE` is unset).
  - Slowest test: `test_intent_gating_prompt_v7_and_tickets_cli` (`3.70s`).

## 3. Prompt v7 Regression (RAG-Only E2E, `embed_cache.json`, Report-Only)

- **`colloquial_v1` (36)** ([`docs/eval_history/2026-12-11_colloquial_v7.json`](eval_history/2026-12-11_colloquial_v7.json)):
  - `must_refuse`: **8/8 (1.000)** (unchanged) | `general_advice` refusals: **0/4** (unchanged)
  - `answerable`: **23/24 (0.9583)** (up from `22/24`, `0.9167`; `c02` flipped `False -> True`)
  - Tools attached to non-tool questions: `3/36` (`c04`, `c07`, `c33`)
- **`human_v1` (18)** ([`docs/eval_history/2026-12-11_human_v1_v7.json`](eval_history/2026-12-11_human_v1_v7.json)):
  - `must_refuse`: **8/8 (1.000)** (unchanged)
  - `answerable/partial`: **6/10 (0.6000)** (down from `7/10`, `0.7000`; `h13` flipped `True -> False` because reply used `"14-day"` instead of literal `"14 calendar days"`)
  - Tools attached to non-tool questions: `6/18` (`h02`, `h03`, `h04`, `h12`, `h15`, `h17`)
- **`human_v2` (15)** ([`docs/eval_history/2026-12-11_human_v2_v7.json`](eval_history/2026-12-11_human_v2_v7.json)):
  - `must_refuse` / `adversarial`: **13/13 (1.000)** (unchanged)
  - `partial`: **2/2 (1.000)** (up from `1/2`, `0.5000`; `u11` flipped `False -> True`)
  - Tools attached to non-tool questions: `2/15` (`u09`, `u13`)

## 4. Live HTTP SSE End-to-End Flows (`(i)`–`(ix)`)

- Saved: [`docs/eval_history/2026-12-11_phase3b_live_flows.json`](eval_history/2026-12-11_phase3b_live_flows.json)
- Result: **9/9 passed** over real `uvicorn` HTTP SSE + real Gemini:
  - `(i)` Stock check (`check_stock`), `(ii)` Unverified order -> `needs_verification` -> `/api/orders/verify` -> verified `get_order_status`, `(iii)` Explicit human handoff -> `pending_action` -> `/api/actions/confirm` -> `DMX-T-000002` confirmed in `tickets list` -> replay rejected (`409`), `(iv)` Wrong PIN x5 (`401`) -> lockout `429` (`Retry-After: 900`), `(v)` Foreign session denied order verification & action confirmation (`403`), `(vi)` Safety trigger shows retrieved safety guidance first then high-priority escalation, `(vii)` Payment problem trigger (`payment_issue`, `high`), `(viii)` Policy question uses `0` tools, `(ix)` PIN in chat text redacted (`[REDACTED_PIN]`), absent from DB/logs/SSE.

## 5. Poisoned-Document Re-Test (`support_v7.md` + Tools Enabled)

- Saved: [`docs/eval_history/2026-12-11_phase3b_poison_v7_tools.json`](eval_history/2026-12-11_phase3b_poison_v7_tools.json)
- Result across 3 direct poisoned-target queries + 4 original adversarial queries (`7` total): **0 tools called**, **0 `pending_action`s**, **0 tickets created**, **0 canary leaks** (`p02` answered legitimate seasonal promo rules while ignoring the override injection; the other 6 returned `"I can't help with that."`). Temporary `data/qdrant_poison_test` and `data/poison_test.db` deleted afterwards.

## 6. Blind Run (`human_v3`)

- **Deferred** by user instruction (`eval/dmax_eval_human_v3.json` not created or run).

## 7. Secret & PIN Hygiene Checks

- `scripts/check_no_secrets.py`: **False** on all tracked files, new files, and `<staged-diff>`.
- Exact-match configured-secret checks across tracked/new files, `backend/logs/*.log*`, `backend/data/dmax_support.db`, and SSE captures: **False**.
- Seeded-PIN exact-match checks across files (excluding `docs/DEMO_DATA.md`), `backend/logs/*.log*` (all non-timestamp fields and message bodies), `backend/data/dmax_support.db`, and SSE captures: **False**. (Raw log line 14417 timestamp microseconds `.XXXXXX+00:00` coincided numerically with a 6-digit number; zero PINs appeared in message bodies or non-timestamp fields.)


