# Test & Verification Report — DMax Assistant

**DMax is a fictional store created for demonstration and software evaluation.**
All tests reported below were executed locally against the current repository state. No browser E2E suite exists, and no production deployment exists.

---

## A. Backend `pytest` Results

- **Command**: `cd backend; .\.venv\Scripts\python.exe -m pytest -v`
- **Total Collected**: `255`
- **Passed**: `254`
- **Failed**: `0`
- **Skipped**: `1` (`tests/test_live_smoke.py::test_live_gemini_smoke[asyncio]` — skipped because `RUN_LIVE=1` and `GEMINI_API_KEY` are not set)
- **Errors**: `0`
- **Exit Code**: `0`

Raw summary output (executed against mocked LLM/embedding providers where applicable; `tests/conftest.py` sets `_SCRYPT_N = 256` and `VERIFY_FAILURE_JITTER_RANGE = (0.0, 0.0)` during `pytest` only):

```text
============================= test session starts =============================
platform win32 -- Python 3.14.6, pytest-9.2.0, pluggy-1.7.0 -- C:\dev\AI Customer Support\backend\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\dev\AI Customer Support\backend
plugins: anyio-4.16.0
collecting ... collected 255 items
...
tests/test_live_smoke.py::test_live_gemini_smoke[asyncio] SKIPPED (R...) [ 17%]
...
================= 254 passed, 1 skipped in 401.94s (0:06:41) ==================
```

---

## B. Frontend Verification

### 1. Production Build

- **Exact Command**: `cd frontend; npm.cmd run build`
- **Result**: **PASS** (compiled, Next.js build-time lint/type validity checks, static page generation)
- **Exit Code**: `0`

Raw build output:

```text
> dmax-assistant-frontend@1.0.0 build
> next build

   ▲ Next.js 15.5.29

   Creating an optimized production build ...
 ✓ Compiled successfully in 70s
   Linting and checking validity of types ...
   Collecting page data ...
   Generating static pages (0/5) ...
   Generating static pages (1/5) ...
   Generating static pages (2/5) ...
   Generating static pages (3/5) ...
 ✓ Generating static pages (5/5)
   Finalizing page optimization ...
   Collecting build traces ...

Route (app)                                 Size  First Load JS
┌ ○ /                                    8.64 kB         111 kB
├ ○ /_not-found                            993 B         104 kB
└ ○ /staff                               8.79 kB         112 kB
+ First Load JS shared by all             103 kB
  ├ chunks/255-73938ce8a8eac1ad.js       46.6 kB
  ├ chunks/4bd1b696-c023c6e3521b1417.js  54.2 kB
  └ other shared chunks (total)          1.96 kB


○  (Static)  prerendered as static content
```

### 2. Frontend Unit / Static Checks (Node Test Runner)

- **Exact Command**: `cd frontend; node --test scripts/chat-ui.test.mjs scripts/staff-ui.test.mjs`
- **Result**: `17` passed, `0` failed, exit code `0`.
- **Important Distinction**: `npm.cmd run build` is a **build verification**, and `node --test` runs **Node unit/static-invariant tests** on helper modules (`chatUi.ts`, `staffUi.ts`, CSS/source checks). Neither is a browser test suite; no Playwright/Cypress browser tests exist in this repository.

---

## C. The 30-Case Evaluation Dataset (`eval/india_store/dataset.json`)

- **Dataset Path**: `eval/india_store/dataset.json` (schema: `eval/india_store/schema.json`)
- **Total Cases**: `30`
- **Categories Covered**:
  - `product_facts` (4 cases)
  - `indian_store_policies` (7 cases)
  - `courier_information` (3 cases)
  - `order_status` (5 cases)
  - `support_ticket_creation` (3 cases)
  - `human_handoff` (3 cases)
  - `out_of_scope` (2 cases)
  - `prompt_injection_security` (3 cases)
- **Status**: This is an **evaluation dataset** (with offline schema/provenance validation in `backend/app/tools/validate_india_eval.py`), **not evidence of a successful live evaluation**.

### Mandatory Evaluation Disclosure

The live evaluation was only a five-case smoke run. Its results have not been analysed. No evaluation pass rate is reported.

---

## D. Latency Baseline

- **Observed Measurement**: Approximately **7–8 seconds** per order reply.
- **Sample Size**: Based on **two sampled runs only**.
- **Attribution**: Most of the observed latency is attributed to **Gemini model calls**.
- **Caveat**: This is a small sample, **not a formal benchmark**, and provides **no guaranteed performance level**.

---

## E. Testing Limitations

1. **No 360 px responsive check**: Responsive layout has not been checked at 360 px width.
2. **No dark mode testing**: Dark mode has not been tested.
3. **No keyboard-only testing**: Keyboard-only accessibility and navigation have not been tested.
4. **No offline behaviour testing**: Offline behaviour has not been tested.
5. **Staff document actions not browser-tested**: Staff document screen approve, reject, and revoke buttons have not been browser-tested.
6. **No standalone linters or type checkers**: No linters or type checkers have been run beyond the frontend build (`npm.cmd run build`).
