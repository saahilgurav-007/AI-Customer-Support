# Roadmap — DMax Assistant

**DMax is a fictional store created for demonstration and software evaluation.**
All items below are **PLANNED** future work based on current verified gaps. No dates or release deadlines are promised.

---

## Phase A — Quality and Verification (PLANNED)

- **PLANNED — Responsive 360 px Layout Verification**: Manually and automatically verify customer chat (`/`) and staff portal (`/staff`) layouts at 360 px viewport width for overflow, wrapping, and 44 px touch targets.
- **PLANNED — Dark Mode Testing**: Visually test all screens, forms, badges, and confirmation cards under dark mode (`prefers-color-scheme: dark`).
- **PLANNED — Keyboard Accessibility Testing**: Test full keyboard-only navigation, focus order, focus restoration, and screen-reader landmarks across `/` and `/staff`.
- **PLANNED — Browser Tests for Staff Document Actions**: Add end-to-end browser tests covering the staff `Documents` tab upload, plain-text preview, and `Approve`, `Reject`, and `Revoke` buttons.
- **PLANNED — Offline Behaviour Investigation**: Test and define expected UI behaviour when the client loses network connectivity mid-session or mid-stream.
- **PLANNED — Expanded Automated Test Coverage**: Run and integrate standalone `npm.cmd run lint` and `npm.cmd run typecheck` checks alongside browser E2E tests.

---

## Phase B — Reliability (PLANNED)

- **PLANNED — Investigate Ticket Duplication Without Order ID**: Evaluate options for handling repeated support tickets when `order_id IS NULL` (currently bounded only by the 3-tickets-per-session-per-hour limit; existing ticket policy is preserved until redesigned).
- **PLANNED — Improve Latency Measurement**: Run structured multi-sample latency measurements across stock, order, and RAG queries (beyond the current two-run 7–8 s sample).
- **PLANNED — Verify RAG Availability and Evaluation Validity**: Complete and analyse a full 30-case `eval/india_store/dataset.json` evaluation with live RAG enabled (not `no_context` mode and not limited to the unanalysed 5-case smoke run).
- **PLANNED — Improve Operational Error Reporting**: Surface clearer diagnostics for Qdrant lock conflicts, embedding quota exhaustion, and provider timeouts.
- **PLANNED — Verify Backup and Recovery Procedures**: Document and test restore procedures for SQLite (`dmax_support.db`) and local Qdrant (`data/qdrant`).

---

## Phase C — Security and Production Readiness (PLANNED)

- **PLANNED — Security Audit**: Conduct a formal security review of authentication, session isolation, PIN verification, and admin document workflows.
- **PLANNED — Access-Control Review**: Add per-IP rate limiting to `POST /api/orders/verify` (mitigating per-order lockout griefing) and evaluate `HttpOnly` cookie + CSRF vs `sessionStorage` for `/staff`.
- **PLANNED — Secret-Management Review**: Replace local `.env` secret loading with managed secret injection for any hosted environment.
- **PLANNED — Dependency Vulnerability Checks**: Add automated `pip` and `npm` vulnerability scanning to development workflows.
- **PLANNED — Logging and Monitoring**: Centralize JSON application and `app.latency` logs with alerting thresholds.
- **PLANNED — Load and Reliability Testing**: Benchmark concurrency, rate-limiter queuing, and external API failure recovery under load.

---

## Phase D — Hosting Preparation (PLANNED)

- **PLANNED — Select Hosting Architecture**: Finalize target cloud/container architecture for frontend, backend, PostgreSQL, and Qdrant.
- **PLANNED — Configure Managed Infrastructure**: Provision managed PostgreSQL, remote Qdrant, and shared rate-limit storage.
- **PLANNED — Set Up CI/CD**: Automate backend `pytest`, frontend lint/typecheck/build, and `scripts/check_no_secrets.py` on every change.
- **PLANNED — Establish Backups**: Configure automated database and vector-store snapshots.
- **PLANNED — Conduct Staging Validation**: Validate all flows end-to-end in a staging environment before any public release.
- **PLANNED — Perform Deployment Review**: Complete pre-launch readiness checklist and sign-off.
