# API Documentation — DMax Assistant

Base URL: `http://localhost:8000` (local development).

All authenticated endpoints use `Authorization: Bearer <token>`. Customer tokens and staff tokens are strictly isolated and never accepted on each other's endpoints.

---

## Health

### `GET /api/health`
Returns service health status.

---

## Customer Endpoints (Anonymous Signed Session)

Customer tokens are HMAC-SHA256 signed (`SESSION_SECRET`) and bound to `sessions`.

### `POST /api/session`
Creates an anonymous customer session and returns `{ "token", "expires_at" }`.

### `POST /api/chat`
- **Auth**: Customer Bearer token
- **Body**: `{ "message": string, "client_message_id": string, "conversation_id"?: string }`
- **Response**: Server-Sent Events (`text/event-stream`) emitting `meta`, `tool_status`, `delta`, `needs_verification`, `pending_action`, `handoff`, `done`, or `provider_error`.

### `POST /api/orders/verify`
- **Auth**: Customer Bearer token
- **Body**: `{ "order_id": "DMX-XXXXXX", "pin": "123456" }`
- **Response**: `{ "verified": true, "order_id": "...", "expires_at": "..." }` on success; generic `401` (`"Invalid order ID or PIN."`) on failure; `429` with `Retry-After` on rate limit/lockout.

### `POST /api/actions/confirm`
- **Auth**: Customer Bearer token
- **Body**: `{ "token": "<signed_action_token>" }`
- **Response**:
  - `200`: `{ "status": "confirmed", "ticket_id", "category", "priority", "order_id", "summary" }`
  - `200` (duplicate active ticket for same `order_id` and `category` while not `closed` or `resolved`): `{ "status": "duplicate", "ticket_id", "existing_ticket_id", "category", "priority", "order_id", "summary", "message" }`
  - `403`: Order verification required when `order_id` is supplied without an active session `OrderVerification`
  - `409`: Action already used or cancelled.

### `POST /api/actions/cancel`
- **Auth**: Customer Bearer token
- **Body**: `{ "token": "<signed_action_token>" }`
- **Response**: `{ "status": "cancelled", "action": "create_support_ticket" }`

---

## Staff Endpoints (Phase 4A)

Staff tokens are opaque random tokens (`dmax_staff_...`) stored as SHA-256 hashes in `staff_sessions` with an 8-hour expiry. Roles: `agent`, `admin`. Deny-by-default.

### `POST /api/staff/login`
- **Auth**: Public
- **Body**: `{ "username": string, "password": string }`
- **Response**:
  - `200`: `{ "token": string, "expires_at": string, "user": { "id", "username", "role" } }`
  - `401`: `{ "detail": "Invalid credentials." }` (same generic error for wrong password, unknown user, or disabled account)
  - `429` (+ `Retry-After`): Temporary lockout after 5 failures/15m per account or 10 failures/15m per IP.

### `POST /api/staff/logout`
- **Auth**: Staff Bearer token (`agent` or `admin`)
- **Response**: `200`: `{ "status": "logged_out" }` (revokes current session and records `logout` audit event).

### `GET /api/staff/me`
- **Auth**: Staff Bearer token (`agent` or `admin`)
- **Response**: `200`: `{ "id", "username", "role" }`

### `GET /api/staff/tickets`
- **Auth**: Staff Bearer token (`agent` or `admin`)
- **Query**: `status` (`open` | `in_progress` | `resolved` | `closed`, optional), `limit` (1–200, default 50), `offset` (>= 0, default 0)
- **Response**: `200`: `{ "tickets": [...], "total": int }`

### `GET /api/staff/tickets/{ticket_id}`
- **Auth**: Staff Bearer token (`agent` or `admin`)
- **Response**: `200`: `{ "ticket_id", "category", "priority", "summary_redacted", "order_id", "status", "created_at" }` (records `ticket_view` audit event); `404` if not found.

### `PATCH /api/staff/tickets/{ticket_id}/status`
- **Auth**: Staff Bearer token (`agent` or `admin`)
- **Body**: `{ "status": "open" | "in_progress" | "resolved" | "closed" }`
- **Response**: `200`: updated ticket object (records `ticket_status_change` audit event); `404` if not found.

### `GET /api/staff/audit`
- **Auth**: Staff Bearer token (`admin` only; `agent` receives `403 Forbidden`)
- **Query**: `event_type` (optional), `limit` (1–200, default 50), `offset` (>= 0, default 0)
- **Response**: `200`: `{ "entries": [...], "total": int }`

### Staff CLI (`python -m app.tools.staff`, run from `backend/`)
- `create --username <name> --role <agent|admin>`: Create a staff user (prompts interactively via `getpass` with confirmation).
- `list`: List staff users, roles, active/disabled state, and creation timestamps.
- `disable --username <name>`: Disable a staff user and revoke active sessions.
- `enable --username <name>`: Re-enable a disabled staff user.
- `reset-password --username <name>`: Reset a staff user's password (prompts interactively via `getpass` with confirmation) and revoke all active sessions.
- `unlock --username <name>`: Clear failed login attempts (`staff_login_attempts`) for `<name>` and local IP addresses (`127.0.0.1`, `::1`, `localhost`, `testclient`).
