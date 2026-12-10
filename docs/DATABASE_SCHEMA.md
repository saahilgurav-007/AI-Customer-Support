# Database Schema — DMax Assistant (Alembic 0001–0006)

SQLite database managed via SQLAlchemy 2 (`backend/app/models.py`) and Alembic migrations (`backend/alembic/versions/0001_initial.py` through `0006_store_tools_tables.py`).

## Phase 1–3.0 Tables (0001–0005)

- **`sessions`**: `id` (PK), `created_at`, `expires_at`, `tokens_used`.
- **`conversations`**: `id` (PK), `session_id` (FK -> `sessions.id` CASCADE), `created_at`, `updated_at`.
- **`messages`**: `id` (PK), `conversation_id` (FK -> `conversations.id` CASCADE), `client_message_id`, `role` (`user`|`assistant`), `content`, `status` (`complete`|`partial`|`error`), `created_at`.
- **`usage_log`**: `id` (PK), `request_id`, `session_id`, `input_tokens`, `output_tokens`, `latency_ms`, `status`, `flagged`, `mode`, `retrieval_top_score`, `retrieval_chunks`, `embed_ms`, `search_ms`, `gen_ms`, `embed_calls`, `queue_wait_ms`, `ttft_ms`, `outcome`, `user_message_id`, `created_at`.
- **`documents`**: `id` (PK), `doc_id` (UNIQUE), `title`, `path`, `version`, `content_hash`, `chunk_count`, `status` (`indexed`|`flagged`|`archived`|`removed`), `updated_at`.
- **`index_meta`**: `id` (PK), `embedding_model`, `vector_size`, `normalized`, `created_at`.

## Phase 3A Store, Verification & Ticket Tables (0006)

- **`products`**:
  - `sku` (`String(32)`, PK)
  - `name` (`String(200)`), `category` (`String(64)`), `price_cents` (`Integer`)
  - `stock_status` (`String(32)`: `in_stock` | `low_stock` | `out_of_stock` | `backordered`)
  - `stock_note` (`Text`, nullable), `restock_eta` (`String(64)`, nullable)
- **`orders`** *(no emails, phone numbers, or addresses)*:
  - `order_id` (`String(32)`, PK, e.g. `DMX-100001`)
  - `status` (`String(32)`: `confirmed` | `processing` | `dispatched` | `in_transit` | `out_for_delivery` | `delivered` | `cancelled`)
  - `placed_at`, `dispatched_at` (nullable), `carrier` (nullable), `tracking_number` (nullable), `eta_start` (nullable), `eta_end` (nullable)
  - `total_cents` (`Integer`)
  - `pin_hash` (`String(128)`), `pin_salt` (`String(64)`) — salted `hashlib.scrypt` digest
- **`order_items`**:
  - `id` (PK), `order_id` (FK -> `orders.order_id` CASCADE), `sku` (FK -> `products.sku`), `product_name`, `qty`, `unit_price_cents`
- **`tickets`**:
  - `ticket_id` (`String(32)`, PK, e.g. `DMX-T-000001`)
  - `session_id` (FK -> `sessions.id` CASCADE), `category`, `priority` (`normal`|`high`), `summary_redacted`, `order_id` (nullable), `status` (`open`|`closed`), `created_at`
- **`pending_actions`**:
  - `token_id` (`String(64)`, PK), `session_id` (FK -> `sessions.id` CASCADE), `action`, `payload_json`, `expires_at`, `used_at` (nullable)
- **`order_verifications`**:
  - `id` (PK), `session_id` (FK -> `sessions.id` CASCADE), `order_id`, `verified_at`, `expires_at` (indexed on `(session_id, order_id)`)
- **`verification_attempts`**:
  - `id` (PK), `session_id`, `order_id`, `ip_hash` (HMAC-SHA256 of client IP), `success` (`Boolean`), `at`
