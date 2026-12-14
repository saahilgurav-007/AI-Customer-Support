"""Phase 5.3 tests: INR formatting, India corpus/seed alignment, and safe data-update behavior."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import select

from app.db import create_db_engine, create_session_factory, ensure_database_migrated
from app.llm.base import EmbeddingBatchResult, EmbeddingProvider
from app.models import (
    DocumentRecord,
    Order,
    OrderItem,
    Product,
    SessionRecord,
    StaffUser,
    Ticket,
    UploadedDocument,
)
from app.rag.ingest import ingest_corpus
from app.rag.vector_store import LocalQdrantVectorStore
from app.security import hash_password, hash_pin
from app.store_tools import format_inr
from app.tools.check_faithfulness import extract_claims, find_ungrounded_claims
from app.tools.eval_e2e import normalize_for_scoring
from app.tools.seed_data import SEED_PRODUCTS, parse_corpus_product_prices, seed_store


class _FakeEmbedder(EmbeddingProvider):
    @property
    def model_name(self) -> str:
        return "fake-embed-8"

    def embed_documents(self, texts: list[str]) -> EmbeddingBatchResult:
        vectors = [[float((i % 5) + 1) / 10.0] * 8 for i, _ in enumerate(texts)]
        return EmbeddingBatchResult(vectors=vectors, vector_size=8, normalized=True, api_calls=1)

    def embed_query(self, text: str) -> list[float]:
        return [0.5] * 8


def test_format_inr_indian_digit_grouping() -> None:
    assert format_inr(0) == "₹0"
    assert format_inr(99900) == "₹999"
    assert format_inr(99950) == "₹999.50"
    assert format_inr(499900) == "₹4,999"
    assert format_inr(1299900) == "₹12,999"
    assert format_inr(9999000) == "₹99,990"
    assert format_inr(10000000) == "₹1,00,000"
    assert format_inr(1234567800) == "₹1,23,45,678"
    assert format_inr(-24900) == "-₹249"


def test_corpus_and_seed_prices_match_in_inr() -> None:
    corpus_prices = parse_corpus_product_prices()
    assert len(corpus_prices) == 8
    seed_by_sku = {p.sku: p for p in SEED_PRODUCTS}
    for sku, (name, price_cents) in corpus_prices.items():
        assert sku in seed_by_sku
        assert seed_by_sku[sku].name == name
        assert seed_by_sku[sku].price_cents == price_cents


def test_faithfulness_and_eval_normalizer_support_rupee() -> None:
    reply = "The AeroBook 14 Pro costs ₹99,990 [S1] and shipping is free over ₹999 [S2]."
    claims = extract_claims(reply)
    assert "₹99,990" in claims
    assert "₹999" in claims
    assert find_ungrounded_claims(
        reply,
        ["The AeroBook 14 Pro is priced at ₹99,990.", "Orders of ₹999 or more qualify."],
    ) == []
    assert normalize_for_scoring("₹ 99,990.00") == "₹99990"


def test_seed_store_preserve_pins_updates_prices_without_touching_pins_tickets_staff_or_uploads(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "temp_update.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    engine = create_db_engine(db_url)
    ensure_database_migrated(engine, db_url)
    sf = create_session_factory(engine)

    try:
        custom_hash, custom_salt = hash_pin("654321", salt_hex="aa" * 16)
        pw_hash, pw_salt = hash_password("TempPass123!")
        now = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)

        with sf() as db:
            db.add(
                Product(
                    sku="DMX-LAP-0001",
                    name="DMax AeroBook 14 Pro",
                    category="laptop",
                    price_cents=119900,  # legacy USD cents
                    stock_status="in_stock",
                    stock_note="Ready",
                    restock_eta=None,
                )
            )
            db.add(
                Order(
                    order_id="DMX-100001",
                    status="confirmed",
                    placed_at=now,
                    dispatched_at=None,
                    carrier=None,
                    tracking_number=None,
                    eta_start=None,
                    eta_end=None,
                    total_cents=119900,
                    pin_hash=custom_hash,
                    pin_salt=custom_salt,
                )
            )
            db.add(
                OrderItem(
                    order_id="DMX-100001",
                    sku="DMX-LAP-0001",
                    product_name="DMax AeroBook 14 Pro",
                    qty=1,
                    unit_price_cents=119900,
                )
            )
            db.add(SessionRecord(id="sess-test", expires_at=now + timedelta(hours=1)))
            db.flush()
            db.add(
                Ticket(
                    ticket_id="TCK-900001",
                    session_id="sess-test",
                    order_id="DMX-100001",
                    category="order_issue",
                    summary_redacted="Existing ticket",
                    priority="normal",
                    status="open",
                )
            )
            db.add(
                StaffUser(
                    id="staff-id-1",
                    username="staff_keep",
                    role="agent",
                    password_hash=pw_hash,
                    password_salt=pw_salt,
                    is_active=True,
                )
            )
            db.add(
                UploadedDocument(
                    id="upl_keep01",
                    title="Keep Upload",
                    content="Uploaded policy content.",
                    content_hash="abc123",
                    status="approved",
                    uploaded_by="staff-id-1",
                )
            )
            db.commit()

        p_count, o_count = seed_store(sf, demo_docs_path=None, preserve_existing_pins=True)
        assert p_count == 14
        assert o_count == 40

        with sf() as db:
            lap = db.get(Product, "DMX-LAP-0001")
            assert lap is not None and lap.price_cents == 9999000

            order1 = db.get(Order, "DMX-100001")
            assert order1 is not None
            assert order1.pin_hash == custom_hash
            assert order1.pin_salt == custom_salt
            assert order1.total_cents != 119900

            ticket = db.get(Ticket, "TCK-900001")
            assert ticket is not None and ticket.summary_redacted == "Existing ticket"

            staff = db.execute(select(StaffUser).where(StaffUser.username == "staff_keep")).scalar_one_or_none()
            assert staff is not None and staff.password_hash == pw_hash

            upload = db.get(UploadedDocument, "upl_keep01")
            assert upload is not None and upload.status == "approved"
    finally:
        engine.dispose()


def test_incremental_ingest_reembeds_only_changed_corpus_docs_on_temp_data(tmp_path: Path) -> None:
    db_path = tmp_path / "temp_ingest.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    engine = create_db_engine(db_url)
    ensure_database_migrated(engine, db_url)
    sf = create_session_factory(engine)

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "contact_support.md").write_text(
        "---\ntitle: Contact DMax\ndoc_id: contact_support\nversion: 1\nupdated: 2026-10-12\n---\n\n"
        "## Customer Support Hours\n"
        "- **Monday to Saturday**: 8:00 AM – 8:00 PM EST\n\n"
        "## Support Channels\n"
        "- **Phone**: `+1-800-555-0199`\n",
        encoding="utf-8",
    )
    (corpus_dir / "shipping_policy.md").write_text(
        "---\ntitle: Shipping\ndoc_id: shipping_policy\nversion: 1\nupdated: 2026-10-15\n---\n\n"
        "## Fees\n\nFree over $75.00.\n",
        encoding="utf-8",
    )
    (corpus_dir / "warranty_policy.md").write_text(
        "---\ntitle: Warranty\ndoc_id: warranty_policy\nversion: 1\nupdated: 2026-10-15\n---\n\n"
        "## Coverage\n\n1-year standard warranty.\n",
        encoding="utf-8",
    )

    store = LocalQdrantVectorStore(path=str(tmp_path / "qdrant"), collection_name="test_india")
    embedder = _FakeEmbedder()
    card_out = tmp_path / "contact_card.md"

    try:
        first = ingest_corpus(
            session_factory=sf,
            vector_store=store,
            embedder=embedder,
            corpus_dir=corpus_dir,
            expected_dim=8,
            contact_card_path=card_out,
            require_contact_card=True,
        )
        assert first.documents_indexed == 3

        # Modify only 2 docs to INR/India; leave warranty_policy unchanged
        (corpus_dir / "contact_support.md").write_text(
            "---\ntitle: Contact DMax\ndoc_id: contact_support\nversion: 1\nupdated: 2026-10-12\n---\n\n"
            "## Customer Support Hours\n"
            "- **Monday to Saturday**: 8:00 AM – 8:00 PM IST\n\n"
            "## Support Channels\n"
            "- **Phone**: `+91-00000-00000`\n",
            encoding="utf-8",
        )
        (corpus_dir / "shipping_policy.md").write_text(
            "---\ntitle: Shipping\ndoc_id: shipping_policy\nversion: 1\nupdated: 2026-10-15\n---\n\n"
            "## Fees\n\nFree over ₹999.\n",
            encoding="utf-8",
        )

        second = ingest_corpus(
            session_factory=sf,
            vector_store=store,
            embedder=embedder,
            corpus_dir=corpus_dir,
            expected_dim=8,
            contact_card_path=card_out,
            require_contact_card=True,
        )
        assert second.documents_indexed == 2
        assert second.documents_skipped == 1
        assert "+91-00000-00000" in card_out.read_text(encoding="utf-8")

        with sf() as db:
            recs = {r.doc_id: r for r in db.execute(select(DocumentRecord)).scalars().all()}
            assert recs["warranty_policy"].status == "indexed"
            assert recs["shipping_policy"].status == "indexed"
    finally:
        store.close()
        engine.dispose()
