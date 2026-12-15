"""Deterministic, idempotent synthetic store data seeder (no Faker): python -m app.tools.seed_data."""

from __future__ import annotations

import argparse
import random
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from app.config import BACKEND_DIR, get_database_url
from app.db import create_db_engine, create_session_factory, ensure_database_migrated
from app.logging_config import setup_logging
from app.models import Order, OrderItem, Product
from app.security import hash_pin
from app.store_tools import format_inr

REPO_ROOT = BACKEND_DIR.parent
DEFAULT_DEMO_DATA_PATH = REPO_ROOT / "docs" / "DEMO_DATA.md"

ORDER_STATUSES: tuple[str, ...] = (
    "confirmed",
    "processing",
    "dispatched",
    "in_transit",
    "out_for_delivery",
    "delivered",
    "cancelled",
)


@dataclass(frozen=True, slots=True)
class SeedProduct:
    sku: str
    name: str
    category: str
    price_cents: int
    stock_status: str
    stock_note: str | None
    restock_eta: str | None


# First 8 products match corpus/dmax/product_*.md SKUs, names, and prices exactly.
SEED_PRODUCTS: tuple[SeedProduct, ...] = (
    SeedProduct(
        sku="DMX-LAP-0001",
        name="DMax AeroBook 14 Pro",
        category="laptop",
        price_cents=9999000,
        stock_status="in_stock",
        stock_note="Ready to ship from fulfillment center",
        restock_eta=None,
    ),
    SeedProduct(
        sku="DMX-PHN-0002",
        name="DMax Pulse X1 5G",
        category="smartphone",
        price_cents=5999900,
        stock_status="in_stock",
        stock_note="Unlocked India model available for standard or express dispatch",
        restock_eta=None,
    ),
    SeedProduct(
        sku="DMX-EAR-0003",
        name="DMax SonicBuds Pro",
        category="audio",
        price_cents=1299900,
        stock_status="low_stock",
        stock_note="Low stock in regional warehouse; may ship in 1-2 business days",
        restock_eta=None,
    ),
    SeedProduct(
        sku="DMX-TV-0004",
        name='DMax VisionMax 55" 4K QLED TV',
        category="tv",
        price_cents=6999000,
        stock_status="in_stock",
        stock_note="Ships via scheduled freight carrier",
        restock_eta=None,
    ),
    SeedProduct(
        sku="DMX-WCH-0005",
        name="DMax ChronoFit S2",
        category="wearable",
        price_cents=1899900,
        stock_status="backordered",
        stock_note="Temporarily backordered due to seasonal demand",
        restock_eta="2026-12-18",
    ),
    SeedProduct(
        sku="DMX-CHG-0006",
        name="DMax VoltGaN 100W 3-Port Charger",
        category="accessory",
        price_cents=499900,
        stock_status="in_stock",
        stock_note="Ready for same-day dispatch before cutoff",
        restock_eta=None,
    ),
    SeedProduct(
        sku="DMX-PWB-0007",
        name="DMax TitanCell 20000mAh Power Bank",
        category="accessory",
        price_cents=649900,
        stock_status="out_of_stock",
        stock_note="Currently out of stock",
        restock_eta="2026-12-20",
    ),
    SeedProduct(
        sku="DMX-RTR-0008",
        name="DMax AirMesh AX5400 Wi-Fi 6E Router",
        category="networking",
        price_cents=1499900,
        stock_status="in_stock",
        stock_note="Available for online order and Metro hub pickup",
        restock_eta=None,
    ),
    # 6 additional accessories with spread of stock statuses & overlapping keywords for disambiguation tests
    SeedProduct(
        sku="DMX-ACC-0009",
        name="DMax USB-C 100W Braided Cable (2m)",
        category="accessory",
        price_cents=149900,
        stock_status="in_stock",
        stock_note="Available for immediate dispatch",
        restock_eta=None,
    ),
    SeedProduct(
        sku="DMX-ACC-0010",
        name="DMax USB-C Fast Charging Cable (1m)",
        category="accessory",
        price_cents=99900,
        stock_status="low_stock",
        stock_note="Low stock remaining",
        restock_eta=None,
    ),
    SeedProduct(
        sku="DMX-ACC-0011",
        name="DMax AeroBook 14 Pro Sleeve",
        category="accessory",
        price_cents=299900,
        stock_status="in_stock",
        stock_note="Padded water-resistant laptop sleeve in stock",
        restock_eta=None,
    ),
    SeedProduct(
        sku="DMX-ACC-0012",
        name="DMax Pulse X1 5G Protective Case",
        category="accessory",
        price_cents=199900,
        stock_status="out_of_stock",
        stock_note="Currently out of stock",
        restock_eta="2026-12-22",
    ),
    SeedProduct(
        sku="DMX-ACC-0013",
        name="DMax VisionMax Ultra HDMI 2.1 Cable (3m)",
        category="accessory",
        price_cents=179900,
        stock_status="backordered",
        stock_note="Backordered; next shipment arriving soon",
        restock_eta="2026-12-19",
    ),
    SeedProduct(
        sku="DMX-ACC-0014",
        name="DMax ChronoFit S2 Sport Strap (22mm)",
        category="accessory",
        price_cents=149900,
        stock_status="in_stock",
        stock_note="In stock in slate black",
        restock_eta=None,
    ),
)

_CARRIERS = ("DMax Express", "SwiftLeaf Logistics", "ParcelNest Express", "CloudRoute Couriers")


def parse_corpus_product_prices(corpus_dir: Path | None = None) -> dict[str, tuple[str, int]]:
    """Parse exact SKU -> (product_name, price_cents) from corpus/dmax/product_*.md."""
    target_dir = corpus_dir or (REPO_ROOT / "corpus" / "dmax")
    found: dict[str, tuple[str, int]] = {}
    pat = re.compile(
        r"\*\*([^*]+)\*\*\s*\(`SKU:\s*(DMX-[A-Z]+-\d{4})`\).*?priced at\s*\*\*₹(\d[\d,]*(?:\.\d{2})?)\*\*",
        re.DOTALL,
    )
    for path in sorted(target_dir.glob("product_*.md")):
        text = path.read_text(encoding="utf-8")
        m = pat.search(text)
        if not m:
            raise ValueError(f"Could not parse product SKU/name/price from {path.name}")
        name = m.group(1).strip()
        sku = m.group(2).strip()
        amount = m.group(3).replace(",", "")
        if "." in amount:
            whole, paise = amount.split(".")
            price_cents = int(whole) * 100 + int(paise)
        else:
            price_cents = int(amount) * 100
        found[sku] = (name, price_cents)
    return found


def _build_demo_credentials_markdown(demo_rows: list[dict[str, str]]) -> str:
    lines = [
        "FICTIONAL TEST DATA - not real credentials",
        "",
        "# Synthetic Demo Store Data (Fictional — For Testers Only)",
        "",
        "> **Disclaimer:** All products, stock notes, order IDs, tracking numbers, and 6-digit PINs below are completely fictional demo data created for local testing.",
        "",
        "## Seeded Products (14 Total)",
        "",
        "| SKU | Name | Category | Price | Stock Status | Restock ETA |",
        "|-----|------|----------|-------|--------------|-------------|",
    ]
    for p in SEED_PRODUCTS:
        lines.append(
            f"| `{p.sku}` | {p.name} | {p.category} | {format_inr(p.price_cents)} | `{p.stock_status}` | {p.restock_eta or '—'} |"
        )
    lines.extend(
        [
            "",
            "## Synthetic Demo Orders & PINs (40 Total)",
            "",
            "Use these fictional `order_id` + 6-digit `PIN` pairs with `POST /api/orders/verify` during testing:",
            "",
            "| Order ID | Status | Total | PIN |",
            "|----------|--------|-------|-----|",
        ]
    )
    for r in demo_rows:
        lines.append(f"| `{r['order_id']}` | `{r['status']}` | {r['total']} | `{r['pin']}` |")
    lines.append("")
    return "\n".join(lines)


def seed_store(
    session_factory: sessionmaker[Session],
    *,
    demo_docs_path: Path | None = None,
    preserve_existing_pins: bool = False,
) -> tuple[int, int]:
    """Deterministically seed 14 products and 40 orders (idempotent). Returns (products_count, orders_count)."""
    rng = random.Random(20261211)
    base_time = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    demo_rows: list[dict[str, str]] = []

    with session_factory() as db:
        for p in SEED_PRODUCTS:
            existing_p = db.get(Product, p.sku)
            if existing_p is None:
                db.add(
                    Product(
                        sku=p.sku,
                        name=p.name,
                        category=p.category,
                        price_cents=p.price_cents,
                        stock_status=p.stock_status,
                        stock_note=p.stock_note,
                        restock_eta=p.restock_eta,
                    )
                )
            else:
                existing_p.name = p.name
                existing_p.category = p.category
                existing_p.price_cents = p.price_cents
                existing_p.stock_status = p.stock_status
                existing_p.stock_note = p.stock_note
                existing_p.restock_eta = p.restock_eta
        db.flush()

        for idx in range(1, 41):
            order_id = f"DMX-{100000 + idx}"
            status = ORDER_STATUSES[(idx - 1) % len(ORDER_STATUSES)]
            pin_plain = f"{rng.randint(100000, 999999)}"
            salt_hex = bytes(rng.getrandbits(8) for _ in range(16)).hex()
            pin_hash, pin_salt = hash_pin(pin_plain, salt_hex=salt_hex)

            item_count = 1 if idx % 3 != 0 else 2
            chosen_indices: list[int] = []
            for offset in range(item_count):
                chosen_indices.append((idx + offset * 3) % len(SEED_PRODUCTS))
            items_data: list[tuple[SeedProduct, int]] = []
            total_cents = 0
            for pos, p_idx in enumerate(chosen_indices):
                sp = SEED_PRODUCTS[p_idx]
                qty = 1 if pos == 0 else ((idx % 2) + 1)
                total_cents += sp.price_cents * qty
                items_data.append((sp, qty))

            placed_at = base_time + timedelta(hours=idx * 5)
            dispatched_at = None
            carrier = None
            tracking_number = None
            eta_start = None
            eta_end = None

            if status in ("dispatched", "in_transit", "out_for_delivery", "delivered"):
                dispatched_at = placed_at + timedelta(hours=14)
                has_tv = any(sp.sku == "DMX-TV-0004" for sp, _ in items_data)
                carrier = "DMax Freight" if has_tv else _CARRIERS[idx % len(_CARRIERS)]
                tracking_number = f"DMXTRK{100000 + idx:09d}"
                eta_start = dispatched_at + timedelta(days=2)
                eta_end = dispatched_at + timedelta(days=4)
            elif status in ("confirmed", "processing"):
                eta_start = placed_at + timedelta(days=3)
                eta_end = placed_at + timedelta(days=5)

            existing_o = db.get(Order, order_id)
            if existing_o is None:
                db.add(
                    Order(
                        order_id=order_id,
                        status=status,
                        placed_at=placed_at,
                        dispatched_at=dispatched_at,
                        carrier=carrier,
                        tracking_number=tracking_number,
                        eta_start=eta_start,
                        eta_end=eta_end,
                        total_cents=total_cents,
                        pin_hash=pin_hash,
                        pin_salt=pin_salt,
                    )
                )
            else:
                existing_o.status = status
                existing_o.placed_at = placed_at
                existing_o.dispatched_at = dispatched_at
                existing_o.carrier = carrier
                existing_o.tracking_number = tracking_number
                existing_o.eta_start = eta_start
                existing_o.eta_end = eta_end
                existing_o.total_cents = total_cents
                if not preserve_existing_pins:
                    existing_o.pin_hash = pin_hash
                    existing_o.pin_salt = pin_salt

            db.execute(delete(OrderItem).where(OrderItem.order_id == order_id))
            for sp, qty in items_data:
                db.add(
                    OrderItem(
                        order_id=order_id,
                        sku=sp.sku,
                        product_name=sp.name,
                        qty=qty,
                        unit_price_cents=sp.price_cents,
                    )
                )

            demo_rows.append(
                {
                    "order_id": order_id,
                    "status": status,
                    "total": format_inr(total_cents),
                    "pin": pin_plain,
                }
            )

        db.commit()
        p_count = len(db.execute(select(Product.sku)).scalars().all())
        o_count = len(db.execute(select(Order.order_id)).scalars().all())

    if demo_docs_path is not None:
        demo_docs_path.parent.mkdir(parents=True, exist_ok=True)
        demo_docs_path.write_text(_build_demo_credentials_markdown(demo_rows), encoding="utf-8")

    return p_count, o_count


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Seed synthetic DMax store products and orders.")
    parser.add_argument("--no-docs", action="store_true", help="Do not write docs/DEMO_DATA.md.")
    parser.add_argument(
        "--preserve-pins",
        action="store_true",
        help="Keep existing order PIN hashes/salts untouched when updating existing orders.",
    )
    args = parser.parse_args(argv)

    setup_logging()
    db_url = get_database_url()
    engine = create_db_engine(db_url)
    ensure_database_migrated(engine, db_url)
    session_factory = create_session_factory(engine)
    try:
        docs_target = None if args.no_docs else DEFAULT_DEMO_DATA_PATH
        p_count, o_count = seed_store(
            session_factory,
            demo_docs_path=docs_target,
            preserve_existing_pins=args.preserve_pins,
        )
    finally:
        engine.dispose()

    # Never print any order PINs to stdout or logs.
    print(f"Seeded {p_count} products and {o_count} orders cleanly (idempotent).")
    if not args.no_docs:
        print(f"Updated demo credentials file: {DEFAULT_DEMO_DATA_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
