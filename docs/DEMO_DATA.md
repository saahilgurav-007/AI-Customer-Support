FICTIONAL TEST DATA - not real credentials

# Synthetic Demo Store Data (Fictional — For Testers Only)

> **Disclaimer:** All products, stock notes, order IDs, tracking numbers, and 6-digit PINs below are completely fictional demo data created for local testing.

## Seeded Products (14 Total)

| SKU | Name | Category | Price | Stock Status | Restock ETA |
|-----|------|----------|-------|--------------|-------------|
| `DMX-LAP-0001` | DMax AeroBook 14 Pro | laptop | $1,199.00 | `in_stock` | — |
| `DMX-PHN-0002` | DMax Pulse X1 5G | smartphone | $699.00 | `in_stock` | — |
| `DMX-EAR-0003` | DMax SonicBuds Pro | audio | $149.00 | `low_stock` | — |
| `DMX-TV-0004` | DMax VisionMax 55" 4K QLED TV | tv | $849.00 | `in_stock` | — |
| `DMX-WCH-0005` | DMax ChronoFit S2 | wearable | $229.00 | `backordered` | 2026-12-18 |
| `DMX-CHG-0006` | DMax VoltGaN 100W 3-Port Charger | accessory | $59.00 | `in_stock` | — |
| `DMX-PWB-0007` | DMax TitanCell 20000mAh Power Bank | accessory | $79.00 | `out_of_stock` | 2026-12-20 |
| `DMX-RTR-0008` | DMax AirMesh AX5400 Wi-Fi 6E Router | networking | $179.00 | `in_stock` | — |
| `DMX-ACC-0009` | DMax USB-C 100W Braided Cable (2m) | accessory | $19.00 | `in_stock` | — |
| `DMX-ACC-0010` | DMax USB-C Fast Charging Cable (1m) | accessory | $14.00 | `low_stock` | — |
| `DMX-ACC-0011` | DMax AeroBook 14 Pro Sleeve | accessory | $39.00 | `in_stock` | — |
| `DMX-ACC-0012` | DMax Pulse X1 5G Protective Case | accessory | $29.00 | `out_of_stock` | 2026-12-22 |
| `DMX-ACC-0013` | DMax VisionMax Ultra HDMI 2.1 Cable (3m) | accessory | $25.00 | `backordered` | 2026-12-19 |
| `DMX-ACC-0014` | DMax ChronoFit S2 Sport Strap (22mm) | accessory | $24.00 | `in_stock` | — |

## Synthetic Demo Orders & PINs (40 Total)

Use these fictional `order_id` + 6-digit `PIN` pairs with `POST /api/orders/verify` during testing:

| Order ID | Status | Total | PIN |
|----------|--------|-------|-----|
| `DMX-100001` | `confirmed` | $699.00 | `606919` |
| `DMX-100002` | `processing` | $149.00 | `606718` |
| `DMX-100003` | `dispatched` | $1,007.00 | `178854` |
| `DMX-100004` | `in_transit` | $229.00 | `838411` |
| `DMX-100005` | `out_for_delivery` | $59.00 | `320461` |
| `DMX-100006` | `delivered` | $93.00 | `451743` |
| `DMX-100007` | `cancelled` | $179.00 | `454349` |
| `DMX-100008` | `confirmed` | $19.00 | `781010` |
| `DMX-100009` | `processing` | $64.00 | `355949` |
| `DMX-100010` | `dispatched` | $39.00 | `643936` |
| `DMX-100011` | `in_transit` | $29.00 | `727579` |
| `DMX-100012` | `out_for_delivery` | $724.00 | `185054` |
| `DMX-100013` | `delivered` | $24.00 | `241863` |
| `DMX-100014` | `cancelled` | $1,199.00 | `304760` |
| `DMX-100015` | `confirmed` | $1,157.00 | `966856` |
| `DMX-100016` | `processing` | $149.00 | `240302` |
| `DMX-100017` | `dispatched` | $849.00 | `127965` |
| `DMX-100018` | `in_transit` | $408.00 | `472864` |
| `DMX-100019` | `out_for_delivery` | $59.00 | `827976` |
| `DMX-100020` | `delivered` | $79.00 | `174538` |
| `DMX-100021` | `cancelled` | $257.00 | `442586` |
| `DMX-100022` | `confirmed` | $19.00 | `391947` |
| `DMX-100023` | `processing` | $14.00 | `928586` |
| `DMX-100024` | `dispatched` | $63.00 | `801746` |
| `DMX-100025` | `in_transit` | $29.00 | `937085` |
| `DMX-100026` | `out_for_delivery` | $25.00 | `198321` |
| `DMX-100027` | `delivered` | $322.00 | `982016` |
| `DMX-100028` | `cancelled` | $1,199.00 | `276128` |
| `DMX-100029` | `confirmed` | $699.00 | `140611` |
| `DMX-100030` | `processing` | $208.00 | `500335` |
| `DMX-100031` | `dispatched` | $849.00 | `131758` |
| `DMX-100032` | `in_transit` | $229.00 | `762606` |
| `DMX-100033` | `out_for_delivery` | $97.00 | `415438` |
| `DMX-100034` | `delivered` | $79.00 | `488253` |
| `DMX-100035` | `cancelled` | $179.00 | `411859` |
| `DMX-100036` | `confirmed` | $48.00 | `629268` |
| `DMX-100037` | `processing` | $14.00 | `695658` |
| `DMX-100038` | `dispatched` | $39.00 | `867730` |
| `DMX-100039` | `in_transit` | $2,427.00 | `636907` |
| `DMX-100040` | `out_for_delivery` | $25.00 | `827715` |
