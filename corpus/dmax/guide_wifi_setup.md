---
title: Wi-Fi Setup and Troubleshooting Guide
doc_id: guide_wifi_setup
version: 1
updated: 2026-10-22
---

Fictional demo data

## Initial Setup for AirMesh AX5400

1. Power off your ISP modem, connect an Ethernet cable from the modem to the blue **2.5G WAN port** on the AirMesh AX5400 (`DMX-RTR-0008`), and power both devices on.
2. Wait 2 minutes until the front LED turns **solid white**.
3. Connect to the default Wi-Fi network printed on the bottom label and open `http://dmaxrouter.local` or the DMax Home app to complete setup and enable **WPA3** security.

## LED Status Indicators

- **Solid White**: Online and healthy.
- **Blinking Amber**: Booting or firmware update in progress (do not unplug).
- **Solid Red**: No internet signal detected from the modem; verify the WAN cable and restart the modem.

## Fixing Drops and Slow Speeds

If devices disconnect frequently or speeds drop, place the router at waist height away from thick concrete walls or microwaves. In the router dashboard, switch the 5 GHz channel width from 160 MHz to **80 MHz** to reduce interference.

## Factory Reset

To perform a factory reset, press and hold the recessed **Reset** pinhole on the back for **10 seconds** while powered on until the LED flashes amber.
