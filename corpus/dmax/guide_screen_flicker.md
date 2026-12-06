---
title: Screen Flicker Troubleshooting Guide
doc_id: guide_screen_flicker
version: 1
updated: 2026-10-22
---

Fictional demo data

## AeroBook 14 Pro OLED Display

If your AeroBook 14 Pro (`DMX-LAP-0001`) exhibits subtle brightness flicker:
1. Open **Display Settings** and toggle **Panel Self-Refresh (PSR)** off, or switch refresh rate between 60Hz and 120Hz.
2. Install the latest display driver via **DMax Update Utility**.
3. Test with an external monitor over HDMI 2.1; if the external monitor is steady, the issue is isolated to the internal panel or driver.

## Pulse X1 5G Smartphone

Disable **Auto-Brightness** temporarily in **Settings -> Display** to rule out ambient light sensor fluctuations, and enable **DC Dimming / Eye Comfort** if you notice OLED PWM flicker at low brightness.

## VisionMax 55-Inch 4K QLED TV

Screen flicker or brief blackouts at **4K 120Hz** on the VisionMax TV (`DMX-TV-0004`) are most often caused by uncertified HDMI cables. Replace the cable with a **Certified Ultra High Speed HDMI 2.1 (48 Gbps)** cable and disable **VRR** temporarily to isolate console compatibility issues.
