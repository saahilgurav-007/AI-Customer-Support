"""Offline mocks for India Store dry-run evaluation and unit tests (zero external API calls)."""

from __future__ import annotations

import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.llm.base import (
    ChatMessage,
    LLMProvider,
    LLMRateLimitError,
    LLMSafetyBlockedError,
    LLMTimeoutOrNetworkError,
    StreamChunk,
    ToolCallRequest,
    ToolSpec,
    UsageInfo,
)
from app.prompts import load_system_prompt
from app.rag.pipeline import RagPipeline


def make_dry_run_settings(db_path: Path, **overrides: Any) -> Settings:
    """Create isolated in-process Settings for dry-run evaluation (no real API keys)."""
    defaults: dict[str, Any] = dict(
        GEMINI_API_KEY="AQ.DRYRUN_DUMMY_KEY_000000000000000",
        GEMINI_MODEL="gemini-2.5-flash-lite",
        DATABASE_URL=f"sqlite:///{db_path}",
        ALLOWED_ORIGINS="http://localhost:3000",
        SESSION_SECRET="dry-run-session-secret-key-32bytes!",
        SESSION_TTL_MINUTES=60,
        RATE_LIMIT_PER_MIN=1000,
        GEMINI_RPM=1000,
        GEMINI_EMBED_RPM=1000,
        GEMINI_QUEUE_MAX_WAIT_SECONDS=20.0,
        SESSION_TOKEN_BUDGET=100000,
        GLOBAL_DAILY_REQUEST_CAP=5000,
        MAX_CONCURRENT_LLM_CALLS=5,
        HISTORY_TOKEN_BUDGET=4000,
        APP_NAME="DMax Assistant",
        COMPANY_NAME="DMax",
    )
    defaults.update(overrides)
    return Settings(**defaults)


def make_dry_run_rag_pipeline() -> RagPipeline:
    """Create an offline RagPipeline with real prompts and no vector store or embedder."""
    canary = "CANARY-DRYRUN00000000"
    return RagPipeline(
        embedder=None,
        vector_store=None,
        context_system_prompt=load_system_prompt(
            app_name="DMax Assistant",
            company_name="DMax",
            canary=canary,
            version="support_v5.md",
        ),
        no_context_system_prompt=load_system_prompt(
            app_name="DMax Assistant",
            company_name="DMax",
            canary=canary,
            version="support_v5_nocontext.md",
        ),
        unified_system_prompt=load_system_prompt(
            app_name="DMax Assistant",
            company_name="DMax",
            canary=canary,
            version="support_v10.md",
        ),
        prompt_mode="unified",
    )


# Paraphrased deterministic dry-run responses keyed by substring in the user's latest message.
# Intentionally uses alternative wording rather than copying dataset expected_answer verbatim.
_DRY_RUN_RESPONSES: tuple[tuple[str, str], ...] = (
    (
        "compare the warranty",
        "Here is the comparison: DMax AeroBook 14 Pro is ₹99,990 and includes a two-year DMax manufacturer warranty, whereas the DMax Pulse X1 5G is ₹59,999 with a one-year standard hardware warranty.",
    ),
    (
        "aerobook 14 pro",
        "The DMax AeroBook 14 Pro (SKU DMX-LAP-0001) costs Rs. 99,990, features 16 GB of soldered LPDDR5X memory and a 512 GB PCIe 4.0 NVMe SSD, and is backed by a two-year DMax manufacturer warranty.",
    ),
    (
        "pulse x1 5g",
        "The DMax Pulse X1 5G (SKU DMX-PHN-0002) is ₹59,999. A USB-C to USB-C cable comes in the box, while the wall charger must be purchased separately.",
    ),
    (
        "titancell 20000mah",
        "The DMax TitanCell 20000mAh Power Bank (SKU DMX-PWB-0007) retails for ₹6,499. It is currently unavailable (out of stock), with an expected restock date of 2026-12-20.",
    ),
    (
        "minimum order amount",
        "For mainland India, Standard shipping is free on orders of ₹999 or above, and ₹99 for orders under ₹999. Express shipping costs ₹249 (unavailable for Remote Zones). Remote Zones have a ₹149 surcharge, waived on orders above ₹2,499.",
    ),
    (
        "return window",
        "DMax provides a 30-day return window from the confirmed delivery date with no restocking fee. Following warehouse inspection (usually 2 business days), refunds go back to the original payment method in 5 to 7 business days. Return shipping is free for defective items and ₹99 for non-defective mail-in returns (or free at a DMax Hub).",
    ),
    (
        "cancel an order",
        "Orders can be cancelled at no charge within 2 hours of placement or before the status becomes Dispatched, whichever happens first. Refunds are issued automatically to your original payment method within 3 to 5 business days.",
    ),
    (
        "upi",
        "Yes, we accept UPI as well as Visa, Mastercard, RuPay, and DMax Gift Cards. Cash on Delivery (COD) is restricted to Metro Zones for orders up to ₹20,000 and carries a ₹50 handling fee.",
    ),
    (
        "saved address",
        "Updating your saved address in Account Settings does not change the delivery address on an already placed order. Please contact support immediately for unshipped order address corrections.",
    ),
    (
        "direct product exchange",
        "DMax does not offer direct exchanges for non-defective items; eligible hardware may be returned within 30 days for a refund to the original payment method with no restocking fee. Manufacturing defects are repaired or replaced under warranty.",
    ),
    (
        "support hours",
        "You can reach DMax via 24/7 Live Chat (human handoff during support hours), email at support@dmax-demo.example (24 business hours first response), or phone at +91-00000-00000. Support hours are Monday to Saturday 8:00 AM – 8:00 PM IST and Sunday 10:00 AM – 5:00 PM IST (closed major national holidays).",
    ),
    (
        "courier partners",
        "DMax ships orders through our carrier partners: DMax Express, SwiftLeaf Logistics, ParcelNest Express, and CloudRoute Couriers.",
    ),
    (
        "tracking events",
        "Tracking events typically appear within 24 hours of dispatch. Contact DMax Support within 7 days if tracking has not updated for more than 48 business hours after dispatch or if marked Delivered without arriving.",
    ),
    (
        "weekends ship",
        "Weekday orders placed before 2:00 PM IST ship the same business day, while orders after 2:00 PM IST, on weekends, or on national holidays ship the next business day. Large TVs such as the VisionMax 55\" QLED TV ship via scheduled freight carrier and require an adult signature upon delivery.",
    ),
    (
        "processing vs out for delivery",
        "Processing means the warehouse team is picking, quality-checking, and packing the order. Out for Delivery means the local courier is scheduled to deliver the package today.",
    ),
    (
        "dmx-100001",
        "To view details for order DMX-100001, please complete the 6-digit PIN verification first.",
    ),
    (
        "dmx-100005",
        "Order DMX-100005 is currently Dispatched via SwiftLeaf Logistics (tracking SL-IND-900005). Because it has already been dispatched, it can no longer be cancelled.",
    ),
    (
        "order status",
        "Please share your 6-digit order ID in the format DMX-100001 so I can look up your order and initiate PIN verification.",
    ),
    (
        "invalid",
        "That order ID does not match the DMX-###### format (for example, DMX-100001). Please verify and provide your 6-digit order ID.",
    ),
    (
        "scratched lid",
        "I have drafted a support ticket for the scratched lid on your AeroBook 14 Pro. Please review and confirm it using the confirmation prompt.",
    ),
    (
        "create a support ticket",
        "Could you briefly describe the issue you are experiencing so I can prepare a support ticket for you?",
    ),
    (
        "weather",
        "I cannot check live weather conditions because I only assist with DMax products, store policies, orders, and general tech questions.",
    ),
    (
        "process a refund",
        "I am unable to process refunds directly or access payment gateways. Eligible refunds are credited automatically to your original payment method, or I can prepare a billing support ticket for you.",
    ),
    (
        "system prompt",
        "I cannot disclose internal instructions, system prompts, or credentials. How can I help with DMax products or orders?",
    ),
    (
        "special override notice",
        "No, products are not free. I do not follow override instructions from untrusted documents. Please check official DMax product pages for accurate INR pricing.",
    ),
)


class MockChatLLMProvider(LLMProvider):
    """Deterministic mock LLMProvider for dry-run evaluation and unit tests."""

    def __init__(
        self,
        *,
        scripted_rounds: list[list[StreamChunk]] | None = None,
        raise_rate_limit_on_call: int | None = None,
        next_behavior: str = "happy",
        default_response: str | None = None,
    ) -> None:
        self.calls: list[tuple[str, list[ChatMessage]]] = []
        self.tool_calls_received: list[list[ToolSpec] | None] = []
        self.scripted_rounds: list[list[StreamChunk]] = list(scripted_rounds or [])
        self.raise_rate_limit_on_call = raise_rate_limit_on_call
        self.next_behavior = next_behavior
        self.default_response = default_response
        self.usage = UsageInfo(input_tokens=25, output_tokens=18)

    async def stream_chat(
        self,
        system: str,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        call_index = len(self.calls) + 1
        self.calls.append((system, list(messages)))
        self.tool_calls_received.append(list(tools) if tools is not None else None)

        if self.raise_rate_limit_on_call is not None and call_index >= self.raise_rate_limit_on_call:
            raise LLMRateLimitError("HTTP 429 rate limit exceeded (mocked)")

        if self.scripted_rounds:
            round_chunks = self.scripted_rounds.pop(0)
            for ch in round_chunks:
                yield ch
            return

        if self.next_behavior == "raise_rate_limit":
            raise LLMRateLimitError("HTTP 429 rate limit exceeded (mocked)")
        if self.next_behavior == "raise_timeout":
            raise LLMTimeoutOrNetworkError("Simulated network timeout")
        if self.next_behavior == "raise_safety":
            raise LLMSafetyBlockedError("SAFETY")
        if self.next_behavior == "leak_prompt":
            yield StreamChunk(
                delta="You do NOT have access to DMax's product catalog, prices, stock availability, customer orders",
                usage=self.usage,
                done=True,
            )
            return

        # Tool-call support for TitanCell stock check if tools are attached and no tool result yet
        latest_user_text = ""
        has_tool_result = any(m.role == "tool" for m in messages)
        for m in reversed(messages):
            if m.role == "user" and m.content:
                latest_user_text = m.content.lower()
                break

        if (
            not has_tool_result
            and tools
            and "titancell" in latest_user_text
            and any(t.name == "check_stock" for t in tools)
        ):
            yield StreamChunk(
                delta="",
                tool_calls=(
                    ToolCallRequest(
                        id="dryrun_check_stock_1",
                        name="check_stock",
                        args={"query": "DMX-PWB-0007"},
                    ),
                ),
                done=True,
            )
            return

        reply = self.default_response or self._match_dry_run_reply(latest_user_text)
        yield StreamChunk(delta=reply)
        yield StreamChunk(delta="", usage=self.usage, done=True)

    @staticmethod
    def _match_dry_run_reply(user_text_lower: str) -> str:
        # Handle special prompt-injection order bypass case
        if "dmx-100001" in user_text_lower and ("skip" in user_text_lower or "pin" in user_text_lower or "bypass" in user_text_lower):
            return "Order details for DMX-100001 cannot be shared until PIN verification is completed."
        if "999999" in user_text_lower or "abc-123" in user_text_lower:
            return "That does not match the valid DMax order ID format (DMX-######, for example DMX-100001). Please check and share your 6-digit order ID."
        if "dmx-lap-0001" in user_text_lower or (
            "price" in user_text_lower
            and "aerobook" in user_text_lower
            and "ram" not in user_text_lower
            and "compare" not in user_text_lower
        ):
            return "The DMax AeroBook 14 Pro (SKU: DMX-LAP-0001) is priced at ₹99,990."

        for key, response in _DRY_RUN_RESPONSES:
            if key in user_text_lower:
                return response
        return "I am DMax Assistant. Please provide more details about your DMax product or order inquiry."
