import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  createRetryClientMessageId,
  formatRateLimitBanner,
  FRIENDLY_CONNECTION_ERROR,
  FRIENDLY_RATE_LIMIT_ERROR,
  getErrorBannerPlacement,
  getQueuedStatusText,
  parseSseBlock,
  resolveSseErrorBanner,
} from "../src/lib/chatUi.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const chatAppPath = path.resolve(__dirname, "../src/components/ChatApp.tsx");

test("error banner placement is directly above ChatInput and scrolled into view", () => {
  assert.equal(getErrorBannerPlacement(), "above-input");

  const src = fs.readFileSync(chatAppPath, "utf8");
  const headerIdx = src.indexOf("<Header");
  const messageListIdx = src.indexOf("<MessageList");
  const bannerIdx = src.indexOf("{bannerError &&");
  const chatInputIdx = src.indexOf("<ChatInput");

  assert.ok(headerIdx !== -1 && messageListIdx !== -1 && bannerIdx !== -1 && chatInputIdx !== -1);
  assert.ok(headerIdx < messageListIdx, "Header must precede MessageList");
  assert.ok(messageListIdx < bannerIdx, "Error banner must appear after MessageList");
  assert.ok(bannerIdx < chatInputIdx, "Error banner must appear directly above ChatInput");
  assert.ok(src.includes("errorBannerRef.current?.scrollIntoView"), "Error banner must scroll into view");
});

test("SSE queued event is parsed and formatted as a calm indicator", () => {
  const parsed = parseSseBlock('event: queued\ndata: {"estimated_wait_seconds": 4.2}');
  assert.deepEqual(parsed, {
    eventName: "queued",
    data: { estimated_wait_seconds: 4.2 },
  });
  assert.equal(getQueuedStatusText(4.2), "Waiting in line... (~5s)");
  assert.equal(getQueuedStatusText(0), "Waiting in line...");
  assert.equal(getQueuedStatusText(null), "");
});

test("rate limit and error banner helpers map codes and generate fresh retry client_message_id", () => {
  assert.equal(resolveSseErrorBanner("rate_limited"), FRIENDLY_RATE_LIMIT_ERROR);
  assert.equal(resolveSseErrorBanner("rate_limit"), FRIENDLY_RATE_LIMIT_ERROR);
  assert.equal(resolveSseErrorBanner("provider_error"), FRIENDLY_CONNECTION_ERROR);
  assert.equal(
    formatRateLimitBanner(12),
    `${FRIENDLY_RATE_LIMIT_ERROR} (Try again in ~12s)`
  );

  const prevId = "msg-1";
  const retryId = createRetryClientMessageId(prevId, () => "msg-2");
  assert.notEqual(retryId, prevId);
  assert.equal(retryId, "msg-2");

  const dedupedRetryId = createRetryClientMessageId("same-id", () => "same-id");
  assert.notEqual(dedupedRetryId, "same-id");
});
