import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  beginPendingActionTransition,
  buildVerifiedOrderFollowUpMessage,
  completePendingActionCancel,
  completePendingActionConfirm,
  createPendingActionState,
  createRetryClientMessageId,
  dispatchSseBlock,
  failPendingAction,
  formatActionError,
  formatRateLimitBanner,
  formatVerificationError,
  FRIENDLY_CONNECTION_ERROR,
  FRIENDLY_RATE_LIMIT_ERROR,
  getErrorBannerPlacement,
  getHandoffLeadIn,
  getQueuedStatusText,
  getToolStatusText,
  parseRetryAfterSeconds,
  parseSseBlock,
  resolveSseErrorBanner,
  resolveVerificationSessionRefresh,
  selectCitedSources,
} from "../src/lib/chatUi.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const chatAppPath = path.resolve(__dirname, "../src/components/ChatApp.tsx");
const messageListPath = path.resolve(__dirname, "../src/components/MessageList.tsx");
const verificationFormPath = path.resolve(__dirname, "../src/components/VerificationForm.tsx");
const pendingActionCardPath = path.resolve(__dirname, "../src/components/PendingActionCard.tsx");
const suggestionChipsPath = path.resolve(__dirname, "../src/components/SuggestionChips.tsx");
const apiPath = path.resolve(__dirname, "../src/lib/api.ts");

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

test("SSE dispatcher handles Phase 3A events and ignores unknown events without crashing", () => {
  const seen = {
    toolStatus: [],
    needsVerification: [],
    handoff: [],
    pendingAction: [],
    deltas: [],
  };

  const handlers = {
    onToolStatus: (d) => seen.toolStatus.push(d),
    onNeedsVerification: (d) => seen.needsVerification.push(d),
    onHandoff: (d) => seen.handoff.push(d),
    onPendingAction: (d) => seen.pendingAction.push(d),
    onDelta: (t) => seen.deltas.push(t),
  };

  dispatchSseBlock('event: tool_status\ndata: {"name": "check_stock"}', handlers);
  dispatchSseBlock('event: needs_verification\ndata: {"order_id": "DMX-100001"}', handlers);
  dispatchSseBlock('event: handoff\ndata: {"reason": "explicit_human", "ticket_category": "other"}', handlers);
  dispatchSseBlock(
    'event: pending_action\ndata: {"token": "signed-tok", "action": "create_support_ticket", "summary": "Need agent", "category": "other", "priority": "normal", "order_id": null, "expires_at": "2026-12-11T13:00:00Z"}',
    handlers
  );
  const unknownRes = dispatchSseBlock('event: unknown_future_event\ndata: {"foo": "bar"}', handlers);
  const doneRes = dispatchSseBlock('event: done\ndata: {"status": "complete", "cited": []}', handlers);

  assert.deepEqual(seen.toolStatus, [{ name: "check_stock" }]);
  assert.deepEqual(seen.needsVerification, [{ order_id: "DMX-100001" }]);
  assert.deepEqual(seen.handoff, [{ reason: "explicit_human", ticket_category: "other" }]);
  assert.equal(seen.pendingAction.length, 1);
  assert.equal(seen.pendingAction[0].token, "signed-tok");
  assert.deepEqual(unknownRes, { receivedDone: false, receivedErrorEvent: false });
  assert.deepEqual(doneRes, { receivedDone: true, receivedErrorEvent: false });
});

test("tool_status text uses calm labels and MessageList shares queued-indicator styling", () => {
  assert.equal(getToolStatusText("check_stock"), "Checking stock...");
  assert.equal(getToolStatusText("get_order_status"), "Looking up your order...");
  assert.equal(getToolStatusText("create_support_ticket"), "Preparing support ticket...");
  assert.equal(getToolStatusText(null), "");

  const msgListSrc = fs.readFileSync(messageListPath, "utf8");
  assert.ok(msgListSrc.includes("getToolStatusText(toolStatusName)"));
  assert.ok(msgListSrc.includes("getQueuedStatusText(queuedWaitSeconds)"));
  assert.ok(msgListSrc.includes('role="status"'));
});

test("pending_action state transitions are double-click safe and map token errors cleanly", () => {
  const initial = createPendingActionState(
    {
      token: "tok-123",
      action: "create_support_ticket",
      summary: "Billing double charge",
      category: "payment_issue",
      priority: "high",
      order_id: "DMX-100001",
      expires_at: "2026-12-11T13:00:00Z",
    },
    "payment_problem"
  );

  assert.equal(initial.status, "idle");
  assert.ok(getHandoffLeadIn(initial.handoffReason).toLowerCase().includes("payment"));

  const firstClick = beginPendingActionTransition(initial, "confirm");
  assert.equal(firstClick.started, true);
  assert.equal(firstClick.state?.status, "confirming");

  // Second click while confirming must be ignored (double-click safe)
  const secondClick = beginPendingActionTransition(firstClick.state, "confirm");
  assert.equal(secondClick.started, false);
  const cancelDuringConfirm = beginPendingActionTransition(firstClick.state, "cancel");
  assert.equal(cancelDuringConfirm.started, false);

  const confirmed = completePendingActionConfirm(firstClick.state, "DMX-T-000001");
  assert.equal(confirmed?.status, "confirmed");
  assert.equal(confirmed?.ticketId, "DMX-T-000001");
  assert.ok(confirmed?.feedbackMessage?.includes("DMX-T-000001"));

  // Further clicks after confirmed or cancelled are blocked
  assert.equal(beginPendingActionTransition(confirmed, "cancel").started, false);
  const cancelled = completePendingActionCancel(initial);
  assert.equal(cancelled?.status, "cancelled");
  assert.equal(beginPendingActionTransition(cancelled, "confirm").started, false);

  // Error recovery & friendly messages for expired, used, rejected tokens
  assert.ok(formatActionError(400, "Action token expired.").toLowerCase().includes("expired"));
  assert.ok(formatActionError(409, "Action token has already been used or cancelled.").toLowerCase().includes("already"));
  assert.ok(formatActionError(403, "Action belongs to another session.").toLowerCase().includes("invalid"));
  assert.ok(formatActionError(429).toLowerCase().includes("limit"));

  const errored = failPendingAction(firstClick.state, formatActionError(400), true);
  assert.equal(errored?.status, "cancelled");
});

test("verification flow never stores PIN in message list, error text, localStorage, URLs, or console", () => {
  const secretPin = "918273";
  const messageList = [];

  // Simulate receiving needs_verification, submitting PIN (not added to messages), and sending follow-up
  const followUp = buildVerifiedOrderFollowUpMessage("dmx-100001");
  assert.equal(followUp, "Please check the status of order DMX-100001.");
  assert.equal(followUp.includes(secretPin), false);

  messageList.push({ id: "u1", role: "user", content: followUp, status: "complete" });
  const err401 = formatVerificationError(401);
  const err429 = formatVerificationError(429, 900);
  assert.equal(err401.includes(secretPin), false);
  assert.equal(err429.includes(secretPin), false);
  assert.ok(err429.toLowerCase().includes("wait"));
  assert.equal(JSON.stringify(messageList).includes(secretPin), false);

  // Inspect frontend components for PIN security, accessibility, and 44px touch targets
  const formSrc = fs.readFileSync(verificationFormPath, "utf8");
  const cardSrc = fs.readFileSync(pendingActionCardPath, "utf8");
  const chipsSrc = fs.readFileSync(suggestionChipsPath, "utf8");
  const chatAppSrc = fs.readFileSync(chatAppPath, "utf8");
  const apiSrc = fs.readFileSync(apiPath, "utf8");

  assert.ok(formSrc.includes('type="password"'));
  assert.ok(formSrc.includes('inputMode="numeric"'));
  assert.ok(formSrc.includes('autoComplete="off"'));
  assert.ok(formSrc.includes('setPin("")'), "PIN must be cleared immediately on submit");
  assert.ok(formSrc.includes("orderIdInputRef.current?.focus()"), "Focus must move to first field");
  assert.ok(formSrc.includes('aria-describedby={activeError ? "verify-form-error" : undefined}'));
  assert.ok(formSrc.includes('htmlFor="verify-order-id"'));
  assert.ok(formSrc.includes('htmlFor="verify-order-pin"'));
  assert.ok(formSrc.includes("min-h-[44px]"));

  assert.ok(cardSrc.includes("min-h-[44px]"));
  assert.ok(chipsSrc.includes('"Talk to a person"'));
  assert.ok(chatAppSrc.includes("chatInputRef.current?.focus()"), "Focus must return to message input");

  for (const src of [formSrc, cardSrc, chatAppSrc, apiSrc]) {
    assert.equal(src.includes("localStorage"), false);
    assert.equal(src.includes("sessionStorage"), false);
    assert.equal(src.includes("console."), false);
  }
});

test("verification handles all failure states and resets stale conversationId on session refresh", () => {
  // 1. All verification failure types map to visible, accurate user messages
  assert.ok(formatVerificationError(401).toLowerCase().includes("order id and pin"));
  assert.ok(formatVerificationError(429, 900).toLowerCase().includes("15 minutes"));
  assert.ok(formatVerificationError(429, 3600).toLowerCase().includes("60 minutes"));
  assert.equal(formatVerificationError(0), FRIENDLY_CONNECTION_ERROR);
  assert.equal(formatVerificationError(500), FRIENDLY_CONNECTION_ERROR);

  // 2. Session refresh helper distinguishes successful refresh from failed refresh
  const refreshedOk = resolveVerificationSessionRefresh("new-tok");
  assert.equal(refreshedOk.refreshed, true);
  assert.ok(refreshedOk.error.toLowerCase().includes("session refreshed"));

  const refreshedFail = resolveVerificationSessionRefresh(null);
  assert.equal(refreshedFail.refreshed, false);
  assert.equal(refreshedFail.error, FRIENDLY_CONNECTION_ERROR);

  // 3. Retry-After parser falls back to JSON body.retry_after when header is absent
  assert.equal(parseRetryAfterSeconds("12", { retry_after: 90 }), 12);
  assert.equal(parseRetryAfterSeconds(null, { retry_after: 900 }), 900);
  assert.equal(parseRetryAfterSeconds(null, {}), undefined);

  // 4. ChatApp must clear stale conversationId when initSession refreshes session and on stream retry
  const chatAppSrc = fs.readFileSync(chatAppPath, "utf8");
  const initSessionBlock = chatAppSrc.slice(
    chatAppSrc.indexOf("const initSession = useCallback"),
    chatAppSrc.indexOf("useEffect(() => {\n    initSession()")
  );
  assert.ok(
    initSessionBlock.includes("setConversationId(null)"),
    "initSession must clear stale conversationId when issuing a new session token"
  );
  assert.ok(
    chatAppSrc.includes("await runStream(refreshed, null)"),
    "SessionExpiredError retry in sendMessage must not reuse the expired session's conversationId"
  );
});

test("confirming a duplicate ticket displays existing ticket notice and number", () => {
  const idle = createPendingActionState(
    {
      token: "t-dup",
      action: "create_support_ticket",
      summary: "Package is overdue.",
      category: "delivery_issue",
      priority: "normal",
      order_id: "DMX-100001",
      expires_at: "2026-12-12T00:00:00Z",
    },
    null
  );
  const dup = completePendingActionConfirm(idle, "DMX-T-000007", {
    duplicate: true,
    message: "An open delivery_issue ticket (DMX-T-000007) already exists for order DMX-100001.",
  });
  assert.equal(dup?.status, "confirmed");
  assert.equal(dup?.ticketId, "DMX-T-000007");
  assert.ok(dup?.feedbackMessage?.includes("DMX-T-000007"));
  assert.ok(dup?.feedbackMessage?.toLowerCase().includes("already exists"));

  const dupFallback = completePendingActionConfirm(idle, "DMX-T-000008", {
    duplicate: true,
  });
  assert.ok(dupFallback?.feedbackMessage?.includes("DMX-T-000008"));
  assert.ok(dupFallback?.feedbackMessage?.toLowerCase().includes("already exists"));
});

test("selectCitedSources filters unused and repeated sources while preserving marker numbers", () => {
  const sources = [
    { n: 1, doc_id: "d1", title: "Doc 1", section: "Sec A" },
    { n: 2, doc_id: "d2", title: "Doc 2", section: "Sec B" },
    { n: 3, doc_id: "d2", title: "Doc 2", section: "Sec B" },
    { n: 4, doc_id: "d3", title: "Doc 3", section: "Sec C" },
  ];
  assert.deepEqual(selectCitedSources(sources, []), []);
  assert.deepEqual(selectCitedSources(sources, undefined), []);
  assert.deepEqual(selectCitedSources(sources, [2, 3, 4]), [
    { n: 2, doc_id: "d2", title: "Doc 2", section: "Sec B" },
    { n: 4, doc_id: "d3", title: "Doc 3", section: "Sec C" },
  ]);
});
