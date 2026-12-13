import type {
  PendingActionPayload,
  PendingActionState,
  SourceRef,
} from "./types.ts";

export const FRIENDLY_CONNECTION_ERROR = "Connection lost. Please try again.";
export const FRIENDLY_RATE_LIMIT_ERROR = "I'm getting a lot of requests. Please wait a moment.";

export type BannerPlacement = "above-input";

export interface ParsedSseEvent {
  eventName: string;
  data: Record<string, unknown>;
}

export interface SseDispatchHandlers {
  onMeta?: (data: { conversation_id: string; request_id?: string }) => void;
  onQueued?: (data: { estimated_wait_seconds: number }) => void;
  onToolStatus?: (data: { name: string }) => void;
  onNeedsVerification?: (data: { order_id?: string }) => void;
  onHandoff?: (data: { reason: string; ticket_category: string }) => void;
  onPendingAction?: (data: PendingActionPayload) => void;
  onSources?: (data: { sources: SourceRef[] }) => void;
  onDelta: (text: string) => void;
  onDone?: (data: {
    status: "complete" | "partial" | "error";
    message_id?: string | null;
    cited?: number[];
  }) => void;
  onErrorEvent?: (data: { code: string; message: string }) => void;
}

export function parseSseBlock(block: string): ParsedSseEvent | null {
  const lines = block.split(/\r?\n/);
  let eventName = "message";
  const dataLines: string[] = [];
  for (const line of lines) {
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trim());
    }
  }
  if (dataLines.length === 0) return null;
  try {
    const parsed = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;
    return { eventName, data: parsed };
  } catch {
    return null;
  }
}

export function dispatchSseBlock(
  block: string,
  handlers: SseDispatchHandlers
): { receivedDone: boolean; receivedErrorEvent: boolean } {
  const evt = parseSseBlock(block);
  if (!evt) {
    return { receivedDone: false, receivedErrorEvent: false };
  }
  const { eventName, data: parsed } = evt;

  if (eventName === "meta" && handlers.onMeta) {
    handlers.onMeta(parsed as { conversation_id: string; request_id?: string });
  } else if (eventName === "queued" && handlers.onQueued) {
    const waitSec =
      typeof parsed.estimated_wait_seconds === "number" ? parsed.estimated_wait_seconds : 0;
    handlers.onQueued({ estimated_wait_seconds: waitSec });
  } else if (eventName === "tool_status" && handlers.onToolStatus) {
    const name = typeof parsed.name === "string" ? parsed.name : "";
    handlers.onToolStatus({ name });
  } else if (eventName === "needs_verification" && handlers.onNeedsVerification) {
    const orderId = typeof parsed.order_id === "string" ? parsed.order_id : undefined;
    handlers.onNeedsVerification({ order_id: orderId });
  } else if (eventName === "handoff" && handlers.onHandoff) {
    const reason = typeof parsed.reason === "string" ? parsed.reason : "explicit_human";
    const ticketCategory =
      typeof parsed.ticket_category === "string" ? parsed.ticket_category : "other";
    handlers.onHandoff({ reason, ticket_category: ticketCategory });
  } else if (eventName === "pending_action" && handlers.onPendingAction) {
    if (typeof parsed.token === "string" && typeof parsed.summary === "string") {
      handlers.onPendingAction({
        token: parsed.token,
        action: typeof parsed.action === "string" ? parsed.action : "create_support_ticket",
        summary: parsed.summary,
        category: typeof parsed.category === "string" ? parsed.category : "other",
        priority: typeof parsed.priority === "string" ? parsed.priority : "normal",
        order_id: typeof parsed.order_id === "string" ? parsed.order_id : null,
        expires_at: typeof parsed.expires_at === "string" ? parsed.expires_at : "",
      });
    }
  } else if (eventName === "sources" && handlers.onSources) {
    if (Array.isArray(parsed.sources)) {
      handlers.onSources({ sources: parsed.sources as SourceRef[] });
    }
  } else if (eventName === "delta") {
    if (typeof parsed.text === "string") {
      handlers.onDelta(parsed.text);
    }
  } else if (eventName === "done") {
    if (handlers.onDone) {
      handlers.onDone(
        parsed as {
          status: "complete" | "partial" | "error";
          message_id?: string | null;
          cited?: number[];
        }
      );
    }
    return { receivedDone: true, receivedErrorEvent: false };
  } else if (eventName === "error") {
    if (handlers.onErrorEvent) {
      handlers.onErrorEvent(parsed as { code: string; message: string });
    }
    return { receivedDone: false, receivedErrorEvent: true };
  }
  // Unknown SSE events are intentionally ignored so future backend events never crash older UIs.
  return { receivedDone: false, receivedErrorEvent: false };
}

export function resolveSseErrorBanner(code: string): string {
  if (code === "rate_limited" || code === "rate_limit") {
    return FRIENDLY_RATE_LIMIT_ERROR;
  }
  return FRIENDLY_CONNECTION_ERROR;
}

export function formatRateLimitBanner(retryAfter?: number): string {
  if (typeof retryAfter === "number" && Number.isFinite(retryAfter) && retryAfter > 0) {
    return `${FRIENDLY_RATE_LIMIT_ERROR} (Try again in ~${Math.ceil(retryAfter)}s)`;
  }
  return FRIENDLY_RATE_LIMIT_ERROR;
}

export function getQueuedStatusText(waitSeconds: number | null): string {
  if (waitSeconds === null) return "";
  const rounded = Math.ceil(waitSeconds);
  return rounded >= 1 ? `Waiting in line... (~${rounded}s)` : "Waiting in line...";
}

export function getToolStatusText(toolName: string | null): string {
  if (toolName === null) return "";
  if (toolName === "check_stock") return "Checking stock...";
  if (toolName === "get_order_status") return "Looking up your order...";
  if (toolName === "create_support_ticket") return "Preparing support ticket...";
  return "Working on your request...";
}

export function getHandoffLeadIn(reason: string | null): string {
  switch (reason) {
    case "safety":
      return "Your safety comes first. Please review and confirm the high-priority support ticket below so our team can assist you immediately.";
    case "payment_problem":
      return "I'm sorry you're dealing with a payment or refund issue. Please confirm the support ticket below so our billing team can review it.";
    case "legal_threat":
      return "I want to make sure your concern is handled by the right specialist. Please confirm the support ticket below.";
    case "account_change":
      return "For your security, account changes require a human specialist. Please confirm the support ticket below.";
    case "verification_lockout":
      return "Order verification is temporarily paused. Please confirm the support ticket below so a team member can help.";
    case "consecutive_deflections":
      return "I'm sorry I haven't been able to resolve this directly. Please confirm the support ticket below to connect with our team.";
    default:
      return "I'd be glad to connect you with a person. Please confirm the support ticket below.";
  }
}

export function buildVerifiedOrderFollowUpMessage(orderId: string): string {
  const normalized = orderId.trim().replace(/^#/, "").toUpperCase();
  return `Please check the status of order ${normalized}.`;
}

export function parseRetryAfterSeconds(
  headerValue: string | null,
  body?: unknown
): number | undefined {
  const retryHeader = Number(headerValue || "0");
  if (Number.isFinite(retryHeader) && retryHeader > 0) {
    return retryHeader;
  }
  if (body && typeof body === "object" && "retry_after" in body) {
    const retryBody = (body as { retry_after?: unknown }).retry_after;
    if (typeof retryBody === "number" && Number.isFinite(retryBody) && retryBody > 0) {
      return retryBody;
    }
  }
  return undefined;
}

export function resolveVerificationSessionRefresh(refreshedToken: string | null): {
  refreshed: boolean;
  error: string;
} {
  if (refreshedToken) {
    return {
      refreshed: true,
      error: "Your session refreshed. Please re-enter your PIN and submit again.",
    };
  }
  return {
    refreshed: false,
    error: FRIENDLY_CONNECTION_ERROR,
  };
}

export function formatVerificationError(statusCode: number, retryAfter?: number): string {
  if (statusCode === 429) {
    if (typeof retryAfter === "number" && Number.isFinite(retryAfter) && retryAfter > 0) {
      if (retryAfter >= 60) {
        const mins = Math.ceil(retryAfter / 60);
        return `Verification is temporarily paused. Please wait about ${mins} minute${mins === 1 ? "" : "s"} before trying again.`;
      }
      return `Verification is temporarily paused. Please wait ${Math.ceil(retryAfter)}s before trying again.`;
    }
    return "Verification is temporarily paused. Please wait a moment before trying again.";
  }
  if (statusCode === 0 || statusCode >= 500) {
    return FRIENDLY_CONNECTION_ERROR;
  }
  return "We couldn't verify those details. Please check your Order ID and PIN and try again.";
}

export function formatActionError(statusCode: number, detail?: string): string {
  const low = (detail || "").toLowerCase();
  if (statusCode === 400 || low.includes("expired")) {
    return "This confirmation request has expired. Please ask again if you still need a support ticket.";
  }
  if (statusCode === 409 || low.includes("already been used") || low.includes("cancelled")) {
    return "This request has already been confirmed or cancelled.";
  }
  if (statusCode === 403 || statusCode === 404) {
    return "This confirmation request is invalid or no longer active. Please ask again to create a new ticket.";
  }
  if (statusCode === 429) {
    return "You've reached the ticket limit for this session. Please wait before creating another ticket.";
  }
  return "Unable to update this support ticket right now. Please try again.";
}

export function createPendingActionState(
  payload: PendingActionPayload,
  handoffReason: string | null = null
): PendingActionState {
  return {
    token: payload.token,
    action: payload.action,
    summary: payload.summary,
    category: payload.category,
    priority: payload.priority,
    orderId: payload.order_id ?? null,
    expiresAt: payload.expires_at,
    handoffReason,
    status: "idle",
    ticketId: null,
    feedbackMessage: null,
  };
}

export function beginPendingActionTransition(
  state: PendingActionState | null,
  mode: "confirm" | "cancel"
): { state: PendingActionState | null; started: boolean } {
  if (!state) return { state: null, started: false };
  if (state.status !== "idle" && state.status !== "error") {
    return { state, started: false };
  }
  return {
    state: {
      ...state,
      status: mode === "confirm" ? "confirming" : "cancelling",
      feedbackMessage: null,
    },
    started: true,
  };
}

export function completePendingActionConfirm(
  state: PendingActionState | null,
  ticketId: string,
  options?: { duplicate?: boolean; message?: string }
): PendingActionState | null {
  if (!state) return null;
  const feedbackMessage = options?.duplicate
    ? options.message?.trim() ||
      `An open support ticket (${ticketId}) already exists for this order and category.`
    : `Support ticket ${ticketId} created.`;
  return {
    ...state,
    status: "confirmed",
    ticketId,
    feedbackMessage,
  };
}

export function completePendingActionCancel(
  state: PendingActionState | null
): PendingActionState | null {
  if (!state) return null;
  return {
    ...state,
    status: "cancelled",
    feedbackMessage: "Support ticket request cancelled.",
  };
}

export function failPendingAction(
  state: PendingActionState | null,
  message: string,
  terminal = false
): PendingActionState | null {
  if (!state) return null;
  return {
    ...state,
    status: terminal ? "cancelled" : "error",
    feedbackMessage: message,
  };
}

export function getErrorBannerPlacement(): BannerPlacement {
  return "above-input";
}

export function createRetryClientMessageId(
  previousClientMessageId: string | null,
  idFactory: () => string
): string {
  let next = idFactory();
  if (previousClientMessageId && next === previousClientMessageId) {
    next = `${idFactory()}-retry`;
  }
  return next;
}

export function selectCitedSources(
  sources?: SourceRef[],
  cited?: number[]
): SourceRef[] {
  if (!sources || sources.length === 0 || !cited || cited.length === 0) {
    return [];
  }
  const citedSet = new Set(cited);
  const seenN = new Set<number>();
  const seenKeys = new Set<string>();
  const out: SourceRef[] = [];
  for (const src of sources) {
    if (!citedSet.has(src.n) || seenN.has(src.n)) {
      continue;
    }
    const key = `${src.doc_id}\0${src.title}\0${src.section}`;
    if (seenKeys.has(key)) {
      continue;
    }
    seenN.add(src.n);
    seenKeys.add(key);
    out.push(src);
  }
  return out;
}
