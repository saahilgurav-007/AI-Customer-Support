import {
  dispatchSseBlock,
  formatActionError,
  formatVerificationError,
  FRIENDLY_CONNECTION_ERROR,
  FRIENDLY_RATE_LIMIT_ERROR,
  SseDispatchHandlers,
} from "./chatUi";
import { PendingActionPayload, RateLimitErrorInfo } from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";

export { FRIENDLY_CONNECTION_ERROR, FRIENDLY_RATE_LIMIT_ERROR };

export interface SessionTokenResult {
  token: string;
  expires_at: string;
}

export interface VerifyOrderResult {
  verified: boolean;
  order_id: string;
  expires_at: string;
}

export interface ConfirmActionResult {
  status: string;
  ticket_id: string;
  category: string;
  priority: string;
  order_id: string | null;
  summary: string;
}

export interface CancelActionResult {
  status: string;
  action: string;
}

export class SessionExpiredError extends Error {
  constructor(message = "Session expired") {
    super(message);
    this.name = "SessionExpiredError";
  }
}

export class RateLimitError extends Error {
  retryAfter: number;
  constructor(info: RateLimitErrorInfo) {
    super(info.message);
    this.name = "RateLimitError";
    this.retryAfter = info.retryAfter;
  }
}

export class VerifyOrderError extends Error {
  statusCode: number;
  retryAfter?: number;
  constructor(statusCode: number, message: string, retryAfter?: number) {
    super(message);
    this.name = "VerifyOrderError";
    this.statusCode = statusCode;
    this.retryAfter = retryAfter;
  }
}

export class ActionDecisionError extends Error {
  statusCode: number;
  terminal: boolean;
  constructor(statusCode: number, message: string, terminal = false) {
    super(message);
    this.name = "ActionDecisionError";
    this.statusCode = statusCode;
    this.terminal = terminal;
  }
}

export async function fetchSessionToken(): Promise<SessionTokenResult> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}/api/session`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
    });
  } catch {
    throw new Error(FRIENDLY_CONNECTION_ERROR);
  }
  if (!res.ok) {
    throw new Error(FRIENDLY_CONNECTION_ERROR);
  }
  return res.json();
}

export type StreamChatHandlers = SseDispatchHandlers;

export type { PendingActionPayload };

export async function streamChat(
  params: {
    token: string;
    conversationId: string | null;
    clientMessageId: string;
    message: string;
    signal?: AbortSignal;
  },
  handlers: StreamChatHandlers
): Promise<void> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}/api/chat`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${params.token}`,
      },
      body: JSON.stringify({
        conversation_id: params.conversationId,
        client_message_id: params.clientMessageId,
        message: params.message,
      }),
      signal: params.signal,
    });
  } catch (err) {
    if ((err as Error)?.name === "AbortError") throw err;
    throw new Error(FRIENDLY_CONNECTION_ERROR);
  }

  if (res.status === 401) {
    throw new SessionExpiredError();
  }

  if (res.status === 429) {
    const retryHeader = Number(res.headers.get("Retry-After") || "5");
    throw new RateLimitError({
      message: FRIENDLY_RATE_LIMIT_ERROR,
      retryAfter: Number.isFinite(retryHeader) && retryHeader > 0 ? retryHeader : 5,
    });
  }

  if (!res.ok) {
    if (res.status >= 500) {
      throw new Error(FRIENDLY_CONNECTION_ERROR);
    }
    let detail = FRIENDLY_CONNECTION_ERROR;
    try {
      const body = await res.json();
      if (body?.detail && typeof body.detail === "string") {
        detail = body.detail;
      }
    } catch {
      // ignore
    }
    throw new Error(detail);
  }

  if (!res.body) {
    throw new Error(FRIENDLY_CONNECTION_ERROR);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let receivedDone = false;
  let receivedErrorEvent = false;

  const processBlock = (block: string) => {
    const outcome = dispatchSseBlock(block, handlers);
    if (outcome.receivedDone) receivedDone = true;
    if (outcome.receivedErrorEvent) receivedErrorEvent = true;
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let sepIdx: number;
      while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, sepIdx).trim();
        buffer = buffer.slice(sepIdx + 2);
        if (block) processBlock(block);
      }
    }
  } catch (err) {
    if ((err as Error)?.name === "AbortError") throw err;
    throw new Error(FRIENDLY_CONNECTION_ERROR);
  }

  if (buffer.trim()) {
    processBlock(buffer.trim());
  }

  if (!receivedDone && !receivedErrorEvent) {
    throw new Error(FRIENDLY_CONNECTION_ERROR);
  }
}

export async function verifyOrder(params: {
  token: string;
  orderId: string;
  pin: string;
}): Promise<VerifyOrderResult> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}/api/orders/verify`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${params.token}`,
      },
      body: JSON.stringify({
        order_id: params.orderId.trim(),
        pin: params.pin.trim(),
      }),
    });
  } catch {
    throw new VerifyOrderError(0, FRIENDLY_CONNECTION_ERROR);
  }

  if (res.status === 429) {
    const retryHeader = Number(res.headers.get("Retry-After") || "0");
    let retryBody = 0;
    try {
      const body = await res.json();
      if (typeof body?.retry_after === "number") retryBody = body.retry_after;
    } catch {
      // ignore
    }
    const retryAfter =
      Number.isFinite(retryHeader) && retryHeader > 0
        ? retryHeader
        : retryBody > 0
          ? retryBody
          : undefined;
    throw new VerifyOrderError(429, formatVerificationError(429, retryAfter), retryAfter);
  }

  if (res.status === 401) {
    let detail = "";
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      // ignore
    }
    if (detail === "Invalid order ID or PIN.") {
      throw new VerifyOrderError(401, formatVerificationError(401));
    }
    throw new SessionExpiredError();
  }

  if (!res.ok) {
    throw new VerifyOrderError(res.status, formatVerificationError(res.status));
  }

  return res.json();
}

async function postActionDecision<T>(
  path: "/api/actions/confirm" | "/api/actions/cancel",
  params: { token: string; actionToken: string }
): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${params.token}`,
      },
      body: JSON.stringify({ token: params.actionToken }),
    });
  } catch {
    throw new ActionDecisionError(0, FRIENDLY_CONNECTION_ERROR);
  }

  if (res.status === 401) {
    throw new SessionExpiredError();
  }

  if (!res.ok) {
    let detail = "";
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      // ignore
    }
    const terminal =
      res.status === 400 || res.status === 403 || res.status === 404 || res.status === 409;
    throw new ActionDecisionError(
      res.status,
      formatActionError(res.status, detail),
      terminal
    );
  }

  return res.json();
}

export function confirmPendingAction(params: {
  token: string;
  actionToken: string;
}): Promise<ConfirmActionResult> {
  return postActionDecision<ConfirmActionResult>("/api/actions/confirm", params);
}

export function cancelPendingAction(params: {
  token: string;
  actionToken: string;
}): Promise<CancelActionResult> {
  return postActionDecision<CancelActionResult>("/api/actions/cancel", params);
}
