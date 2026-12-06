import { RateLimitErrorInfo } from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";

export interface SessionTokenResult {
  token: string;
  expires_at: string;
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

export async function fetchSessionToken(): Promise<SessionTokenResult> {
  const res = await fetch(`${API_BASE}/api/session`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
  });
  if (!res.ok) {
    throw new Error(`Failed to initialize session (${res.status})`);
  }
  return res.json();
}

export interface StreamChatHandlers {
  onMeta?: (data: { conversation_id: string; request_id?: string }) => void;
  onDelta: (text: string) => void;
  onDone?: (data: { status: "complete" | "partial" | "error"; message_id?: string | null }) => void;
  onErrorEvent?: (data: { code: string; message: string }) => void;
}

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
  const res = await fetch(`${API_BASE}/api/chat`, {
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

  if (res.status === 401) {
    throw new SessionExpiredError();
  }

  if (res.status === 429) {
    const retryHeader = Number(res.headers.get("Retry-After") || "5");
    let detail = "Too many requests. Please wait a moment and try again.";
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore JSON parse failure
    }
    throw new RateLimitError({
      message: detail,
      retryAfter: Number.isFinite(retryHeader) && retryHeader > 0 ? retryHeader : 5,
    });
  }

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) {
        detail = typeof body.detail === "string" ? body.detail : "Invalid message input.";
      }
    } catch {
      // ignore
    }
    throw new Error(detail);
  }

  if (!res.body) {
    throw new Error("Streaming response body is empty.");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const processBlock = (block: string) => {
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
    if (dataLines.length === 0) return;
    const rawData = dataLines.join("\n");
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(rawData);
    } catch {
      return;
    }

    if (eventName === "meta" && handlers.onMeta) {
      handlers.onMeta(parsed as { conversation_id: string; request_id?: string });
    } else if (eventName === "delta") {
      if (typeof parsed.text === "string") {
        handlers.onDelta(parsed.text);
      }
    } else if (eventName === "done" && handlers.onDone) {
      handlers.onDone(
        parsed as { status: "complete" | "partial" | "error"; message_id?: string | null }
      );
    } else if (eventName === "error" && handlers.onErrorEvent) {
      handlers.onErrorEvent(parsed as { code: string; message: string });
    }
  };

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

  if (buffer.trim()) {
    processBlock(buffer.trim());
  }
}
