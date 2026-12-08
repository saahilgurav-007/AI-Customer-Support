import { RateLimitErrorInfo, SourceRef } from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";

export const FRIENDLY_CONNECTION_ERROR = "Connection lost. Please try again.";
export const FRIENDLY_RATE_LIMIT_ERROR = "I'm getting a lot of requests. Please wait a moment.";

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

export interface StreamChatHandlers {
  onMeta?: (data: { conversation_id: string; request_id?: string }) => void;
  onSources?: (data: { sources: SourceRef[] }) => void;
  onDelta: (text: string) => void;
  onDone?: (data: {
    status: "complete" | "partial" | "error";
    message_id?: string | null;
    cited?: number[];
  }) => void;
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
    } else if (eventName === "sources" && handlers.onSources) {
      if (Array.isArray(parsed.sources)) {
        handlers.onSources({ sources: parsed.sources as SourceRef[] });
      }
    } else if (eventName === "delta") {
      if (typeof parsed.text === "string") {
        handlers.onDelta(parsed.text);
      }
    } else if (eventName === "done") {
      receivedDone = true;
      if (handlers.onDone) {
        handlers.onDone(
          parsed as {
            status: "complete" | "partial" | "error";
            message_id?: string | null;
            cited?: number[];
          }
        );
      }
    } else if (eventName === "error") {
      receivedErrorEvent = true;
      if (handlers.onErrorEvent) {
        handlers.onErrorEvent(parsed as { code: string; message: string });
      }
    }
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
