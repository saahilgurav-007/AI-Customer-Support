export const FRIENDLY_CONNECTION_ERROR = "Connection lost. Please try again.";
export const FRIENDLY_RATE_LIMIT_ERROR = "I'm getting a lot of requests. Please wait a moment.";

export type BannerPlacement = "above-input";

export interface ParsedSseEvent {
  eventName: string;
  data: Record<string, unknown>;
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
