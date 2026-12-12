import type { TicketStatus } from "./types";

export const STAFF_TOKEN_STORAGE_KEY = "dmax_staff_token";

export const TICKET_STATUSES: readonly TicketStatus[] = [
  "open",
  "in_progress",
  "resolved",
  "closed",
];

export const TICKET_STATUS_LABELS: Record<TicketStatus, string> = {
  open: "Open",
  in_progress: "In Progress",
  resolved: "Resolved",
  closed: "Closed",
};

export const AUDIT_EVENT_TYPES = [
  "login_success",
  "login_failure",
  "logout",
  "ticket_view",
  "ticket_status_change",
] as const;

export const STAFF_CONNECTION_ERROR =
  "Unable to connect to the server. Please check your connection and try again.";
export const STAFF_SESSION_EXPIRED_ERROR =
  "Your staff session has expired. Please sign in again.";
export const STAFF_INVALID_CREDENTIALS_ERROR =
  "Invalid username or password.";
export const STAFF_FORBIDDEN_ERROR =
  "Access denied. You do not have permission to view this resource.";

export class StaffApiError extends Error {
  statusCode: number;
  retryAfter?: number;

  constructor(statusCode: number, message: string, retryAfter?: number) {
    super(message);
    this.name = "StaffApiError";
    this.statusCode = statusCode;
    this.retryAfter = retryAfter;
  }
}

export function formatRetryWait(seconds?: number): string {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds <= 0) {
    return "";
  }
  const rounded = Math.ceil(seconds);
  if (rounded >= 60) {
    const mins = Math.ceil(rounded / 60);
    return `${mins} minute${mins === 1 ? "" : "s"} (${rounded}s)`;
  }
  return `${rounded} second${rounded === 1 ? "" : "s"}`;
}

export function formatStaffError(
  statusCode: number,
  options?: { context?: "login" | "session"; retryAfter?: number; detail?: string }
): string {
  const context = options?.context ?? "session";
  if (statusCode === 0) {
    return STAFF_CONNECTION_ERROR;
  }
  if (statusCode === 401) {
    return context === "login"
      ? STAFF_INVALID_CREDENTIALS_ERROR
      : STAFF_SESSION_EXPIRED_ERROR;
  }
  if (statusCode === 403) {
    return STAFF_FORBIDDEN_ERROR;
  }
  if (statusCode === 429) {
    const wait = formatRetryWait(options?.retryAfter);
    return wait
      ? `Too many requests. Please wait ${wait} before trying again.`
      : "Too many requests. Please wait a moment before trying again.";
  }
  if (statusCode >= 500) {
    return STAFF_CONNECTION_ERROR;
  }
  if (options?.detail && options.detail.trim()) {
    return options.detail.trim();
  }
  return STAFF_CONNECTION_ERROR;
}

export function extractRetryAfter(
  headerValue: string | null,
  body?: unknown
): number | undefined {
  const retryHeader = Number(headerValue || "0");
  if (Number.isFinite(retryHeader) && retryHeader > 0) {
    return retryHeader;
  }
  if (body && typeof body === "object" && "retry_after" in body) {
    const val = Number((body as { retry_after?: unknown }).retry_after ?? 0);
    if (Number.isFinite(val) && val > 0) {
      return val;
    }
  }
  return undefined;
}

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

let inMemoryStaffToken: string | null = null;

function resolveSessionStorage(storage?: StorageLike | null): StorageLike | null {
  if (storage !== undefined) {
    return storage;
  }
  if (typeof window !== "undefined" && window.sessionStorage) {
    return window.sessionStorage;
  }
  return null;
}

export function getStaffToken(storage?: StorageLike | null): string | null {
  if (inMemoryStaffToken) {
    return inMemoryStaffToken;
  }
  const store = resolveSessionStorage(storage);
  if (!store) return null;
  try {
    const stored = store.getItem(STAFF_TOKEN_STORAGE_KEY);
    if (stored && stored.trim()) {
      inMemoryStaffToken = stored;
      return stored;
    }
  } catch {
    // Ignore storage access errors
  }
  return null;
}

export function setStaffToken(token: string, storage?: StorageLike | null): void {
  inMemoryStaffToken = token;
  const store = resolveSessionStorage(storage);
  if (!store) return;
  try {
    store.setItem(STAFF_TOKEN_STORAGE_KEY, token);
  } catch {
    // Keep in-memory token even if sessionStorage is unavailable
  }
}

export function clearStaffToken(storage?: StorageLike | null): void {
  inMemoryStaffToken = null;
  const store = resolveSessionStorage(storage);
  if (!store) return;
  try {
    store.removeItem(STAFF_TOKEN_STORAGE_KEY);
  } catch {
    // Ignore storage access errors
  }
}

export function formatAuditDetail(detail: Record<string, string> | null): string {
  if (!detail) return "—";
  if (typeof detail.from === "string" && typeof detail.to === "string") {
    return `${detail.from} -> ${detail.to}`;
  }
  if (typeof detail.reason === "string") {
    return detail.reason.replace(/_/g, " ");
  }
  const entries = Object.entries(detail);
  if (entries.length === 0) return "—";
  return entries.map(([k, v]) => `${k}: ${String(v)}`).join(", ");
}

export function formatIsoTimestamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return date.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}
