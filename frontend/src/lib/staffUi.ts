import type {
  DocumentActionType,
  DocumentStatus,
  StaffDocument,
  TicketStatus,
} from "./types";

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

export const DOCUMENT_STATUSES: readonly DocumentStatus[] = [
  "pending",
  "approved",
  "rejected",
  "revoked",
];

export const DOCUMENT_STATUS_LABELS: Record<DocumentStatus, string> = {
  pending: "Pending",
  approved: "Approved",
  rejected: "Rejected",
  revoked: "Revoked",
};

export const MAX_UPLOAD_TITLE_LEN = 200;
export const MAX_UPLOAD_CONTENT_BYTES = 100 * 1024;
const CITATION_LOOKALIKE_RE = /\[\s*S\d+/i;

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
  if (statusCode === 400) {
    return (
      options?.detail?.trim() ||
      "Invalid request. Please check your input and try again."
    );
  }
  if (statusCode === 409) {
    return (
      options?.detail?.trim() ||
      "Conflict: this document or action conflicts with existing data."
    );
  }
  if (statusCode === 413) {
    return (
      options?.detail?.trim() ||
      "Document content exceeds the 100 KB UTF-8 size limit."
    );
  }
  if (statusCode === 503) {
    return (
      options?.detail?.trim() ||
      "Service temporarily unavailable. Please try again shortly."
    );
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

export function getUtf8ByteLength(text: string): number {
  return new TextEncoder().encode(text).length;
}

export function isAllowedDocumentFileName(fileName: string): boolean {
  const lower = fileName.trim().toLowerCase();
  return lower.endsWith(".txt") || lower.endsWith(".md");
}

export function decodeUtf8FileBytes(
  bytes: Uint8Array
): { ok: true; text: string } | { ok: false; error: string } {
  if (bytes.byteLength > MAX_UPLOAD_CONTENT_BYTES) {
    return {
      ok: false,
      error: "File exceeds the 100 KB UTF-8 size limit.",
    };
  }
  let text: string;
  try {
    text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    return {
      ok: false,
      error: "The selected file is not valid UTF-8 text.",
    };
  }
  if (text.includes("\x00") || text.includes("\ufffd")) {
    return {
      ok: false,
      error: "File contains invalid null or replacement characters.",
    };
  }
  if (!text.trim()) {
    return {
      ok: false,
      error: "File content cannot be empty.",
    };
  }
  return { ok: true, text };
}

export function validateDocumentUpload(
  rawTitle: string,
  rawContent: string
):
  | { ok: true; title: string; content: string; byteLength: number }
  | { ok: false; error: string } {
  if (rawTitle.includes("\x00") || rawTitle.includes("\ufffd")) {
    return { ok: false, error: "Title contains invalid characters." };
  }
  for (let i = 0; i < rawTitle.length; i++) {
    const code = rawTitle.charCodeAt(i);
    if (code < 32 || code === 127) {
      return {
        ok: false,
        error: "Title must not contain control characters or newlines.",
      };
    }
  }
  const cleanTitle = rawTitle.trim();
  if (!cleanTitle) {
    return { ok: false, error: "Title cannot be empty." };
  }
  if (cleanTitle.length > MAX_UPLOAD_TITLE_LEN) {
    return {
      ok: false,
      error: `Title cannot exceed ${MAX_UPLOAD_TITLE_LEN} characters.`,
    };
  }
  if (
    cleanTitle.includes("<") ||
    cleanTitle.includes(">") ||
    CITATION_LOOKALIKE_RE.test(cleanTitle)
  ) {
    return {
      ok: false,
      error: "Title must not contain angle brackets or citation-like markers.",
    };
  }

  if (rawContent.includes("\x00")) {
    return { ok: false, error: "Content must not contain null bytes." };
  }
  if (rawContent.includes("\ufffd")) {
    return {
      ok: false,
      error: "Content contains invalid replacement character (U+FFFD).",
    };
  }
  const byteLength = getUtf8ByteLength(rawContent);
  if (byteLength > MAX_UPLOAD_CONTENT_BYTES) {
    return {
      ok: false,
      error: "Content exceeds the 100 KB UTF-8 size limit.",
    };
  }
  if (!rawContent.trim()) {
    return { ok: false, error: "Content cannot be empty." };
  }

  return {
    ok: true,
    title: cleanTitle,
    content: rawContent,
    byteLength,
  };
}

export function canOfferDocumentApprove(
  doc: Pick<StaffDocument, "id" | "status" | "content"> | null,
  openedDocIds: Record<string, boolean>
): boolean {
  if (!doc || doc.status !== "pending") {
    return false;
  }
  return openedDocIds[doc.id] === true && typeof doc.content === "string";
}

export function getAvailableDocumentActions(
  doc: Pick<StaffDocument, "id" | "status" | "content"> | null,
  openedDocIds: Record<string, boolean>
): DocumentActionType[] {
  if (!doc) return [];
  if (doc.status === "pending") {
    const actions: DocumentActionType[] = [];
    if (canOfferDocumentApprove(doc, openedDocIds)) {
      actions.push("approve");
    }
    actions.push("reject");
    return actions;
  }
  if (doc.status === "approved") {
    return ["revoke"];
  }
  return [];
}
