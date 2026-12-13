import {
  extractRetryAfter,
  formatStaffError,
  StaffApiError,
} from "./staffUi";
import type {
  DocumentActionType,
  DocumentStatus,
  StaffAuditListResponse,
  StaffDocument,
  StaffDocumentListResponse,
  StaffLoginResponse,
  StaffTicket,
  StaffTicketListResponse,
  StaffUser,
  TicketStatus,
} from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";

async function parseJsonSafe(res: Response): Promise<unknown> {
  try {
    return await res.json();
  } catch {
    return null;
  }
}

async function staffRequest<T>(
  path: string,
  options: {
    method?: "GET" | "POST" | "PATCH";
    token?: string;
    body?: unknown;
    context?: "login" | "session";
  } = {}
): Promise<T> {
  const headers: Record<string, string> = {};
  if (options.body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  if (options.token) {
    headers["Authorization"] = `Bearer ${options.token}`;
  }

  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      method: options.method ?? "GET",
      headers,
      body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
    });
  } catch {
    throw new StaffApiError(0, formatStaffError(0, { context: options.context }));
  }

  if (!res.ok) {
    const body = await parseJsonSafe(res);
    const detail =
      body && typeof body === "object" && typeof (body as { detail?: unknown }).detail === "string"
        ? (body as { detail: string }).detail
        : undefined;
    const retryAfter =
      res.status === 429
        ? extractRetryAfter(res.headers.get("Retry-After"), body)
        : undefined;
    throw new StaffApiError(
      res.status,
      formatStaffError(res.status, {
        context: options.context,
        retryAfter,
        detail,
      }),
      retryAfter
    );
  }

  return (await res.json()) as T;
}

export async function staffLogin(
  username: string,
  password: string
): Promise<StaffLoginResponse> {
  return staffRequest<StaffLoginResponse>("/api/staff/login", {
    method: "POST",
    body: { username, password },
    context: "login",
  });
}

export async function staffLogout(token: string): Promise<{ status: string }> {
  return staffRequest<{ status: string }>("/api/staff/logout", {
    method: "POST",
    token,
  });
}

export async function fetchStaffMe(token: string): Promise<StaffUser> {
  return staffRequest<StaffUser>("/api/staff/me", {
    method: "GET",
    token,
  });
}

export async function fetchStaffTickets(
  token: string,
  params: { status?: TicketStatus | ""; limit?: number; offset?: number } = {}
): Promise<StaffTicketListResponse> {
  const search = new URLSearchParams();
  if (params.status) {
    search.set("status", params.status);
  }
  if (typeof params.limit === "number") {
    search.set("limit", String(params.limit));
  }
  if (typeof params.offset === "number") {
    search.set("offset", String(params.offset));
  }
  const qs = search.toString();
  return staffRequest<StaffTicketListResponse>(
    `/api/staff/tickets${qs ? `?${qs}` : ""}`,
    {
      method: "GET",
      token,
    }
  );
}

export async function fetchStaffTicketDetail(
  token: string,
  ticketId: string
): Promise<StaffTicket> {
  return staffRequest<StaffTicket>(
    `/api/staff/tickets/${encodeURIComponent(ticketId)}`,
    {
      method: "GET",
      token,
    }
  );
}

export async function updateStaffTicketStatus(
  token: string,
  ticketId: string,
  status: TicketStatus
): Promise<StaffTicket> {
  return staffRequest<StaffTicket>(
    `/api/staff/tickets/${encodeURIComponent(ticketId)}/status`,
    {
      method: "PATCH",
      token,
      body: { status },
    }
  );
}

export async function fetchStaffAuditLog(
  token: string,
  params: { eventType?: string; limit?: number; offset?: number } = {}
): Promise<StaffAuditListResponse> {
  const search = new URLSearchParams();
  if (params.eventType) {
    search.set("event_type", params.eventType);
  }
  if (typeof params.limit === "number") {
    search.set("limit", String(params.limit));
  }
  if (typeof params.offset === "number") {
    search.set("offset", String(params.offset));
  }
  const qs = search.toString();
  return staffRequest<StaffAuditListResponse>(
    `/api/staff/audit${qs ? `?${qs}` : ""}`,
    {
      method: "GET",
      token,
    }
  );
}

export async function fetchStaffDocuments(
  token: string,
  params: { status?: DocumentStatus | ""; limit?: number; offset?: number } = {}
): Promise<StaffDocumentListResponse> {
  const search = new URLSearchParams();
  if (params.status) {
    search.set("status", params.status);
  }
  if (typeof params.limit === "number") {
    search.set("limit", String(params.limit));
  }
  if (typeof params.offset === "number") {
    search.set("offset", String(params.offset));
  }
  const qs = search.toString();
  return staffRequest<StaffDocumentListResponse>(
    `/api/staff/documents${qs ? `?${qs}` : ""}`,
    {
      method: "GET",
      token,
    }
  );
}

export async function fetchStaffDocumentDetail(
  token: string,
  docId: string
): Promise<StaffDocument> {
  return staffRequest<StaffDocument>(
    `/api/staff/documents/${encodeURIComponent(docId)}`,
    {
      method: "GET",
      token,
    }
  );
}

export async function uploadStaffDocument(
  token: string,
  title: string,
  content: string
): Promise<StaffDocument> {
  return staffRequest<StaffDocument>("/api/staff/documents", {
    method: "POST",
    token,
    body: { title, content },
  });
}

export async function performStaffDocumentAction(
  token: string,
  docId: string,
  action: DocumentActionType
): Promise<StaffDocument> {
  return staffRequest<StaffDocument>(
    `/api/staff/documents/${encodeURIComponent(docId)}/${action}`,
    {
      method: "POST",
      token,
    }
  );
}
