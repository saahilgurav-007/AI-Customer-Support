export type MessageRole = "user" | "assistant";

export type MessageStatus = "streaming" | "complete" | "partial" | "error";

export interface SourceRef {
  n: number;
  doc_id: string;
  title: string;
  section: string;
}

export interface ChatMessageItem {
  id: string;
  role: MessageRole;
  content: string;
  status: MessageStatus;
  sources?: SourceRef[];
  cited?: number[];
}

export type ConnectionStatus = "connecting" | "ready" | "error";

export interface RateLimitErrorInfo {
  message: string;
  retryAfter: number;
}

export interface VerificationPromptState {
  orderId: string;
  submitting: boolean;
  error: string | null;
  retryAfter: number | null;
}

export interface HandoffInfo {
  reason: string;
  ticketCategory: string;
}

export type PendingActionStatus =
  | "idle"
  | "confirming"
  | "cancelling"
  | "confirmed"
  | "cancelled"
  | "error";

export interface PendingActionPayload {
  token: string;
  action: string;
  summary: string;
  category: string;
  priority: string;
  order_id?: string | null;
  expires_at: string;
}

export interface PendingActionState {
  token: string;
  action: string;
  summary: string;
  category: string;
  priority: string;
  orderId: string | null;
  expiresAt: string;
  handoffReason: string | null;
  status: PendingActionStatus;
  ticketId: string | null;
  feedbackMessage: string | null;
}

export type StaffRole = "agent" | "admin";

export type TicketStatus = "open" | "in_progress" | "resolved" | "closed";

export interface StaffUser {
  id: string;
  username: string;
  role: StaffRole;
}

export interface StaffLoginResponse {
  token: string;
  expires_at: string;
  user: StaffUser;
}

export interface StaffTicket {
  ticket_id: string;
  category: string;
  priority: string;
  summary_redacted: string;
  order_id: string | null;
  status: TicketStatus;
  created_at: string;
}

export interface StaffTicketListResponse {
  tickets: StaffTicket[];
  total: number;
}

export interface StaffAuditEntry {
  id: number;
  staff_user_id: string | null;
  username: string | null;
  event_type: string;
  target_type: string | null;
  target_id: string | null;
  detail: Record<string, string> | null;
  created_at: string;
}

export interface StaffAuditListResponse {
  entries: StaffAuditEntry[];
  total: number;
}

export type DocumentStatus = "pending" | "approved" | "rejected" | "revoked";

export type DocumentActionType = "approve" | "reject" | "revoke";

export interface StaffDocument {
  id: string;
  title: string;
  content_hash: string;
  status: DocumentStatus;
  chunk_count: number;
  uploaded_by: string;
  uploaded_by_username: string;
  created_at: string;
  reviewed_by: string | null;
  reviewed_by_username: string | null;
  reviewed_at: string | null;
  revoked_by: string | null;
  revoked_by_username: string | null;
  revoked_at: string | null;
  content?: string;
}

export interface StaffDocumentListResponse {
  documents: StaffDocument[];
  total: number;
}
