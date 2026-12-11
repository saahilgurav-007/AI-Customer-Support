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
