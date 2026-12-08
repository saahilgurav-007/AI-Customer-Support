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
