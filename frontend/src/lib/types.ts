export type MessageRole = "user" | "assistant";

export type MessageStatus = "streaming" | "complete" | "partial" | "error";

export interface ChatMessageItem {
  id: string;
  role: MessageRole;
  content: string;
  status: MessageStatus;
}

export type ConnectionStatus = "connecting" | "ready" | "error";

export interface RateLimitErrorInfo {
  message: string;
  retryAfter: number;
}
