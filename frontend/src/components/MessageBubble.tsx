"use client";

import { ChatMessageItem } from "@/lib/types";

interface MessageBubbleProps {
  message: ChatMessageItem;
}

export function MessageBubble({ message }: MessageBubbleProps) {
  const isUser = message.role === "user";

  return (
    <div
      className={`flex w-full animate-msg-enter ${isUser ? "justify-end" : "justify-start"}`}
    >
      <div
        className="max-w-[85%] sm:max-w-[75%] px-3.5 py-2.5 rounded-[var(--radius-md)] text-sm whitespace-pre-wrap break-words border"
        style={
          isUser
            ? {
                backgroundColor: "var(--primary)",
                color: "var(--on-primary)",
                borderColor: "var(--primary)",
              }
            : message.status === "error"
              ? {
                  backgroundColor: "var(--error-bg)",
                  color: "var(--error-text)",
                  borderColor: "var(--border)",
                }
              : {
                  backgroundColor: "var(--surface)",
                  color: "var(--text)",
                  borderColor: "var(--border)",
                }
        }
      >
        {message.content}
        {message.status === "partial" && (
          <span
            className="block mt-1 text-xs opacity-80"
            style={{ color: isUser ? "var(--on-primary)" : "var(--text-muted)" }}
          >
            (Response interrupted)
          </span>
        )}
      </div>
    </div>
  );
}
