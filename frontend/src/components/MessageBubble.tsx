"use client";

import { ChatMessageItem } from "@/lib/types";

interface MessageBubbleProps {
  message: ChatMessageItem;
}

export function MessageBubble({ message }: MessageBubbleProps) {
  const isUser = message.role === "user";
  const citedSet = new Set(message.cited ?? []);
  const citedSources =
    !isUser && message.status !== "error" && citedSet.size > 0
      ? (message.sources ?? []).filter((s) => citedSet.has(s.n))
      : [];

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
        {citedSources.length > 0 && (
          <div
            className="mt-2.5 pt-2 border-t text-xs whitespace-normal"
            style={{ borderColor: "var(--border)", color: "var(--text-muted)" }}
          >
            <p className="font-medium mb-1">Sources</p>
            <ul aria-label="Cited sources" className="list-disc pl-4 space-y-0.5">
              {citedSources.map((src) => (
                <li key={src.n} className="break-words">
                  [S{src.n}] {src.title} — {src.section}
                </li>
              ))}
            </ul>
          </div>
        )}
        {message.status === "partial" && (
          <span
            className="block mt-1 text-xs opacity-80"
            style={{ color: isUser ? "var(--on-primary)" : "var(--text-muted)" }}
          >
            (Incomplete response)
          </span>
        )}
      </div>
    </div>
  );
}
