"use client";

export function TypingIndicator() {
  return (
    <div
      className="inline-flex items-center gap-1.5 px-3 py-2 rounded-[var(--radius-md)] border"
      style={{
        backgroundColor: "var(--surface)",
        borderColor: "var(--border)",
      }}
      role="status"
      aria-label="Assistant is typing"
    >
      <span className="typing-dot" />
      <span className="typing-dot" />
      <span className="typing-dot" />
    </div>
  );
}
