"use client";

import { FormEvent, KeyboardEvent, RefObject, useState } from "react";

interface ChatInputProps {
  appName: string;
  onSend: (text: string) => void;
  disabled?: boolean;
  isStreaming?: boolean;
  inputRef?: RefObject<HTMLTextAreaElement | null>;
}

export function ChatInput({
  appName,
  onSend,
  disabled,
  isStreaming,
  inputRef,
}: ChatInputProps) {
  const [value, setValue] = useState("");
  const trimmed = value.trim();
  const canSend = trimmed.length > 0 && trimmed.length <= 1000 && !disabled && !isStreaming;

  const submit = () => {
    if (!canSend) return;
    onSend(trimmed);
    setValue("");
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    submit();
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  };

  return (
    <div
      className="border-t px-3 pt-2.5 pb-2 shrink-0"
      style={{
        backgroundColor: "var(--surface)",
        borderColor: "var(--border)",
      }}
    >
      <form onSubmit={handleSubmit} className="flex items-end gap-2">
        <label htmlFor="chat-input" className="sr-only">
          Message {appName}
        </label>
        <textarea
          ref={inputRef}
          id="chat-input"
          rows={1}
          maxLength={1000}
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={disabled}
          placeholder="Ask a question..."
          className="flex-1 min-h-[44px] max-h-32 resize-y px-3 py-2.5 rounded-[var(--radius-md)] border text-sm"
          style={{
            backgroundColor: "var(--background)",
            borderColor: "var(--border)",
            color: "var(--text)",
          }}
        />
        <button
          type="submit"
          disabled={!canSend}
          aria-label="Send message"
          className="min-h-[44px] min-w-[44px] flex items-center justify-center rounded-[var(--radius-md)] transition-opacity hover:opacity-90 active:scale-[0.97] disabled:opacity-45 cursor-pointer shrink-0"
          style={{
            backgroundColor: "var(--primary)",
            color: "var(--on-primary)",
          }}
        >
          <svg
            width="20"
            height="20"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <line x1="22" y1="2" x2="11" y2="13" />
            <polygon points="22 2 15 22 11 13 2 9 22 2" />
          </svg>
        </button>
      </form>
      <p
        className="mt-1.5 text-[11px] text-center"
        style={{ color: "var(--text-muted)" }}
      >
        {appName} can make mistakes. Do not enter real personal information.
      </p>
    </div>
  );
}
