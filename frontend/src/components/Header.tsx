"use client";

import { ConnectionStatus } from "@/lib/types";

interface HeaderProps {
  appName: string;
  status: ConnectionStatus;
  onNewChat: () => void;
  disabled?: boolean;
}

export function Header({ appName, status, onNewChat, disabled }: HeaderProps) {
  const statusColor =
    status === "ready"
      ? "var(--status-ok)"
      : status === "connecting"
        ? "var(--status-warn)"
        : "var(--status-error)";

  const statusLabel =
    status === "ready"
      ? "Connected"
      : status === "connecting"
        ? "Connecting"
        : "Connection issue";

  return (
    <header
      className="flex items-center justify-between gap-2 px-3 py-2 border-b shrink-0"
      style={{
        backgroundColor: "var(--surface)",
        borderColor: "var(--border)",
      }}
    >
      <div className="flex items-center gap-2.5 min-w-0">
        <span
          className="flex items-center justify-center w-9 h-9 rounded-[var(--radius-md)] shrink-0"
          style={{
            backgroundColor: "var(--primary)",
            color: "var(--on-primary)",
          }}
          aria-hidden="true"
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
          >
            <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
          </svg>
        </span>
        <div className="min-w-0">
          <h1
            className="text-sm font-semibold truncate"
            style={{ color: "var(--text)" }}
          >
            {appName}
          </h1>
          <div className="flex items-center gap-1.5 text-xs" style={{ color: "var(--text-muted)" }}>
            <span
              className="inline-block w-2 h-2 rounded-full shrink-0"
              style={{ backgroundColor: statusColor }}
              aria-hidden="true"
            />
            <span>{statusLabel}</span>
          </div>
        </div>
      </div>

      <button
        type="button"
        onClick={onNewChat}
        disabled={disabled}
        className="min-h-[44px] px-3 rounded-[var(--radius-md)] border text-sm font-medium transition-opacity hover:opacity-85 active:scale-[0.98] disabled:opacity-50 shrink-0 cursor-pointer"
        style={{
          backgroundColor: "var(--surface-subtle)",
          borderColor: "var(--border)",
          color: "var(--text)",
        }}
      >
        New chat
      </button>
    </header>
  );
}
