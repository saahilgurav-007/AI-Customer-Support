"use client";

import { getHandoffLeadIn } from "@/lib/chatUi";
import { PendingActionState } from "@/lib/types";

interface PendingActionCardProps {
  pendingAction: PendingActionState;
  onConfirm: () => void;
  onCancel: () => void;
}

export function PendingActionCard({
  pendingAction,
  onConfirm,
  onCancel,
}: PendingActionCardProps) {
  const isBusy =
    pendingAction.status === "confirming" || pendingAction.status === "cancelling";
  const isDone =
    pendingAction.status === "confirmed" || pendingAction.status === "cancelled";

  return (
    <section
      aria-label="Support ticket confirmation"
      className="w-full max-w-full rounded-[var(--radius-md)] border p-3 space-y-2.5 animate-msg-enter"
      style={{
        backgroundColor: "var(--surface)",
        borderColor: "var(--border)",
        color: "var(--text)",
      }}
    >
      {pendingAction.handoffReason !== null && (
        <p className="text-xs break-words" style={{ color: "var(--text-muted)" }}>
          {getHandoffLeadIn(pendingAction.handoffReason)}
        </p>
      )}

      <div className="space-y-1">
        <h2 className="text-sm font-semibold" style={{ color: "var(--text)" }}>
          Confirm support ticket
        </h2>
        <p className="text-sm break-words" style={{ color: "var(--text)" }}>
          {pendingAction.summary}
        </p>
        <p className="text-xs break-words" style={{ color: "var(--text-muted)" }}>
          Category: {pendingAction.category} · Priority: {pendingAction.priority}
          {pendingAction.orderId ? ` · Order: ${pendingAction.orderId}` : ""}
        </p>
      </div>

      {!isDone && (
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={isBusy || isDone}
            onClick={onConfirm}
            className="min-h-[44px] px-4 py-2 rounded-[var(--radius-sm)] text-sm font-medium transition-opacity hover:opacity-90 disabled:opacity-50 cursor-pointer"
            style={{
              backgroundColor: "var(--primary)",
              color: "var(--on-primary)",
            }}
          >
            {pendingAction.status === "confirming" ? "Confirming..." : "Confirm"}
          </button>
          <button
            type="button"
            disabled={isBusy || isDone}
            onClick={onCancel}
            className="min-h-[44px] px-4 py-2 rounded-[var(--radius-sm)] border text-sm font-medium transition-opacity hover:opacity-90 disabled:opacity-50 cursor-pointer"
            style={{
              backgroundColor: "var(--surface)",
              borderColor: "var(--border)",
              color: "var(--text)",
            }}
          >
            {pendingAction.status === "cancelling" ? "Cancelling..." : "Cancel"}
          </button>
        </div>
      )}

      {pendingAction.feedbackMessage && (
        <p
          role={pendingAction.status === "error" ? "alert" : "status"}
          aria-live="polite"
          className="rounded-[var(--radius-sm)] px-3 py-2 text-xs break-words border"
          style={
            pendingAction.status === "error"
              ? {
                  backgroundColor: "var(--error-bg)",
                  borderColor: "var(--border)",
                  color: "var(--error-text)",
                }
              : {
                  backgroundColor: "var(--surface-subtle)",
                  borderColor: "var(--border)",
                  color: "var(--text)",
                }
          }
        >
          {pendingAction.feedbackMessage}
        </p>
      )}
    </section>
  );
}
