"use client";

import { useEffect, useRef } from "react";
import { getQueuedStatusText, getToolStatusText } from "@/lib/chatUi";
import {
  ChatMessageItem,
  PendingActionState,
  VerificationPromptState,
} from "@/lib/types";
import { MessageBubble } from "./MessageBubble";
import { PendingActionCard } from "./PendingActionCard";
import { SuggestionChips } from "./SuggestionChips";
import { TypingIndicator } from "./TypingIndicator";
import { VerificationForm } from "./VerificationForm";

interface MessageListProps {
  messages: ChatMessageItem[];
  isStreaming: boolean;
  queuedWaitSeconds?: number | null;
  toolStatusName?: string | null;
  verificationPrompt?: VerificationPromptState | null;
  onVerifySubmit?: (orderId: string, pin: string) => void;
  onVerifyCancel?: () => void;
  pendingAction?: PendingActionState | null;
  onConfirmAction?: () => void;
  onCancelAction?: () => void;
  onSelectSuggestion: (text: string) => void;
  suggestionsDisabled?: boolean;
}

export function MessageList({
  messages,
  isStreaming,
  queuedWaitSeconds = null,
  toolStatusName = null,
  verificationPrompt = null,
  onVerifySubmit,
  onVerifyCancel,
  pendingAction = null,
  onConfirmAction,
  onCancelAction,
  onSelectSuggestion,
  suggestionsDisabled,
}: MessageListProps) {
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const visibleMessages = messages.slice(-50);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [visibleMessages, isStreaming, queuedWaitSeconds, toolStatusName, verificationPrompt, pendingAction]);

  const lastMessage = visibleMessages[visibleMessages.length - 1];
  const showTypingIndicator =
    isStreaming && (!lastMessage || lastMessage.role === "user" || lastMessage.content === "");
  const statusText =
    toolStatusName !== null
      ? getToolStatusText(toolStatusName)
      : queuedWaitSeconds !== null
        ? getQueuedStatusText(queuedWaitSeconds)
        : "";
  const showStatusIndicator = isStreaming && statusText !== "";

  return (
    <div
      className="flex-1 overflow-y-auto overflow-x-hidden px-3 py-4 space-y-3"
      aria-live="polite"
      aria-relevant="additions text"
    >
      {visibleMessages.length === 0 ? (
        <SuggestionChips
          onSelect={onSelectSuggestion}
          disabled={suggestionsDisabled}
        />
      ) : (
        visibleMessages
          .filter((m) => !(m.role === "assistant" && m.status === "streaming" && m.content === ""))
          .map((msg) => <MessageBubble key={msg.id} message={msg} />)
      )}

      {verificationPrompt && onVerifySubmit && onVerifyCancel && (
        <VerificationForm
          initialOrderId={verificationPrompt.orderId}
          submitting={verificationPrompt.submitting}
          error={verificationPrompt.error}
          retryAfter={verificationPrompt.retryAfter}
          onSubmit={onVerifySubmit}
          onCancel={onVerifyCancel}
        />
      )}

      {pendingAction && onConfirmAction && onCancelAction && (
        <PendingActionCard
          pendingAction={pendingAction}
          onConfirm={onConfirmAction}
          onCancel={onCancelAction}
        />
      )}

      {(showStatusIndicator || showTypingIndicator) && (
        <div className="flex justify-start animate-msg-enter">
          {showStatusIndicator ? (
            <div
              className="inline-flex items-center gap-2 px-3 py-2 rounded-[var(--radius-md)] border text-xs"
              style={{
                backgroundColor: "var(--surface)",
                borderColor: "var(--border)",
                color: "var(--text-muted)",
              }}
              role="status"
              aria-live="polite"
            >
              <span
                className="inline-block w-2 h-2 rounded-full shrink-0"
                style={{ backgroundColor: "var(--status-warn)" }}
                aria-hidden="true"
              />
              <span>{statusText}</span>
            </div>
          ) : (
            <TypingIndicator />
          )}
        </div>
      )}

      <div ref={bottomRef} />
    </div>
  );
}
