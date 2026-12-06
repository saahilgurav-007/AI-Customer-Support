"use client";

import { useEffect, useRef } from "react";
import { ChatMessageItem } from "@/lib/types";
import { MessageBubble } from "./MessageBubble";
import { SuggestionChips } from "./SuggestionChips";
import { TypingIndicator } from "./TypingIndicator";

interface MessageListProps {
  messages: ChatMessageItem[];
  isStreaming: boolean;
  onSelectSuggestion: (text: string) => void;
  suggestionsDisabled?: boolean;
}

export function MessageList({
  messages,
  isStreaming,
  onSelectSuggestion,
  suggestionsDisabled,
}: MessageListProps) {
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const visibleMessages = messages.slice(-50);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [visibleMessages, isStreaming]);

  const lastMessage = visibleMessages[visibleMessages.length - 1];
  const showTypingIndicator =
    isStreaming && (!lastMessage || lastMessage.role === "user" || lastMessage.content === "");

  return (
    <div
      className="flex-1 overflow-y-auto px-3 py-4 space-y-3"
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

      {showTypingIndicator && (
        <div className="flex justify-start animate-msg-enter">
          <TypingIndicator />
        </div>
      )}

      <div ref={bottomRef} />
    </div>
  );
}
