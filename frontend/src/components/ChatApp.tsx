"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchSessionToken,
  RateLimitError,
  SessionExpiredError,
  streamChat,
} from "@/lib/api";
import { ChatMessageItem, ConnectionStatus } from "@/lib/types";
import { ChatInput } from "./ChatInput";
import { Header } from "./Header";
import { MessageList } from "./MessageList";

const APP_NAME = process.env.NEXT_PUBLIC_APP_NAME || "DMax Assistant";

function createId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

export function ChatApp() {
  const [status, setStatus] = useState<ConnectionStatus>("connecting");
  const [token, setToken] = useState<string | null>(null);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [bannerError, setBannerError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const initSession = useCallback(async (): Promise<string | null> => {
    setStatus("connecting");
    try {
      const res = await fetchSessionToken();
      setToken(res.token);
      setStatus("ready");
      setBannerError(null);
      return res.token;
    } catch {
      setStatus("error");
      setBannerError("Unable to connect to the support service. Please retry.");
      return null;
    }
  }, []);

  useEffect(() => {
    initSession();
    return () => {
      abortRef.current?.abort();
    };
  }, [initSession]);

  const handleNewChat = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
    setConversationId(null);
    setMessages([]);
    setBannerError(null);
  }, []);

  const sendMessage = useCallback(
    async (text: string) => {
      const activeToken = token ?? (await initSession());
      if (!activeToken) return;

      setBannerError(null);
      const clientMessageId = createId();
      const userMsgId = createId();
      const assistantMsgId = createId();

      setMessages((prev) => [
        ...prev,
        { id: userMsgId, role: "user", content: text, status: "complete" },
        { id: assistantMsgId, role: "assistant", content: "", status: "streaming" },
      ]);
      setIsStreaming(true);

      const controller = new AbortController();
      abortRef.current = controller;

      const runStream = async (tok: string) => {
        await streamChat(
          {
            token: tok,
            conversationId,
            clientMessageId,
            message: text,
            signal: controller.signal,
          },
          {
            onMeta: (meta) => {
              if (meta.conversation_id) {
                setConversationId(meta.conversation_id);
              }
            },
            onDelta: (delta) => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId ? { ...m, content: m.content + delta } : m
                )
              );
            },
            onDone: (done) => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? { ...m, status: done.status || "complete" }
                    : m
                )
              );
            },
            onErrorEvent: (errEv) => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? {
                        ...m,
                        content:
                          errEv.code === "output_blocked"
                            ? errEv.message
                            : m.content || errEv.message,
                        status: "error",
                      }
                    : m
                )
              );
            },
          }
        );
      };

      try {
        try {
          await runStream(activeToken);
        } catch (err) {
          if (err instanceof SessionExpiredError) {
            const refreshed = await initSession();
            if (!refreshed) throw err;
            await runStream(refreshed);
          } else {
            throw err;
          }
        }
      } catch (err) {
        if ((err as Error)?.name === "AbortError") {
          return;
        }
        if (err instanceof RateLimitError) {
          setBannerError(`${err.message} (Retry in ~${err.retryAfter}s)`);
          setMessages((prev) => prev.filter((m) => m.id !== assistantMsgId));
        } else {
          const msg =
            err instanceof Error && err.message
              ? err.message
              : "Something went wrong. Please try again.";
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantMsgId
                ? { ...m, content: m.content || msg, status: "error" }
                : m
            )
          );
        }
      } finally {
        setIsStreaming(false);
        if (abortRef.current === controller) {
          abortRef.current = null;
        }
      }
    },
    [token, conversationId, initSession]
  );

  return (
    <div
      className="mx-auto flex flex-col h-dvh w-full max-w-2xl sm:border-x"
      style={{
        backgroundColor: "var(--background)",
        borderColor: "var(--border)",
      }}
    >
      <Header
        appName={APP_NAME}
        status={status}
        onNewChat={handleNewChat}
      />

      {bannerError && (
        <div
          role="alert"
          className="flex items-center justify-between gap-2 px-3 py-2 text-xs border-b"
          style={{
            backgroundColor: "var(--error-bg)",
            color: "var(--error-text)",
            borderColor: "var(--border)",
          }}
        >
          <span>{bannerError}</span>
          {status === "error" && (
            <button
              type="button"
              onClick={() => initSession()}
              className="min-h-[44px] px-2.5 underline font-medium shrink-0 cursor-pointer"
            >
              Retry
            </button>
          )}
        </div>
      )}

      <MessageList
        messages={messages}
        isStreaming={isStreaming}
        onSelectSuggestion={sendMessage}
        suggestionsDisabled={status === "connecting" || isStreaming}
      />

      <ChatInput
        appName={APP_NAME}
        onSend={sendMessage}
        disabled={status === "connecting"}
        isStreaming={isStreaming}
      />
    </div>
  );
}
