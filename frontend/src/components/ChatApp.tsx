"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchSessionToken,
  FRIENDLY_CONNECTION_ERROR,
  RateLimitError,
  SessionExpiredError,
  streamChat,
} from "@/lib/api";
import {
  createRetryClientMessageId,
  formatRateLimitBanner,
  resolveSseErrorBanner,
} from "@/lib/chatUi";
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
  const [queuedWaitSeconds, setQueuedWaitSeconds] = useState<number | null>(null);
  const [bannerError, setBannerError] = useState<string | null>(null);
  const [retryTarget, setRetryTarget] = useState<{
    text: string;
    userMsgId: string;
    assistantMsgId: string;
    clientMessageId: string;
  } | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const errorBannerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (bannerError) {
      errorBannerRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [bannerError]);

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
    setQueuedWaitSeconds(null);
    setConversationId(null);
    setMessages([]);
    setBannerError(null);
    setRetryTarget(null);
  }, []);

  const sendMessage = useCallback(
    async (text: string, previousClientMessageId: string | null = null) => {
      const activeToken = token ?? (await initSession());
      if (!activeToken) return;

      setBannerError(null);
      setRetryTarget(null);
      setQueuedWaitSeconds(null);
      const clientMessageId = createRetryClientMessageId(previousClientMessageId, createId);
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
        let blockedByGuard = false;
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
            onQueued: (q) => {
              setQueuedWaitSeconds(q.estimated_wait_seconds);
            },
            onSources: (payload) => {
              setQueuedWaitSeconds(null);
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId ? { ...m, sources: payload.sources } : m
                )
              );
            },
            onDelta: (delta) => {
              if (blockedByGuard) return;
              setQueuedWaitSeconds(null);
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId ? { ...m, content: m.content + delta } : m
                )
              );
            },
            onDone: (done) => {
              setQueuedWaitSeconds(null);
              if (blockedByGuard) {
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantMsgId ? { ...m, status: "complete", cited: [] } : m
                  )
                );
                return;
              }
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? {
                        ...m,
                        status: done.status || "complete",
                        cited: Array.isArray(done.cited) ? done.cited : [],
                      }
                    : m
                )
              );
              if (done.status === "partial" || done.status === "error") {
                setBannerError(FRIENDLY_CONNECTION_ERROR);
                setRetryTarget({ text, userMsgId, assistantMsgId, clientMessageId });
              }
            },
            onErrorEvent: (errEv) => {
              setQueuedWaitSeconds(null);
              const isOutputBlocked = errEv.code === "output_blocked";
              if (isOutputBlocked) {
                blockedByGuard = true;
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantMsgId
                      ? { ...m, content: errEv.message, status: "complete" }
                      : m
                  )
                );
                return;
              }
              const friendlyBanner = resolveSseErrorBanner(errEv.code);
              setMessages((prev) =>
                prev.map((m) => {
                  if (m.id !== assistantMsgId) return m;
                  if (m.content.length > 0) {
                    return { ...m, status: "partial" };
                  }
                  return { ...m, content: friendlyBanner, status: "error" };
                })
              );
              setBannerError(friendlyBanner);
              setRetryTarget({ text, userMsgId, assistantMsgId, clientMessageId });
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
          if (abortRef.current !== controller) {
            return;
          }
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantMsgId
                ? m.content.length > 0
                  ? { ...m, status: "partial" }
                  : { ...m, content: FRIENDLY_CONNECTION_ERROR, status: "error" }
                : m
            )
          );
          setBannerError(FRIENDLY_CONNECTION_ERROR);
          setRetryTarget({ text, userMsgId, assistantMsgId, clientMessageId });
          return;
        }
        if (err instanceof RateLimitError) {
          setBannerError(formatRateLimitBanner(err.retryAfter));
          setMessages((prev) => {
            const target = prev.find((m) => m.id === assistantMsgId);
            if (target && target.content.length > 0) {
              return prev.map((m) => (m.id === assistantMsgId ? { ...m, status: "partial" } : m));
            }
            return prev.filter((m) => m.id !== assistantMsgId);
          });
          setRetryTarget({ text, userMsgId, assistantMsgId, clientMessageId });
        } else {
          setBannerError(FRIENDLY_CONNECTION_ERROR);
          setMessages((prev) =>
            prev.map((m) => {
              if (m.id !== assistantMsgId) return m;
              if (m.content.length > 0) {
                return { ...m, status: "partial" };
              }
              return { ...m, content: FRIENDLY_CONNECTION_ERROR, status: "error" };
            })
          );
          setRetryTarget({ text, userMsgId, assistantMsgId, clientMessageId });
        }
      } finally {
        setIsStreaming(false);
        setQueuedWaitSeconds(null);
        if (abortRef.current === controller) {
          abortRef.current = null;
        }
      }
    },
    [token, conversationId, initSession]
  );

  const handleRetry = useCallback(() => {
    if (!retryTarget) {
      if (status === "error") {
        void initSession();
      }
      return;
    }
    const { text, userMsgId, assistantMsgId, clientMessageId } = retryTarget;
    setRetryTarget(null);
    setMessages((prev) =>
      prev.filter((m) => m.id !== userMsgId && m.id !== assistantMsgId)
    );
    void sendMessage(text, clientMessageId);
  }, [retryTarget, status, initSession, sendMessage]);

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

      <MessageList
        messages={messages}
        isStreaming={isStreaming}
        queuedWaitSeconds={queuedWaitSeconds}
        onSelectSuggestion={sendMessage}
        suggestionsDisabled={status === "connecting" || isStreaming}
      />

      {bannerError && (
        <div
          ref={errorBannerRef}
          role="alert"
          className="flex items-center justify-between gap-2 px-3 py-2 text-xs border-t shrink-0"
          style={{
            backgroundColor: "var(--error-bg)",
            color: "var(--error-text)",
            borderColor: "var(--border)",
          }}
        >
          <span className="min-w-0 break-words">{bannerError}</span>
          {(retryTarget !== null || status === "error") && (
            <button
              type="button"
              onClick={handleRetry}
              disabled={isStreaming}
              className="min-h-[44px] px-2.5 underline font-medium shrink-0 cursor-pointer disabled:opacity-50"
            >
              Retry
            </button>
          )}
        </div>
      )}

      <ChatInput
        appName={APP_NAME}
        onSend={sendMessage}
        disabled={status === "connecting"}
        isStreaming={isStreaming}
      />
    </div>
  );
}
