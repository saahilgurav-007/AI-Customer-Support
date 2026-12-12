"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ActionDecisionError,
  cancelPendingAction,
  confirmPendingAction,
  fetchSessionToken,
  FRIENDLY_CONNECTION_ERROR,
  RateLimitError,
  SessionExpiredError,
  streamChat,
  verifyOrder,
  VerifyOrderError,
} from "@/lib/api";
import {
  beginPendingActionTransition,
  buildVerifiedOrderFollowUpMessage,
  completePendingActionCancel,
  completePendingActionConfirm,
  createPendingActionState,
  createRetryClientMessageId,
  failPendingAction,
  formatRateLimitBanner,
  formatVerificationError,
  resolveSseErrorBanner,
  resolveVerificationSessionRefresh,
} from "@/lib/chatUi";
import {
  ChatMessageItem,
  ConnectionStatus,
  PendingActionState,
  VerificationPromptState,
} from "@/lib/types";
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
  const [toolStatusName, setToolStatusName] = useState<string | null>(null);
  const [verificationPrompt, setVerificationPrompt] =
    useState<VerificationPromptState | null>(null);
  const [pendingAction, setPendingAction] = useState<PendingActionState | null>(null);
  const [bannerError, setBannerError] = useState<string | null>(null);
  const [retryTarget, setRetryTarget] = useState<{
    text: string;
    userMsgId: string;
    assistantMsgId: string;
    clientMessageId: string;
  } | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const errorBannerRef = useRef<HTMLDivElement | null>(null);
  const chatInputRef = useRef<HTMLTextAreaElement | null>(null);
  const wasVerificationOpenRef = useRef(false);
  const pendingActionLockRef = useRef(false);
  const handoffReasonRef = useRef<string | null>(null);

  useEffect(() => {
    if (bannerError) {
      errorBannerRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [bannerError]);

  useEffect(() => {
    if (verificationPrompt !== null) {
      wasVerificationOpenRef.current = true;
    } else if (wasVerificationOpenRef.current) {
      wasVerificationOpenRef.current = false;
      chatInputRef.current?.focus();
    }
  }, [verificationPrompt]);

  const initSession = useCallback(async (): Promise<string | null> => {
    setStatus("connecting");
    try {
      const res = await fetchSessionToken();
      setToken(res.token);
      setConversationId(null);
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
    pendingActionLockRef.current = false;
    handoffReasonRef.current = null;
    setIsStreaming(false);
    setQueuedWaitSeconds(null);
    setToolStatusName(null);
    setVerificationPrompt(null);
    setPendingAction(null);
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
      setToolStatusName(null);
      handoffReasonRef.current = null;
      const clientMessageId = createRetryClientMessageId(previousClientMessageId, createId);
      const userMsgId = createId();
      const assistantMsgId = createId();

      setMessages((prev) => [
        ...prev,
        { id: userMsgId, role: "user", content: text, status: "complete" },
        { id: assistantMsgId, role: "assistant", content: "", status: "streaming" },
      ]);
      setIsStreaming(true);

      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      const runStream = async (tok: string, convId: string | null) => {
        let blockedByGuard = false;
        await streamChat(
          {
            token: tok,
            conversationId: convId,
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
            onToolStatus: (ts) => {
              setQueuedWaitSeconds(null);
              setToolStatusName(ts.name);
            },
            onNeedsVerification: (nv) => {
              setVerificationPrompt({
                orderId: nv.order_id ?? "",
                submitting: false,
                error: null,
                retryAfter: null,
              });
            },
            onHandoff: (h) => {
              handoffReasonRef.current = h.reason;
            },
            onPendingAction: (pa) => {
              pendingActionLockRef.current = false;
              setPendingAction(createPendingActionState(pa, handoffReasonRef.current));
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
              setToolStatusName(null);
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId ? { ...m, content: m.content + delta } : m
                )
              );
            },
            onDone: (done) => {
              setQueuedWaitSeconds(null);
              setToolStatusName(null);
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
              setToolStatusName(null);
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
          await runStream(activeToken, conversationId);
        } catch (err) {
          if (err instanceof SessionExpiredError) {
            const refreshed = await initSession();
            if (!refreshed) throw err;
            await runStream(refreshed, null);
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
        if (abortRef.current === controller) {
          setIsStreaming(false);
          setQueuedWaitSeconds(null);
          setToolStatusName(null);
          abortRef.current = null;
        }
      }
    },
    [token, conversationId, initSession]
  );

  const handleVerifySubmit = useCallback(
    async (orderId: string, pin: string) => {
      const activeToken = token ?? (await initSession());
      if (!activeToken) {
        setVerificationPrompt((prev) =>
          prev
            ? {
                ...prev,
                orderId,
                submitting: false,
                error: FRIENDLY_CONNECTION_ERROR,
                retryAfter: null,
              }
            : null
        );
        return;
      }

      setVerificationPrompt((prev) =>
        prev
          ? { ...prev, orderId, submitting: true, error: null, retryAfter: null }
          : { orderId, submitting: true, error: null, retryAfter: null }
      );

      try {
        const result = await verifyOrder({ token: activeToken, orderId, pin });
        setVerificationPrompt(null);
        void sendMessage(buildVerifiedOrderFollowUpMessage(result.order_id));
      } catch (err) {
        if (err instanceof SessionExpiredError) {
          const refreshed = await initSession();
          const refreshOutcome = resolveVerificationSessionRefresh(refreshed);
          setVerificationPrompt((prev) =>
            prev
              ? {
                  ...prev,
                  submitting: false,
                  error: refreshOutcome.error,
                  retryAfter: null,
                }
              : null
          );
          return;
        }
        if (err instanceof VerifyOrderError) {
          setVerificationPrompt((prev) =>
            prev
              ? {
                  ...prev,
                  submitting: false,
                  error: err.message,
                  retryAfter: err.retryAfter ?? null,
                }
              : null
          );
          return;
        }
        setVerificationPrompt((prev) =>
          prev
            ? {
                ...prev,
                submitting: false,
                error: formatVerificationError(0),
                retryAfter: null,
              }
            : null
        );
      }
    },
    [token, initSession, sendMessage]
  );

  const handleVerifyCancel = useCallback(() => {
    setVerificationPrompt(null);
  }, []);

  const handleActionDecision = useCallback(
    async (mode: "confirm" | "cancel") => {
      if (pendingActionLockRef.current || !pendingAction) return;
      const transition = beginPendingActionTransition(pendingAction, mode);
      if (!transition.started || !transition.state) return;

      pendingActionLockRef.current = true;
      setPendingAction(transition.state);
      const actionToken = pendingAction.token;

      try {
        const activeToken = token ?? (await initSession());
        if (!activeToken) {
          setPendingAction((prev) =>
            failPendingAction(prev, FRIENDLY_CONNECTION_ERROR, false)
          );
          return;
        }
        if (mode === "confirm") {
          const res = await confirmPendingAction({ token: activeToken, actionToken });
          setPendingAction((prev) =>
            completePendingActionConfirm(prev, res.ticket_id, {
              duplicate: res.status === "duplicate",
              message: res.message,
            })
          );
        } else {
          await cancelPendingAction({ token: activeToken, actionToken });
          setPendingAction((prev) => completePendingActionCancel(prev));
        }
      } catch (err) {
        if (err instanceof SessionExpiredError) {
          await initSession();
          setPendingAction((prev) =>
            failPendingAction(
              prev,
              "Your session expired. Please ask again to create a new support ticket.",
              true
            )
          );
          return;
        }
        if (err instanceof ActionDecisionError) {
          setPendingAction((prev) => failPendingAction(prev, err.message, err.terminal));
          return;
        }
        setPendingAction((prev) =>
          failPendingAction(prev, FRIENDLY_CONNECTION_ERROR, false)
        );
      } finally {
        pendingActionLockRef.current = false;
      }
    },
    [pendingAction, token, initSession]
  );

  const handleConfirmAction = useCallback(() => {
    void handleActionDecision("confirm");
  }, [handleActionDecision]);

  const handleCancelAction = useCallback(() => {
    void handleActionDecision("cancel");
  }, [handleActionDecision]);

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
      className="mx-auto flex flex-col h-dvh w-full max-w-2xl overflow-x-hidden sm:border-x"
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
        toolStatusName={toolStatusName}
        verificationPrompt={verificationPrompt}
        onVerifySubmit={handleVerifySubmit}
        onVerifyCancel={handleVerifyCancel}
        pendingAction={pendingAction}
        onConfirmAction={handleConfirmAction}
        onCancelAction={handleCancelAction}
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
        inputRef={chatInputRef}
      />
    </div>
  );
}
