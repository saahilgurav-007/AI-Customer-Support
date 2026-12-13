"use client";

import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { AdminDocumentsPanel } from "@/components/AdminDocumentsPanel";
import {
  fetchStaffAuditLog,
  fetchStaffMe,
  fetchStaffTicketDetail,
  fetchStaffTickets,
  staffLogin,
  staffLogout,
  updateStaffTicketStatus,
} from "@/lib/staffApi";
import {
  AUDIT_EVENT_TYPES,
  clearStaffToken,
  formatAuditDetail,
  formatIsoTimestamp,
  getStaffToken,
  setStaffToken,
  STAFF_SESSION_EXPIRED_ERROR,
  StaffApiError,
  TICKET_STATUS_LABELS,
  TICKET_STATUSES,
} from "@/lib/staffUi";
import type {
  StaffAuditEntry,
  StaffTicket,
  StaffUser,
  TicketStatus,
} from "@/lib/types";

const PAGE_SIZE = 20;

function StatusBadge({ status }: { status: TicketStatus }) {
  const color =
    status === "resolved" || status === "closed"
      ? "var(--status-ok)"
      : status === "in_progress"
        ? "var(--status-warn)"
        : "var(--primary)";

  return (
    <span
      className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-[var(--radius-full)] border text-xs font-medium shrink-0"
      style={{
        backgroundColor: "var(--surface-subtle)",
        borderColor: "var(--border)",
        color: "var(--text)",
      }}
    >
      <span
        className="w-2 h-2 rounded-full shrink-0"
        style={{ backgroundColor: color }}
        aria-hidden="true"
      />
      <span>{TICKET_STATUS_LABELS[status] ?? status}</span>
    </span>
  );
}

export function StaffApp() {
  const [authChecking, setAuthChecking] = useState(true);
  const [authBootstrapError, setAuthBootstrapError] = useState<string | null>(null);
  const [token, setToken] = useState<string | null>(null);
  const [user, setUser] = useState<StaffUser | null>(null);

  // Login form state
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [loginPending, setLoginPending] = useState(false);
  const [loginError, setLoginError] = useState<string | null>(null);

  // Navigation tab (admin can switch to audit log and documents)
  const [activeTab, setActiveTab] = useState<"tickets" | "audit" | "documents">("tickets");

  // Ticket list state
  const [statusFilter, setStatusFilter] = useState<TicketStatus | "">("");
  const [ticketOffset, setTicketOffset] = useState(0);
  const [tickets, setTickets] = useState<StaffTicket[]>([]);
  const [ticketsTotal, setTicketsTotal] = useState(0);
  const [ticketsLoading, setTicketsLoading] = useState(false);
  const [ticketsError, setTicketsError] = useState<string | null>(null);

  // Ticket detail state
  const [selectedTicketId, setSelectedTicketId] = useState<string | null>(null);
  const [selectedTicket, setSelectedTicket] = useState<StaffTicket | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [pendingStatus, setPendingStatus] = useState<TicketStatus>("open");
  const [statusUpdating, setStatusUpdating] = useState(false);
  const [statusFeedback, setStatusFeedback] = useState<string | null>(null);

  // Audit log state (admin only)
  const [auditEventFilter, setAuditEventFilter] = useState("");
  const [auditOffset, setAuditOffset] = useState(0);
  const [auditEntries, setAuditEntries] = useState<StaffAuditEntry[]>([]);
  const [auditTotal, setAuditTotal] = useState(0);
  const [auditLoading, setAuditLoading] = useState(false);
  const [auditError, setAuditError] = useState<string | null>(null);

  const [logoutPending, setLogoutPending] = useState(false);
  const detailHeadingRef = useRef<HTMLHeadingElement | null>(null);

  const resetToLogin = useCallback((message?: string) => {
    clearStaffToken();
    setToken(null);
    setUser(null);
    setTickets([]);
    setTicketsTotal(0);
    setSelectedTicketId(null);
    setSelectedTicket(null);
    setAuditEntries([]);
    setAuditTotal(0);
    setActiveTab("tickets");
    setLoginError(message ?? null);
  }, []);

  const handleApiError = useCallback(
    (err: unknown, setError: (msg: string) => void) => {
      if (err instanceof StaffApiError) {
        if (err.statusCode === 401) {
          resetToLogin(STAFF_SESSION_EXPIRED_ERROR);
          return;
        }
        setError(err.message);
        return;
      }
      setError("An unexpected error occurred. Please try again.");
    },
    [resetToLogin]
  );

  const restoreSession = useCallback(async () => {
    const existing = getStaffToken();
    if (!existing) {
      setAuthChecking(false);
      setAuthBootstrapError(null);
      return;
    }
    setAuthChecking(true);
    setAuthBootstrapError(null);
    try {
      const me = await fetchStaffMe(existing);
      setToken(existing);
      setUser(me);
    } catch (err) {
      if (err instanceof StaffApiError && err.statusCode === 401) {
        resetToLogin(STAFF_SESSION_EXPIRED_ERROR);
      } else if (err instanceof StaffApiError) {
        setAuthBootstrapError(err.message);
      } else {
        setAuthBootstrapError("Unable to verify your session. Please retry.");
      }
    } finally {
      setAuthChecking(false);
    }
  }, [resetToLogin]);

  useEffect(() => {
    void restoreSession();
  }, [restoreSession]);

  const loadTickets = useCallback(
    async (authToken: string, status: TicketStatus | "", offset: number) => {
      setTicketsLoading(true);
      setTicketsError(null);
      try {
        const res = await fetchStaffTickets(authToken, {
          status,
          limit: PAGE_SIZE,
          offset,
        });
        setTickets(res.tickets);
        setTicketsTotal(res.total);
      } catch (err) {
        handleApiError(err, setTicketsError);
      } finally {
        setTicketsLoading(false);
      }
    },
    [handleApiError]
  );

  const loadAudit = useCallback(
    async (authToken: string, eventType: string, offset: number) => {
      setAuditLoading(true);
      setAuditError(null);
      try {
        const res = await fetchStaffAuditLog(authToken, {
          eventType,
          limit: PAGE_SIZE,
          offset,
        });
        setAuditEntries(res.entries);
        setAuditTotal(res.total);
      } catch (err) {
        handleApiError(err, setAuditError);
      } finally {
        setAuditLoading(false);
      }
    },
    [handleApiError]
  );

  useEffect(() => {
    if (!token || !user) return;
    if (activeTab === "tickets") {
      void loadTickets(token, statusFilter, ticketOffset);
    } else if (activeTab === "audit" && user.role === "admin") {
      void loadAudit(token, auditEventFilter, auditOffset);
    }
  }, [
    token,
    user,
    activeTab,
    statusFilter,
    ticketOffset,
    auditEventFilter,
    auditOffset,
    loadTickets,
    loadAudit,
  ]);

  const handleLoginSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (loginPending) return;
    const trimmedUser = username.trim();
    if (!trimmedUser || !password) {
      setLoginError("Please enter both username and password.");
      return;
    }

    setLoginPending(true);
    setLoginError(null);
    try {
      const res = await staffLogin(trimmedUser, password);
      setPassword("");
      setStaffToken(res.token);
      setToken(res.token);
      setUser(res.user);
      setActiveTab("tickets");
      setTicketOffset(0);
      setSelectedTicketId(null);
      setSelectedTicket(null);
    } catch (err) {
      if (err instanceof StaffApiError) {
        setLoginError(err.message);
      } else {
        setLoginError("Unable to sign in. Please try again.");
      }
    } finally {
      setLoginPending(false);
    }
  };

  const handleLogout = async () => {
    if (logoutPending) return;
    setLogoutPending(true);
    try {
      if (token) {
        await staffLogout(token);
      }
    } catch {
      // Clear local session regardless so staff can always sign out cleanly
    } finally {
      setLogoutPending(false);
      resetToLogin();
    }
  };

  const handleSelectTicket = async (ticketId: string) => {
    if (!token) return;
    setSelectedTicketId(ticketId);
    setDetailLoading(true);
    setDetailError(null);
    setStatusFeedback(null);
    try {
      const detail = await fetchStaffTicketDetail(token, ticketId);
      setSelectedTicket(detail);
      setPendingStatus(detail.status);
      requestAnimationFrame(() => {
        detailHeadingRef.current?.focus();
      });
    } catch (err) {
      handleApiError(err, setDetailError);
    } finally {
      setDetailLoading(false);
    }
  };

  const handleStatusUpdate = async (e: FormEvent) => {
    e.preventDefault();
    if (!token || !selectedTicket || statusUpdating) return;
    setStatusUpdating(true);
    setDetailError(null);
    setStatusFeedback(null);
    try {
      const updated = await updateStaffTicketStatus(
        token,
        selectedTicket.ticket_id,
        pendingStatus
      );
      setSelectedTicket(updated);
      setPendingStatus(updated.status);
      setStatusFeedback(
        `Status updated to ${TICKET_STATUS_LABELS[updated.status]}.`
      );
      void loadTickets(token, statusFilter, ticketOffset);
    } catch (err) {
      handleApiError(err, setDetailError);
    } finally {
      setStatusUpdating(false);
    }
  };

  if (authChecking) {
    return (
      <main className="min-h-dvh flex items-center justify-center p-4">
        <div
          className="w-full max-w-md rounded-[var(--radius-lg)] border p-6 text-center"
          style={{
            backgroundColor: "var(--surface)",
            borderColor: "var(--border)",
          }}
          role="status"
          aria-live="polite"
        >
          <p className="text-sm font-medium" style={{ color: "var(--text-muted)" }}>
            Checking staff session...
          </p>
        </div>
      </main>
    );
  }

  if (authBootstrapError && !user) {
    return (
      <main className="min-h-dvh flex items-center justify-center p-4">
        <div
          className="w-full max-w-md rounded-[var(--radius-lg)] border p-6 space-y-4"
          style={{
            backgroundColor: "var(--surface)",
            borderColor: "var(--border)",
          }}
        >
          <h1 className="text-lg font-semibold" style={{ color: "var(--text)" }}>
            DMax Staff Portal
          </h1>
          <div
            role="alert"
            className="rounded-[var(--radius-md)] border px-3 py-2 text-sm"
            style={{
              backgroundColor: "var(--error-bg)",
              borderColor: "var(--status-error)",
              color: "var(--error-text)",
            }}
          >
            {authBootstrapError}
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => void restoreSession()}
              className="min-h-[44px] px-4 rounded-[var(--radius-md)] text-sm font-medium cursor-pointer"
              style={{
                backgroundColor: "var(--primary)",
                color: "var(--on-primary)",
              }}
            >
              Retry
            </button>
            <button
              type="button"
              onClick={() => {
                setAuthBootstrapError(null);
                resetToLogin();
              }}
              className="min-h-[44px] px-4 rounded-[var(--radius-md)] border text-sm font-medium cursor-pointer"
              style={{
                backgroundColor: "var(--surface-subtle)",
                borderColor: "var(--border)",
                color: "var(--text)",
              }}
            >
              Back to sign in
            </button>
          </div>
        </div>
      </main>
    );
  }

  if (!token || !user) {
    return (
      <main className="min-h-dvh flex items-center justify-center p-4">
        <section
          aria-labelledby="staff-login-heading"
          className="w-full max-w-md rounded-[var(--radius-lg)] border p-6 space-y-5"
          style={{
            backgroundColor: "var(--surface)",
            borderColor: "var(--border)",
          }}
        >
          <div className="space-y-1">
            <h1
              id="staff-login-heading"
              className="text-xl font-semibold"
              style={{ color: "var(--text)" }}
            >
              DMax Staff Portal
            </h1>
            <p className="text-sm" style={{ color: "var(--text-muted)" }}>
              Sign in with your staff account to view and manage support tickets.
            </p>
          </div>

          {loginError && (
            <div
              role="alert"
              className="rounded-[var(--radius-md)] border px-3 py-2.5 text-sm"
              style={{
                backgroundColor: "var(--error-bg)",
                borderColor: "var(--status-error)",
                color: "var(--error-text)",
              }}
            >
              {loginError}
            </div>
          )}

          <form onSubmit={handleLoginSubmit} className="space-y-4">
            <div className="space-y-1.5">
              <label
                htmlFor="staff-username"
                className="block text-sm font-medium"
                style={{ color: "var(--text)" }}
              >
                Username
              </label>
              <input
                id="staff-username"
                name="username"
                type="text"
                autoComplete="username"
                required
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                disabled={loginPending}
                className="w-full min-h-[44px] px-3 rounded-[var(--radius-md)] border text-sm"
                style={{
                  backgroundColor: "var(--background)",
                  borderColor: "var(--border)",
                  color: "var(--text)",
                }}
              />
            </div>

            <div className="space-y-1.5">
              <label
                htmlFor="staff-password"
                className="block text-sm font-medium"
                style={{ color: "var(--text)" }}
              >
                Password
              </label>
              <input
                id="staff-password"
                name="password"
                type="password"
                autoComplete="current-password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                disabled={loginPending}
                className="w-full min-h-[44px] px-3 rounded-[var(--radius-md)] border text-sm"
                style={{
                  backgroundColor: "var(--background)",
                  borderColor: "var(--border)",
                  color: "var(--text)",
                }}
              />
            </div>

            <button
              type="submit"
              disabled={loginPending}
              className="w-full min-h-[44px] px-4 rounded-[var(--radius-md)] text-sm font-medium transition-opacity hover:opacity-90 disabled:opacity-60 cursor-pointer"
              style={{
                backgroundColor: "var(--primary)",
                color: "var(--on-primary)",
              }}
            >
              {loginPending ? "Signing in..." : "Sign in"}
            </button>
          </form>
        </section>
      </main>
    );
  }

  const isAdmin = user.role === "admin";
  const ticketStart = ticketsTotal === 0 ? 0 : ticketOffset + 1;
  const ticketEnd = Math.min(ticketOffset + tickets.length, ticketsTotal);
  const auditStart = auditTotal === 0 ? 0 : auditOffset + 1;
  const auditEnd = Math.min(auditOffset + auditEntries.length, auditTotal);

  return (
    <div className="min-h-dvh flex flex-col">
      <header
        className="border-b px-3 sm:px-6 py-3 shrink-0"
        style={{
          backgroundColor: "var(--surface)",
          borderColor: "var(--border)",
        }}
      >
        <div className="max-w-6xl mx-auto flex flex-wrap items-center justify-between gap-3">
          <div className="min-w-0">
            <h1 className="text-base font-semibold truncate" style={{ color: "var(--text)" }}>
              DMax Staff Portal
            </h1>
            <p className="text-xs truncate" style={{ color: "var(--text-muted)" }}>
              Signed in as {user.username} ({user.role})
            </p>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => void handleLogout()}
              disabled={logoutPending}
              className="min-h-[44px] px-3.5 rounded-[var(--radius-md)] border text-sm font-medium transition-opacity hover:opacity-85 disabled:opacity-50 cursor-pointer"
              style={{
                backgroundColor: "var(--surface-subtle)",
                borderColor: "var(--border)",
                color: "var(--text)",
              }}
            >
              {logoutPending ? "Signing out..." : "Sign out"}
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 w-full max-w-6xl mx-auto px-3 sm:px-6 py-4 space-y-4">
        {isAdmin && (
          <div
            role="tablist"
            aria-label="Staff views"
            className="flex flex-wrap gap-2 border-b pb-3"
            style={{ borderColor: "var(--border)" }}
          >
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "tickets"}
              onClick={() => setActiveTab("tickets")}
              className="min-h-[44px] px-4 rounded-[var(--radius-md)] border text-sm font-medium cursor-pointer"
              style={{
                backgroundColor:
                  activeTab === "tickets" ? "var(--primary)" : "var(--surface)",
                borderColor:
                  activeTab === "tickets" ? "var(--primary)" : "var(--border)",
                color: activeTab === "tickets" ? "var(--on-primary)" : "var(--text)",
              }}
            >
              Tickets
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "audit"}
              onClick={() => setActiveTab("audit")}
              className="min-h-[44px] px-4 rounded-[var(--radius-md)] border text-sm font-medium cursor-pointer"
              style={{
                backgroundColor:
                  activeTab === "audit" ? "var(--primary)" : "var(--surface)",
                borderColor:
                  activeTab === "audit" ? "var(--primary)" : "var(--border)",
                color: activeTab === "audit" ? "var(--on-primary)" : "var(--text)",
              }}
            >
              Audit Log
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "documents"}
              onClick={() => setActiveTab("documents")}
              className="min-h-[44px] px-4 rounded-[var(--radius-md)] border text-sm font-medium cursor-pointer"
              style={{
                backgroundColor:
                  activeTab === "documents" ? "var(--primary)" : "var(--surface)",
                borderColor:
                  activeTab === "documents" ? "var(--primary)" : "var(--border)",
                color: activeTab === "documents" ? "var(--on-primary)" : "var(--text)",
              }}
            >
              Documents
            </button>
          </div>
        )}

        {activeTab === "tickets" && (
          <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)] gap-4 items-start">
            <section
              aria-labelledby="tickets-heading"
              className="rounded-[var(--radius-lg)] border p-4 space-y-4 min-w-0"
              style={{
                backgroundColor: "var(--surface)",
                borderColor: "var(--border)",
              }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2
                  id="tickets-heading"
                  className="text-base font-semibold"
                  style={{ color: "var(--text)" }}
                >
                  Support Tickets ({ticketsTotal})
                </h2>
                <button
                  type="button"
                  onClick={() => void loadTickets(token, statusFilter, ticketOffset)}
                  disabled={ticketsLoading}
                  className="min-h-[44px] px-3 rounded-[var(--radius-md)] border text-sm font-medium disabled:opacity-50 cursor-pointer"
                  style={{
                    backgroundColor: "var(--surface-subtle)",
                    borderColor: "var(--border)",
                    color: "var(--text)",
                  }}
                >
                  Refresh
                </button>
              </div>

              <div className="space-y-1.5">
                <label
                  htmlFor="ticket-status-filter"
                  className="block text-xs font-medium"
                  style={{ color: "var(--text-muted)" }}
                >
                  Filter by status
                </label>
                <select
                  id="ticket-status-filter"
                  value={statusFilter}
                  onChange={(e) => {
                    setStatusFilter(e.target.value as TicketStatus | "");
                    setTicketOffset(0);
                  }}
                  className="w-full min-h-[44px] px-3 rounded-[var(--radius-md)] border text-sm"
                  style={{
                    backgroundColor: "var(--background)",
                    borderColor: "var(--border)",
                    color: "var(--text)",
                  }}
                >
                  <option value="">All statuses</option>
                  {TICKET_STATUSES.map((st) => (
                    <option key={st} value={st}>
                      {TICKET_STATUS_LABELS[st]}
                    </option>
                  ))}
                </select>
              </div>

              {ticketsError && (
                <div
                  role="alert"
                  className="rounded-[var(--radius-md)] border px-3 py-2.5 text-sm flex flex-wrap items-center justify-between gap-2"
                  style={{
                    backgroundColor: "var(--error-bg)",
                    borderColor: "var(--status-error)",
                    color: "var(--error-text)",
                  }}
                >
                  <span>{ticketsError}</span>
                  <button
                    type="button"
                    onClick={() => void loadTickets(token, statusFilter, ticketOffset)}
                    className="min-h-[36px] px-2.5 rounded-[var(--radius-sm)] border text-xs font-medium cursor-pointer"
                    style={{
                      borderColor: "var(--status-error)",
                      color: "var(--error-text)",
                    }}
                  >
                    Retry
                  </button>
                </div>
              )}

              {ticketsLoading ? (
                <p
                  className="text-sm py-6 text-center"
                  style={{ color: "var(--text-muted)" }}
                  role="status"
                >
                  Loading tickets...
                </p>
              ) : tickets.length === 0 ? (
                <p
                  className="text-sm py-6 text-center"
                  style={{ color: "var(--text-muted)" }}
                >
                  {statusFilter
                    ? `No ${TICKET_STATUS_LABELS[statusFilter].toLowerCase()} tickets found.`
                    : "No support tickets found."}
                </p>
              ) : (
                <ul className="space-y-2" aria-label="Ticket list">
                  {tickets.map((t) => {
                    const isSelected = selectedTicketId === t.ticket_id;
                    return (
                      <li key={t.ticket_id}>
                        <button
                          type="button"
                          onClick={() => void handleSelectTicket(t.ticket_id)}
                          aria-current={isSelected ? "true" : undefined}
                          className="w-full text-left rounded-[var(--radius-md)] border p-3 space-y-1.5 transition-colors cursor-pointer"
                          style={{
                            backgroundColor: isSelected
                              ? "var(--surface-subtle)"
                              : "var(--background)",
                            borderColor: isSelected ? "var(--primary)" : "var(--border)",
                            color: "var(--text)",
                          }}
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="text-sm font-semibold break-all">
                              {t.ticket_id}
                            </span>
                            <StatusBadge status={t.status} />
                          </div>
                          <div
                            className="flex flex-wrap gap-x-3 gap-y-1 text-xs"
                            style={{ color: "var(--text-muted)" }}
                          >
                            <span>Category: {t.category}</span>
                            <span>Priority: {t.priority}</span>
                            {t.order_id && <span>Order: {t.order_id}</span>}
                          </div>
                          <p
                            className="text-sm line-clamp-2 break-words"
                            style={{ color: "var(--text)" }}
                          >
                            {t.summary_redacted}
                          </p>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}

              {ticketsTotal > PAGE_SIZE && (
                <div className="flex items-center justify-between gap-2 pt-2 border-t" style={{ borderColor: "var(--border)" }}>
                  <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                    {ticketStart}–{ticketEnd} of {ticketsTotal}
                  </span>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      disabled={ticketOffset === 0 || ticketsLoading}
                      onClick={() => setTicketOffset((prev) => Math.max(0, prev - PAGE_SIZE))}
                      className="min-h-[44px] px-3 rounded-[var(--radius-md)] border text-sm font-medium disabled:opacity-45 cursor-pointer"
                      style={{
                        backgroundColor: "var(--surface-subtle)",
                        borderColor: "var(--border)",
                        color: "var(--text)",
                      }}
                    >
                      Previous
                    </button>
                    <button
                      type="button"
                      disabled={ticketOffset + PAGE_SIZE >= ticketsTotal || ticketsLoading}
                      onClick={() => setTicketOffset((prev) => prev + PAGE_SIZE)}
                      className="min-h-[44px] px-3 rounded-[var(--radius-md)] border text-sm font-medium disabled:opacity-45 cursor-pointer"
                      style={{
                        backgroundColor: "var(--surface-subtle)",
                        borderColor: "var(--border)",
                        color: "var(--text)",
                      }}
                    >
                      Next
                    </button>
                  </div>
                </div>
              )}
            </section>

            <section
              aria-labelledby="ticket-detail-heading"
              className="rounded-[var(--radius-lg)] border p-4 space-y-4 min-w-0"
              style={{
                backgroundColor: "var(--surface)",
                borderColor: "var(--border)",
              }}
            >
              <h2
                id="ticket-detail-heading"
                ref={detailHeadingRef}
                tabIndex={-1}
                className="text-base font-semibold outline-none"
                style={{ color: "var(--text)" }}
              >
                {selectedTicket ? `Ticket ${selectedTicket.ticket_id}` : "Ticket Details"}
              </h2>

              {detailError && (
                <div
                  role="alert"
                  className="rounded-[var(--radius-md)] border px-3 py-2.5 text-sm"
                  style={{
                    backgroundColor: "var(--error-bg)",
                    borderColor: "var(--status-error)",
                    color: "var(--error-text)",
                  }}
                >
                  {detailError}
                </div>
              )}

              {detailLoading ? (
                <p
                  className="text-sm py-6 text-center"
                  style={{ color: "var(--text-muted)" }}
                  role="status"
                >
                  Loading ticket details...
                </p>
              ) : !selectedTicket ? (
                <p className="text-sm py-6" style={{ color: "var(--text-muted)" }}>
                  Select a ticket from the list to view its details and update its status.
                </p>
              ) : (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center gap-2">
                    <StatusBadge status={selectedTicket.status} />
                    <span
                      className="text-xs px-2.5 py-0.5 rounded-[var(--radius-full)] border"
                      style={{
                        backgroundColor: "var(--surface-subtle)",
                        borderColor: "var(--border)",
                        color: "var(--text-muted)",
                      }}
                    >
                      Priority: {selectedTicket.priority}
                    </span>
                  </div>

                  <dl className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-sm">
                    <div>
                      <dt className="text-xs" style={{ color: "var(--text-muted)" }}>
                        Category
                      </dt>
                      <dd className="font-medium break-words">{selectedTicket.category}</dd>
                    </div>
                    <div>
                      <dt className="text-xs" style={{ color: "var(--text-muted)" }}>
                        Order ID
                      </dt>
                      <dd className="font-medium break-words">
                        {selectedTicket.order_id ?? "None"}
                      </dd>
                    </div>
                    <div className="sm:col-span-2">
                      <dt className="text-xs" style={{ color: "var(--text-muted)" }}>
                        Created
                      </dt>
                      <dd className="font-medium">
                        {formatIsoTimestamp(selectedTicket.created_at)}
                      </dd>
                    </div>
                  </dl>

                  <div className="space-y-1.5">
                    <h3 className="text-xs font-medium" style={{ color: "var(--text-muted)" }}>
                      Redacted Summary
                    </h3>
                    <div
                      className="rounded-[var(--radius-md)] border p-3 text-sm whitespace-pre-wrap break-words"
                      style={{
                        backgroundColor: "var(--background)",
                        borderColor: "var(--border)",
                        color: "var(--text)",
                      }}
                    >
                      {selectedTicket.summary_redacted}
                    </div>
                  </div>

                  <form onSubmit={handleStatusUpdate} className="space-y-3 pt-2 border-t" style={{ borderColor: "var(--border)" }}>
                    <div className="space-y-1.5">
                      <label
                        htmlFor="detail-status-select"
                        className="block text-sm font-medium"
                        style={{ color: "var(--text)" }}
                      >
                        Update status
                      </label>
                      <div className="flex flex-wrap gap-2">
                        <select
                          id="detail-status-select"
                          value={pendingStatus}
                          onChange={(e) => setPendingStatus(e.target.value as TicketStatus)}
                          disabled={statusUpdating}
                          className="flex-1 min-w-[160px] min-h-[44px] px-3 rounded-[var(--radius-md)] border text-sm"
                          style={{
                            backgroundColor: "var(--background)",
                            borderColor: "var(--border)",
                            color: "var(--text)",
                          }}
                        >
                          {TICKET_STATUSES.map((st) => (
                            <option key={st} value={st}>
                              {TICKET_STATUS_LABELS[st]}
                            </option>
                          ))}
                        </select>
                        <button
                          type="submit"
                          disabled={statusUpdating || pendingStatus === selectedTicket.status}
                          className="min-h-[44px] px-4 rounded-[var(--radius-md)] text-sm font-medium transition-opacity hover:opacity-90 disabled:opacity-50 cursor-pointer"
                          style={{
                            backgroundColor: "var(--primary)",
                            color: "var(--on-primary)",
                          }}
                        >
                          {statusUpdating ? "Updating..." : "Save status"}
                        </button>
                      </div>
                    </div>

                    {statusFeedback && (
                      <p
                        role="status"
                        className="text-sm font-medium"
                        style={{ color: "var(--status-ok)" }}
                      >
                        {statusFeedback}
                      </p>
                    )}
                  </form>
                </div>
              )}
            </section>
          </div>
        )}

        {activeTab === "audit" && isAdmin && (
          <section
            aria-labelledby="audit-heading"
            className="rounded-[var(--radius-lg)] border p-4 space-y-4"
            style={{
              backgroundColor: "var(--surface)",
              borderColor: "var(--border)",
            }}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2
                id="audit-heading"
                className="text-base font-semibold"
                style={{ color: "var(--text)" }}
              >
                Staff Audit Log ({auditTotal})
              </h2>
              <button
                type="button"
                onClick={() => void loadAudit(token, auditEventFilter, auditOffset)}
                disabled={auditLoading}
                className="min-h-[44px] px-3 rounded-[var(--radius-md)] border text-sm font-medium disabled:opacity-50 cursor-pointer"
                style={{
                  backgroundColor: "var(--surface-subtle)",
                  borderColor: "var(--border)",
                  color: "var(--text)",
                }}
              >
                Refresh
              </button>
            </div>

            <div className="max-w-xs space-y-1.5">
              <label
                htmlFor="audit-event-filter"
                className="block text-xs font-medium"
                style={{ color: "var(--text-muted)" }}
              >
                Filter by event type
              </label>
              <select
                id="audit-event-filter"
                value={auditEventFilter}
                onChange={(e) => {
                  setAuditEventFilter(e.target.value);
                  setAuditOffset(0);
                }}
                className="w-full min-h-[44px] px-3 rounded-[var(--radius-md)] border text-sm"
                style={{
                  backgroundColor: "var(--background)",
                  borderColor: "var(--border)",
                  color: "var(--text)",
                }}
              >
                <option value="">All events</option>
                {AUDIT_EVENT_TYPES.map((ev) => (
                  <option key={ev} value={ev}>
                    {ev}
                  </option>
                ))}
              </select>
            </div>

            {auditError && (
              <div
                role="alert"
                className="rounded-[var(--radius-md)] border px-3 py-2.5 text-sm"
                style={{
                  backgroundColor: "var(--error-bg)",
                  borderColor: "var(--status-error)",
                  color: "var(--error-text)",
                }}
              >
                {auditError}
              </div>
            )}

            {auditLoading ? (
              <p
                className="text-sm py-6 text-center"
                style={{ color: "var(--text-muted)" }}
                role="status"
              >
                Loading audit log...
              </p>
            ) : auditEntries.length === 0 ? (
              <p
                className="text-sm py-6 text-center"
                style={{ color: "var(--text-muted)" }}
              >
                No audit entries found.
              </p>
            ) : (
              <ul className="space-y-2" aria-label="Audit log entries">
                {auditEntries.map((entry) => (
                  <li
                    key={entry.id}
                    className="rounded-[var(--radius-md)] border p-3 text-sm space-y-1"
                    style={{
                      backgroundColor: "var(--background)",
                      borderColor: "var(--border)",
                    }}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-semibold break-words">
                        {entry.event_type}
                      </span>
                      <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                        {formatIsoTimestamp(entry.created_at)}
                      </span>
                    </div>
                    <div
                      className="flex flex-wrap gap-x-4 gap-y-1 text-xs"
                      style={{ color: "var(--text-muted)" }}
                    >
                      <span>User: {entry.username ?? "—"}</span>
                      {entry.target_id && (
                        <span>
                          Target: {entry.target_type ? `${entry.target_type} ` : ""}
                          {entry.target_id}
                        </span>
                      )}
                      <span>Detail: {formatAuditDetail(entry.detail)}</span>
                    </div>
                  </li>
                ))}
              </ul>
            )}

            {auditTotal > PAGE_SIZE && (
              <div className="flex items-center justify-between gap-2 pt-2 border-t" style={{ borderColor: "var(--border)" }}>
                <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                  {auditStart}–{auditEnd} of {auditTotal}
                </span>
                <div className="flex gap-2">
                  <button
                    type="button"
                    disabled={auditOffset === 0 || auditLoading}
                    onClick={() => setAuditOffset((prev) => Math.max(0, prev - PAGE_SIZE))}
                    className="min-h-[44px] px-3 rounded-[var(--radius-md)] border text-sm font-medium disabled:opacity-45 cursor-pointer"
                    style={{
                      backgroundColor: "var(--surface-subtle)",
                      borderColor: "var(--border)",
                      color: "var(--text)",
                    }}
                  >
                    Previous
                  </button>
                  <button
                    type="button"
                    disabled={auditOffset + PAGE_SIZE >= auditTotal || auditLoading}
                    onClick={() => setAuditOffset((prev) => prev + PAGE_SIZE)}
                    className="min-h-[44px] px-3 rounded-[var(--radius-md)] border text-sm font-medium disabled:opacity-45 cursor-pointer"
                    style={{
                      backgroundColor: "var(--surface-subtle)",
                      borderColor: "var(--border)",
                      color: "var(--text)",
                    }}
                  >
                    Next
                  </button>
                </div>
              </div>
            )}
          </section>
        )}

        {activeTab === "documents" && isAdmin && (
          <AdminDocumentsPanel
            token={token}
            onUnauthorized={() => resetToLogin(STAFF_SESSION_EXPIRED_ERROR)}
          />
        )}
      </main>
    </div>
  );
}
