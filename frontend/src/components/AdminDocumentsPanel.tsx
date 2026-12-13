"use client";

import { ChangeEvent, FormEvent, useCallback, useEffect, useRef, useState } from "react";
import {
  fetchStaffDocumentDetail,
  fetchStaffDocuments,
  performStaffDocumentAction,
  uploadStaffDocument,
} from "@/lib/staffApi";
import {
  decodeUtf8FileBytes,
  DOCUMENT_STATUS_LABELS,
  DOCUMENT_STATUSES,
  formatIsoTimestamp,
  getAvailableDocumentActions,
  getUtf8ByteLength,
  isAllowedDocumentFileName,
  MAX_UPLOAD_CONTENT_BYTES,
  MAX_UPLOAD_TITLE_LEN,
  StaffApiError,
  validateDocumentUpload,
} from "@/lib/staffUi";
import type {
  DocumentActionType,
  DocumentStatus,
  StaffDocument,
} from "@/lib/types";

const DOC_PAGE_SIZE = 20;

function DocumentStatusBadge({ status }: { status: DocumentStatus }) {
  const color =
    status === "approved"
      ? "var(--status-ok)"
      : status === "pending"
        ? "var(--status-warn)"
        : "var(--status-error)";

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
      <span>{DOCUMENT_STATUS_LABELS[status] ?? status}</span>
    </span>
  );
}

interface AdminDocumentsPanelProps {
  token: string;
  onUnauthorized: () => void;
}

export function AdminDocumentsPanel({
  token,
  onUnauthorized,
}: AdminDocumentsPanelProps) {
  // List state
  const [statusFilter, setStatusFilter] = useState<DocumentStatus | "">("");
  const [offset, setOffset] = useState(0);
  const [documents, setDocuments] = useState<StaffDocument[]>([]);
  const [total, setTotal] = useState(0);
  const [listLoading, setListLoading] = useState(false);
  const [listError, setListError] = useState<string | null>(null);

  // Detail state
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [selectedDoc, setSelectedDoc] = useState<StaffDocument | null>(null);
  const [openedDocIds, setOpenedDocIds] = useState<Record<string, boolean>>({});
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [confirmAction, setConfirmAction] = useState<DocumentActionType | null>(null);
  const [actionPending, setActionPending] = useState(false);
  const [actionFeedback, setActionFeedback] = useState<string | null>(null);

  // Upload state
  const [uploadTitle, setUploadTitle] = useState("");
  const [uploadContent, setUploadContent] = useState("");
  const [uploadFileName, setUploadFileName] = useState<string | null>(null);
  const [uploadPending, setUploadPending] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadFeedback, setUploadFeedback] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const detailHeadingRef = useRef<HTMLHeadingElement | null>(null);

  const handleApiError = useCallback(
    (err: unknown, setError: (msg: string) => void) => {
      if (err instanceof StaffApiError) {
        if (err.statusCode === 401) {
          onUnauthorized();
          return;
        }
        setError(err.message);
        return;
      }
      setError("An unexpected error occurred. Please try again.");
    },
    [onUnauthorized]
  );

  const loadDocuments = useCallback(
    async (authToken: string, status: DocumentStatus | "", pageOffset: number) => {
      setListLoading(true);
      setListError(null);
      try {
        const res = await fetchStaffDocuments(authToken, {
          status,
          limit: DOC_PAGE_SIZE,
          offset: pageOffset,
        });
        setDocuments(res.documents);
        setTotal(res.total);
      } catch (err) {
        handleApiError(err, setListError);
      } finally {
        setListLoading(false);
      }
    },
    [handleApiError]
  );

  useEffect(() => {
    void loadDocuments(token, statusFilter, offset);
  }, [token, statusFilter, offset, loadDocuments]);

  const handleFileChange = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) {
      return;
    }
    setUploadError(null);
    setUploadFeedback(null);

    if (!isAllowedDocumentFileName(file.name)) {
      setUploadError("Please choose a .txt or .md file.");
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }

    if (file.size > MAX_UPLOAD_CONTENT_BYTES) {
      setUploadError("File exceeds the 100 KB UTF-8 size limit.");
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }

    try {
      const buffer = await file.arrayBuffer();
      const decoded = decodeUtf8FileBytes(new Uint8Array(buffer));
      if (!decoded.ok) {
        setUploadError(decoded.error);
        if (fileInputRef.current) fileInputRef.current.value = "";
        return;
      }
      setUploadContent(decoded.text);
      setUploadFileName(file.name);
      if (!uploadTitle.trim()) {
        const baseName = file.name.replace(/\.(txt|md)$/i, "").trim();
        if (baseName) {
          setUploadTitle(baseName.slice(0, MAX_UPLOAD_TITLE_LEN));
        }
      }
    } catch {
      setUploadError("Unable to read the selected file.");
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleUploadSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (uploadPending) return;
    setUploadError(null);
    setUploadFeedback(null);

    const validation = validateDocumentUpload(uploadTitle, uploadContent);
    if (!validation.ok) {
      setUploadError(validation.error);
      return;
    }

    setUploadPending(true);
    try {
      const created = await uploadStaffDocument(
        token,
        validation.title,
        validation.content
      );
      setUploadTitle("");
      setUploadContent("");
      setUploadFileName(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      setUploadFeedback(`Uploaded "${created.title}" as pending review.`);
      setOffset(0);
      await loadDocuments(token, statusFilter, 0);
    } catch (err) {
      handleApiError(err, setUploadError);
    } finally {
      setUploadPending(false);
    }
  };

  const handleSelectDocument = async (docId: string) => {
    setSelectedDocId(docId);
    setDetailLoading(true);
    setDetailError(null);
    setActionFeedback(null);
    setConfirmAction(null);
    try {
      const detail = await fetchStaffDocumentDetail(token, docId);
      setSelectedDoc(detail);
      if (typeof detail.content === "string") {
        setOpenedDocIds((prev) => ({ ...prev, [detail.id]: true }));
      }
      requestAnimationFrame(() => {
        detailHeadingRef.current?.focus();
      });
    } catch (err) {
      handleApiError(err, setDetailError);
    } finally {
      setDetailLoading(false);
    }
  };

  const handleConfirmAction = async () => {
    if (!selectedDoc || !confirmAction || actionPending) return;
    const action = confirmAction;
    setActionPending(true);
    setDetailError(null);
    setActionFeedback(null);
    try {
      const updated = await performStaffDocumentAction(
        token,
        selectedDoc.id,
        action
      );
      setSelectedDoc({
        ...updated,
        content: selectedDoc.content,
      });
      setConfirmAction(null);
      const message =
        action === "approve"
          ? "Document approved and indexed for search."
          : action === "reject"
            ? "Document rejected."
            : "Document revoked and removed from search.";
      setActionFeedback(message);
      await loadDocuments(token, statusFilter, offset);
    } catch (err) {
      setConfirmAction(null);
      handleApiError(err, setDetailError);
    } finally {
      setActionPending(false);
    }
  };

  const byteLength = getUtf8ByteLength(uploadContent);
  const overLimit = byteLength > MAX_UPLOAD_CONTENT_BYTES;
  const availableActions = getAvailableDocumentActions(selectedDoc, openedDocIds);
  const listStart = total === 0 ? 0 : offset + 1;
  const listEnd = Math.min(offset + documents.length, total);

  return (
    <div className="space-y-4">
      <section
        aria-labelledby="doc-upload-heading"
        className="rounded-[var(--radius-lg)] border p-4 space-y-4"
        style={{
          backgroundColor: "var(--surface)",
          borderColor: "var(--border)",
        }}
      >
        <div className="space-y-1">
          <h2
            id="doc-upload-heading"
            className="text-base font-semibold"
            style={{ color: "var(--text)" }}
          >
            Upload Knowledge Base Document
          </h2>
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>
            New documents start as pending and are only indexed after you open and approve them.
          </p>
        </div>

        {uploadError && (
          <div
            role="alert"
            className="rounded-[var(--radius-md)] border px-3 py-2.5 text-sm"
            style={{
              backgroundColor: "var(--error-bg)",
              borderColor: "var(--status-error)",
              color: "var(--error-text)",
            }}
          >
            {uploadError}
          </div>
        )}

        {uploadFeedback && (
          <p
            role="status"
            className="text-sm font-medium"
            style={{ color: "var(--status-ok)" }}
          >
            {uploadFeedback}
          </p>
        )}

        <form onSubmit={handleUploadSubmit} className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-1.5">
              <label
                htmlFor="doc-upload-title"
                className="block text-sm font-medium"
                style={{ color: "var(--text)" }}
              >
                Document title
              </label>
              <input
                id="doc-upload-title"
                type="text"
                maxLength={MAX_UPLOAD_TITLE_LEN}
                value={uploadTitle}
                onChange={(e) => setUploadTitle(e.target.value)}
                disabled={uploadPending}
                placeholder="e.g. Warranty Extension Policy"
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
                htmlFor="doc-upload-file"
                className="block text-sm font-medium"
                style={{ color: "var(--text)" }}
              >
                Load from .txt or .md file (optional)
              </label>
              <input
                id="doc-upload-file"
                ref={fileInputRef}
                type="file"
                accept=".txt,.md,text/plain,text/markdown"
                onChange={(e) => void handleFileChange(e)}
                disabled={uploadPending}
                className="w-full min-h-[44px] px-2.5 py-2 rounded-[var(--radius-md)] border text-sm"
                style={{
                  backgroundColor: "var(--background)",
                  borderColor: "var(--border)",
                  color: "var(--text-muted)",
                }}
              />
              {uploadFileName && (
                <p className="text-xs break-all" style={{ color: "var(--text-muted)" }}>
                  Loaded file: {uploadFileName}
                </p>
              )}
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label
                htmlFor="doc-upload-content"
                className="block text-sm font-medium"
                style={{ color: "var(--text)" }}
              >
                Document content
              </label>
              <span
                className="text-xs"
                style={{
                  color: overLimit ? "var(--status-error)" : "var(--text-muted)",
                }}
              >
                {byteLength.toLocaleString()} / {MAX_UPLOAD_CONTENT_BYTES.toLocaleString()} bytes
              </span>
            </div>
            <textarea
              id="doc-upload-content"
              rows={6}
              value={uploadContent}
              onChange={(e) => setUploadContent(e.target.value)}
              disabled={uploadPending}
              placeholder="Paste plain text or Markdown content here (UTF-8, max 100 KB)..."
              className="w-full p-3 rounded-[var(--radius-md)] border text-sm font-mono resize-y"
              style={{
                backgroundColor: "var(--background)",
                borderColor: overLimit ? "var(--status-error)" : "var(--border)",
                color: "var(--text)",
              }}
            />
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="submit"
              disabled={uploadPending}
              className="min-h-[44px] px-4 rounded-[var(--radius-md)] text-sm font-medium transition-opacity hover:opacity-90 disabled:opacity-50 cursor-pointer"
              style={{
                backgroundColor: "var(--primary)",
                color: "var(--on-primary)",
              }}
            >
              {uploadPending ? "Uploading..." : "Upload document"}
            </button>
          </div>
        </form>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)] gap-4 items-start">
        <section
          aria-labelledby="docs-list-heading"
          className="rounded-[var(--radius-lg)] border p-4 space-y-4 min-w-0"
          style={{
            backgroundColor: "var(--surface)",
            borderColor: "var(--border)",
          }}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2
              id="docs-list-heading"
              className="text-base font-semibold"
              style={{ color: "var(--text)" }}
            >
              Uploaded Documents ({total})
            </h2>
            <button
              type="button"
              onClick={() => void loadDocuments(token, statusFilter, offset)}
              disabled={listLoading || actionPending}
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
              htmlFor="doc-status-filter"
              className="block text-xs font-medium"
              style={{ color: "var(--text-muted)" }}
            >
              Filter by status
            </label>
            <select
              id="doc-status-filter"
              value={statusFilter}
              onChange={(e) => {
                setStatusFilter(e.target.value as DocumentStatus | "");
                setOffset(0);
              }}
              className="w-full min-h-[44px] px-3 rounded-[var(--radius-md)] border text-sm"
              style={{
                backgroundColor: "var(--background)",
                borderColor: "var(--border)",
                color: "var(--text)",
              }}
            >
              <option value="">All statuses</option>
              {DOCUMENT_STATUSES.map((st) => (
                <option key={st} value={st}>
                  {DOCUMENT_STATUS_LABELS[st]}
                </option>
              ))}
            </select>
          </div>

          {listError && (
            <div
              role="alert"
              className="rounded-[var(--radius-md)] border px-3 py-2.5 text-sm flex flex-wrap items-center justify-between gap-2"
              style={{
                backgroundColor: "var(--error-bg)",
                borderColor: "var(--status-error)",
                color: "var(--error-text)",
              }}
            >
              <span>{listError}</span>
              <button
                type="button"
                onClick={() => void loadDocuments(token, statusFilter, offset)}
                className="min-h-[36px] px-2.5 rounded-[var(--radius-sm)] border text-xs font-medium cursor-pointer"
                style={{
                  backgroundColor: "var(--surface)",
                  borderColor: "var(--status-error)",
                  color: "var(--error-text)",
                }}
              >
                Retry
              </button>
            </div>
          )}

          {listLoading ? (
            <p
              className="text-sm py-6 text-center"
              style={{ color: "var(--text-muted)" }}
              role="status"
            >
              Loading documents...
            </p>
          ) : documents.length === 0 ? (
            <p
              className="text-sm py-6 text-center"
              style={{ color: "var(--text-muted)" }}
            >
              {statusFilter
                ? `No ${DOCUMENT_STATUS_LABELS[statusFilter].toLowerCase()} documents found.`
                : "No uploaded documents found."}
            </p>
          ) : (
            <ul className="space-y-2" aria-label="Document list">
              {documents.map((doc) => {
                const isSelected = selectedDocId === doc.id;
                return (
                  <li key={doc.id}>
                    <button
                      type="button"
                      onClick={() => void handleSelectDocument(doc.id)}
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
                        <span className="text-sm font-semibold break-words">
                          {doc.title}
                        </span>
                        <DocumentStatusBadge status={doc.status} />
                      </div>
                      <div
                        className="flex flex-wrap gap-x-3 gap-y-1 text-xs"
                        style={{ color: "var(--text-muted)" }}
                      >
                        <span>Uploaded: {formatIsoTimestamp(doc.created_at)}</span>
                        {doc.reviewed_at && (
                          <span>Reviewed: {formatIsoTimestamp(doc.reviewed_at)}</span>
                        )}
                        {doc.revoked_at && (
                          <span>Revoked: {formatIsoTimestamp(doc.revoked_at)}</span>
                        )}
                      </div>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}

          {total > DOC_PAGE_SIZE && (
            <div
              className="flex items-center justify-between gap-2 pt-2 border-t"
              style={{ borderColor: "var(--border)" }}
            >
              <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                {listStart}–{listEnd} of {total}
              </span>
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={offset === 0 || listLoading}
                  onClick={() => setOffset((prev) => Math.max(0, prev - DOC_PAGE_SIZE))}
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
                  disabled={offset + DOC_PAGE_SIZE >= total || listLoading}
                  onClick={() => setOffset((prev) => prev + DOC_PAGE_SIZE)}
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
          aria-labelledby="doc-detail-heading"
          className="rounded-[var(--radius-lg)] border p-4 space-y-4 min-w-0"
          style={{
            backgroundColor: "var(--surface)",
            borderColor: "var(--border)",
          }}
        >
          <h2
            id="doc-detail-heading"
            ref={detailHeadingRef}
            tabIndex={-1}
            className="text-base font-semibold outline-none break-words"
            style={{ color: "var(--text)" }}
          >
            {selectedDoc ? selectedDoc.title : "Document Details"}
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

          {actionFeedback && (
            <p
              role="status"
              className="text-sm font-medium"
              style={{ color: "var(--status-ok)" }}
            >
              {actionFeedback}
            </p>
          )}

          {detailLoading ? (
            <p
              className="text-sm py-6 text-center"
              style={{ color: "var(--text-muted)" }}
              role="status"
            >
              Loading document content...
            </p>
          ) : !selectedDoc ? (
            <p className="text-sm py-6" style={{ color: "var(--text-muted)" }}>
              Select a document from the list to inspect its plain-text content and review actions.
            </p>
          ) : (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center gap-2">
                <DocumentStatusBadge status={selectedDoc.status} />
                {selectedDoc.status === "approved" && (
                  <span
                    className="text-xs px-2.5 py-0.5 rounded-[var(--radius-full)] border"
                    style={{
                      backgroundColor: "var(--surface-subtle)",
                      borderColor: "var(--border)",
                      color: "var(--text-muted)",
                    }}
                  >
                    {selectedDoc.chunk_count} chunks indexed
                  </span>
                )}
              </div>

              <dl className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-sm">
                <div>
                  <dt className="text-xs" style={{ color: "var(--text-muted)" }}>
                    Uploaded by
                  </dt>
                  <dd className="font-medium break-words">
                    {selectedDoc.uploaded_by_username}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs" style={{ color: "var(--text-muted)" }}>
                    Uploaded at
                  </dt>
                  <dd className="font-medium">
                    {formatIsoTimestamp(selectedDoc.created_at)}
                  </dd>
                </div>
                {selectedDoc.reviewed_at && (
                  <>
                    <div>
                      <dt className="text-xs" style={{ color: "var(--text-muted)" }}>
                        Reviewed by
                      </dt>
                      <dd className="font-medium break-words">
                        {selectedDoc.reviewed_by_username ?? "—"}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-xs" style={{ color: "var(--text-muted)" }}>
                        Reviewed at
                      </dt>
                      <dd className="font-medium">
                        {formatIsoTimestamp(selectedDoc.reviewed_at)}
                      </dd>
                    </div>
                  </>
                )}
                {selectedDoc.revoked_at && (
                  <>
                    <div>
                      <dt className="text-xs" style={{ color: "var(--text-muted)" }}>
                        Revoked by
                      </dt>
                      <dd className="font-medium break-words">
                        {selectedDoc.revoked_by_username ?? "—"}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-xs" style={{ color: "var(--text-muted)" }}>
                        Revoked at
                      </dt>
                      <dd className="font-medium">
                        {formatIsoTimestamp(selectedDoc.revoked_at)}
                      </dd>
                    </div>
                  </>
                )}
              </dl>

              <div className="space-y-1.5">
                <h3 className="text-xs font-medium" style={{ color: "var(--text-muted)" }}>
                  Full content (plain text)
                </h3>
                <pre
                  className="rounded-[var(--radius-md)] border p-3 text-xs sm:text-sm font-mono whitespace-pre-wrap break-words max-h-[420px] overflow-y-auto"
                  style={{
                    backgroundColor: "var(--background)",
                    borderColor: "var(--border)",
                    color: "var(--text)",
                  }}
                >
                  {selectedDoc.content ?? ""}
                </pre>
              </div>

              {availableActions.length > 0 && (
                <div
                  className="pt-3 border-t space-y-3"
                  style={{ borderColor: "var(--border)" }}
                >
                  {confirmAction === null ? (
                    <div className="flex flex-wrap gap-2">
                      {availableActions.includes("approve") && (
                        <button
                          type="button"
                          disabled={actionPending || detailLoading}
                          onClick={() => setConfirmAction("approve")}
                          className="min-h-[44px] px-4 rounded-[var(--radius-md)] text-sm font-medium transition-opacity hover:opacity-90 disabled:opacity-50 cursor-pointer"
                          style={{
                            backgroundColor: "var(--primary)",
                            color: "var(--on-primary)",
                          }}
                        >
                          Approve
                        </button>
                      )}
                      {availableActions.includes("reject") && (
                        <button
                          type="button"
                          disabled={actionPending || detailLoading}
                          onClick={() => setConfirmAction("reject")}
                          className="min-h-[44px] px-4 rounded-[var(--radius-md)] border text-sm font-medium transition-opacity hover:opacity-90 disabled:opacity-50 cursor-pointer"
                          style={{
                            backgroundColor: "var(--surface-subtle)",
                            borderColor: "var(--border)",
                            color: "var(--text)",
                          }}
                        >
                          Reject
                        </button>
                      )}
                      {availableActions.includes("revoke") && (
                        <button
                          type="button"
                          disabled={actionPending || detailLoading}
                          onClick={() => setConfirmAction("revoke")}
                          className="min-h-[44px] px-4 rounded-[var(--radius-md)] border text-sm font-medium transition-opacity hover:opacity-90 disabled:opacity-50 cursor-pointer"
                          style={{
                            backgroundColor: "var(--error-bg)",
                            borderColor: "var(--status-error)",
                            color: "var(--error-text)",
                          }}
                        >
                          Revoke
                        </button>
                      )}
                    </div>
                  ) : (
                    <div
                      role="region"
                      aria-label="Confirm document action"
                      className="rounded-[var(--radius-md)] border p-3 space-y-3"
                      style={{
                        backgroundColor: "var(--surface-subtle)",
                        borderColor:
                          confirmAction === "revoke"
                            ? "var(--status-error)"
                            : "var(--border)",
                        color: "var(--text)",
                      }}
                    >
                      <p className="text-sm font-medium break-words">
                        {confirmAction === "approve"
                          ? `Approve "${selectedDoc.title}" and index it for customer search?`
                          : confirmAction === "reject"
                            ? `Reject "${selectedDoc.title}"? Rejected documents cannot be approved later.`
                            : `Revoke "${selectedDoc.title}" and remove it from customer search?`}
                      </p>
                      <div className="flex flex-wrap gap-2">
                        <button
                          type="button"
                          disabled={actionPending}
                          onClick={() => void handleConfirmAction()}
                          className="min-h-[44px] px-4 rounded-[var(--radius-md)] border text-sm font-medium transition-opacity hover:opacity-90 disabled:opacity-50 cursor-pointer"
                          style={
                            confirmAction === "revoke"
                              ? {
                                  backgroundColor: "var(--error-bg)",
                                  borderColor: "var(--status-error)",
                                  color: "var(--error-text)",
                                }
                              : {
                                  backgroundColor: "var(--primary)",
                                  borderColor: "var(--primary)",
                                  color: "var(--on-primary)",
                                }
                          }
                        >
                          {actionPending
                            ? confirmAction === "approve"
                              ? "Approving..."
                              : confirmAction === "reject"
                                ? "Rejecting..."
                                : "Revoking..."
                            : confirmAction === "approve"
                              ? "Confirm approve"
                              : confirmAction === "reject"
                                ? "Confirm reject"
                                : "Confirm revoke"}
                        </button>
                        <button
                          type="button"
                          disabled={actionPending}
                          onClick={() => setConfirmAction(null)}
                          className="min-h-[44px] px-4 rounded-[var(--radius-md)] border text-sm font-medium disabled:opacity-50 cursor-pointer"
                          style={{
                            backgroundColor: "var(--background)",
                            borderColor: "var(--border)",
                            color: "var(--text)",
                          }}
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
