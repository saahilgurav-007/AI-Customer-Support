import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  canOfferDocumentApprove,
  clearStaffToken,
  decodeUtf8FileBytes,
  extractRetryAfter,
  formatAuditDetail,
  formatRetryWait,
  formatStaffError,
  getAvailableDocumentActions,
  getStaffToken,
  isAllowedDocumentFileName,
  MAX_UPLOAD_CONTENT_BYTES,
  setStaffToken,
  STAFF_CONNECTION_ERROR,
  STAFF_FORBIDDEN_ERROR,
  STAFF_INVALID_CREDENTIALS_ERROR,
  STAFF_SESSION_EXPIRED_ERROR,
  STAFF_TOKEN_STORAGE_KEY,
  validateDocumentUpload,
} from "../src/lib/staffUi.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const staffUiPath = path.resolve(__dirname, "../src/lib/staffUi.ts");
const staffApiPath = path.resolve(__dirname, "../src/lib/staffApi.ts");
const staffAppPath = path.resolve(__dirname, "../src/components/StaffApp.tsx");
const adminDocsPanelPath = path.resolve(__dirname, "../src/components/AdminDocumentsPanel.tsx");
const staffPagePath = path.resolve(__dirname, "../src/app/staff/page.tsx");
const chatAppPath = path.resolve(__dirname, "../src/components/ChatApp.tsx");
const customerApiPath = path.resolve(__dirname, "../src/lib/api.ts");
const tokensCssPath = path.resolve(__dirname, "../src/styles/tokens.css");
const globalsCssPath = path.resolve(__dirname, "../src/app/globals.css");

function createMemoryStorage() {
  const map = new Map();
  return {
    getItem(k) {
      return map.has(k) ? map.get(k) : null;
    },
    setItem(k, v) {
      map.set(k, String(v));
    },
    removeItem(k) {
      map.delete(k);
    },
    _map: map,
  };
}

test("staff error mapping handles 400, 401, 403, 409, 413, 429 with wait time, 503, 5xx, and network errors", () => {
  assert.equal(formatStaffError(400), "Invalid request. Please check your input and try again.");
  assert.equal(formatStaffError(400, { detail: "Title cannot be empty." }), "Title cannot be empty.");
  assert.equal(formatStaffError(401, { context: "login" }), STAFF_INVALID_CREDENTIALS_ERROR);
  assert.equal(formatStaffError(401, { context: "session" }), STAFF_SESSION_EXPIRED_ERROR);
  assert.equal(formatStaffError(403), STAFF_FORBIDDEN_ERROR);
  assert.equal(
    formatStaffError(409, { detail: "A document with this title already exists." }),
    "A document with this title already exists."
  );
  assert.equal(formatStaffError(409), "Conflict: this document or action conflicts with existing data.");
  assert.equal(formatStaffError(413), "Document content exceeds the 100 KB UTF-8 size limit.");
  assert.equal(
    formatStaffError(503, { detail: "Embedding service failed; document remains pending." }),
    "Embedding service failed; document remains pending."
  );
  assert.equal(formatStaffError(503), "Service temporarily unavailable. Please try again shortly.");
  assert.equal(formatStaffError(0), STAFF_CONNECTION_ERROR);
  assert.equal(formatStaffError(502), STAFF_CONNECTION_ERROR);

  assert.equal(formatRetryWait(45), "45 seconds");
  assert.equal(formatRetryWait(900), "15 minutes (900s)");
  assert.equal(
    formatStaffError(429, { retryAfter: 900 }),
    "Too many requests. Please wait 15 minutes (900s) before trying again."
  );
  assert.equal(
    formatStaffError(429, { retryAfter: 12 }),
    "Too many requests. Please wait 12 seconds before trying again."
  );
  assert.equal(
    formatStaffError(429),
    "Too many requests. Please wait a moment before trying again."
  );

  assert.equal(extractRetryAfter("900", null), 900);
  assert.equal(extractRetryAfter(null, { retry_after: 42 }), 42);
});

test("staff token is stored in memory and sessionStorage only, and cleared cleanly", () => {
  const mockSessionStorage = createMemoryStorage();
  clearStaffToken(mockSessionStorage);
  assert.equal(getStaffToken(mockSessionStorage), null);

  setStaffToken("dmax_staff_test_token_value", mockSessionStorage);
  assert.equal(mockSessionStorage._map.get(STAFF_TOKEN_STORAGE_KEY), "dmax_staff_test_token_value");
  assert.equal(getStaffToken(mockSessionStorage), "dmax_staff_test_token_value");

  // Restoring from sessionStorage when in-memory cache is cleared
  clearStaffToken(null);
  assert.equal(getStaffToken(mockSessionStorage), "dmax_staff_test_token_value");

  clearStaffToken(mockSessionStorage);
  assert.equal(mockSessionStorage._map.has(STAFF_TOKEN_STORAGE_KEY), false);
  assert.equal(getStaffToken(mockSessionStorage), null);
});

test("staff UI and API files never use localStorage, raw HTML injection, URL tokens, or console logging", () => {
  const files = [staffUiPath, staffApiPath, staffAppPath, adminDocsPanelPath, staffPagePath];
  for (const file of files) {
    const src = fs.readFileSync(file, "utf8");
    assert.equal(src.includes("localStorage"), false, `${path.basename(file)} must not use localStorage`);
    assert.equal(
      src.includes("dangerouslySetInnerHTML"),
      false,
      `${path.basename(file)} must not use dangerouslySetInnerHTML`
    );
    assert.equal(src.includes("innerHTML"), false, `${path.basename(file)} must not use innerHTML`);
    assert.equal(src.includes("window.confirm"), false, `${path.basename(file)} must not use window.confirm`);
    assert.equal(
      /console\.(log|info|warn|error|debug)\s*\(/.test(src),
      false,
      `${path.basename(file)} must not log to console`
    );
    assert.equal(
      /[?&]token=/.test(src),
      false,
      `${path.basename(file)} must not put token in URLs`
    );
  }

  const staffAppSrc = fs.readFileSync(staffAppPath, "utf8");
  assert.ok(
    staffAppSrc.includes("STAFF_SESSION_EXPIRED_ERROR") && staffAppSrc.includes("err.statusCode === 401"),
    "StaffApp must clear session and return to login on 401"
  );
  assert.ok(
    staffAppSrc.includes('activeTab === "documents" && isAdmin'),
    "StaffApp must gate Documents tab behind isAdmin"
  );

  const chatSrc = fs.readFileSync(chatAppPath, "utf8");
  const custApiSrc = fs.readFileSync(customerApiPath, "utf8");
  assert.equal(chatSrc.includes(STAFF_TOKEN_STORAGE_KEY), false);
  assert.equal(custApiSrc.includes(STAFF_TOKEN_STORAGE_KEY), false);
});

test("formatAuditDetail renders plain-text summaries safely", () => {
  assert.equal(formatAuditDetail(null), "—");
  assert.equal(formatAuditDetail({ from: "open", to: "in_progress" }), "open -> in_progress");
  assert.equal(formatAuditDetail({ reason: "invalid_credentials" }), "invalid credentials");
});

test("theme CSS sets color-scheme and dark-mode safe form control and autofill styles", () => {
  const tokensCss = fs.readFileSync(tokensCssPath, "utf8");
  const globalsCss = fs.readFileSync(globalsCssPath, "utf8");

  assert.ok(tokensCss.includes("color-scheme: light;"), "tokens.css must set color-scheme: light");
  assert.ok(tokensCss.includes("color-scheme: dark;"), "tokens.css must set color-scheme: dark");
  assert.ok(globalsCss.includes("select option"), "globals.css must style select option with theme tokens");
  assert.ok(globalsCss.includes("::placeholder"), "globals.css must style placeholder with --text-muted");
  assert.ok(globalsCss.includes(":-webkit-autofill"), "globals.css must style :-webkit-autofill with theme tokens");
  assert.ok(globalsCss.includes('input[type="file"]::file-selector-button'), "globals.css must style file-selector-button for dark mode");
});

test("document upload validation rejects invalid UTF-8, over-100KB payloads, and disallowed filenames", () => {
  assert.equal(isAllowedDocumentFileName("policy.txt"), true);
  assert.equal(isAllowedDocumentFileName("GUIDE.MD"), true);
  assert.equal(isAllowedDocumentFileName("report.pdf"), false);

  const validBytes = new TextEncoder().encode("Return window is 30 days.");
  const decodedOk = decodeUtf8FileBytes(validBytes);
  assert.deepEqual(decodedOk, { ok: true, text: "Return window is 30 days." });

  const invalidUtf8 = new Uint8Array([0xff, 0xfe, 0x80]);
  const decodedBad = decodeUtf8FileBytes(invalidUtf8);
  assert.equal(decodedBad.ok, false);

  const tooLargeBytes = new Uint8Array(MAX_UPLOAD_CONTENT_BYTES + 1).fill(0x61);
  const decodedLarge = decodeUtf8FileBytes(tooLargeBytes);
  assert.equal(decodedLarge.ok, false);

  const multiByteOver = "é".repeat(MAX_UPLOAD_CONTENT_BYTES / 2 + 1);
  assert.equal(validateDocumentUpload("Valid Title", multiByteOver).ok, false);
  assert.equal(validateDocumentUpload("<script>", "Valid content").ok, false);
  assert.equal(validateDocumentUpload("Ref [S1]", "Valid content").ok, false);
  assert.equal(validateDocumentUpload("Valid Title", "   ").ok, false);
  assert.equal(validateDocumentUpload("  Valid Title  ", "Hello").ok, true);
});

test("document actions follow status rules and require opened content before approve", () => {
  const pendingDoc = { id: "upl_1", status: "pending", content: "Body text" };
  assert.equal(canOfferDocumentApprove(pendingDoc, {}), false);
  assert.deepEqual(getAvailableDocumentActions(pendingDoc, {}), ["reject"]);

  assert.equal(canOfferDocumentApprove({ id: "upl_1", status: "pending" }, { upl_1: true }), false);
  assert.equal(canOfferDocumentApprove(pendingDoc, { upl_1: true }), true);
  assert.deepEqual(getAvailableDocumentActions(pendingDoc, { upl_1: true }), ["approve", "reject"]);

  assert.deepEqual(
    getAvailableDocumentActions({ id: "upl_2", status: "approved", content: "Body" }, { upl_2: true }),
    ["revoke"]
  );
  assert.deepEqual(
    getAvailableDocumentActions({ id: "upl_3", status: "rejected", content: "Body" }, { upl_3: true }),
    []
  );
  assert.deepEqual(
    getAvailableDocumentActions({ id: "upl_4", status: "revoked", content: "Body" }, { upl_4: true }),
    []
  );
});
