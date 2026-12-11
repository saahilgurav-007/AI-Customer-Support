"use client";

import { FormEvent, useEffect, useRef, useState } from "react";

interface VerificationFormProps {
  initialOrderId: string;
  submitting: boolean;
  error: string | null;
  retryAfter: number | null;
  onSubmit: (orderId: string, pin: string) => void;
  onCancel: () => void;
}

export function VerificationForm({
  initialOrderId,
  submitting,
  error,
  retryAfter,
  onSubmit,
  onCancel,
}: VerificationFormProps) {
  const [orderId, setOrderId] = useState(initialOrderId);
  const [pin, setPin] = useState("");
  const [localError, setLocalError] = useState<string | null>(null);
  const orderIdInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    setOrderId(initialOrderId);
    setPin("");
    setLocalError(null);
  }, [initialOrderId]);

  useEffect(() => {
    orderIdInputRef.current?.focus();
  }, []);

  const activeError = localError || error;
  const isLockedOut = retryAfter !== null && retryAfter > 0;

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (submitting) return;
    const trimmedOrderId = orderId.trim();
    const currentPin = pin;
    setPin("");

    if (!trimmedOrderId || !currentPin.trim()) {
      setLocalError("Please enter both your Order ID and 6-digit PIN.");
      return;
    }

    setLocalError(null);
    onSubmit(trimmedOrderId, currentPin);
  };

  return (
    <section
      aria-label="Order verification"
      className="w-full max-w-full rounded-[var(--radius-md)] border p-3 space-y-3 animate-msg-enter"
      style={{
        backgroundColor: "var(--surface)",
        borderColor: "var(--border)",
        color: "var(--text)",
      }}
    >
      <div className="space-y-1">
        <h2 className="text-sm font-semibold" style={{ color: "var(--text)" }}>
          Verify your order
        </h2>
        <p className="text-xs break-words" style={{ color: "var(--text-muted)" }}>
          Enter your Order ID and 6-digit order PIN to check order status. Your PIN is never added to chat history.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="space-y-3" noValidate>
        <div className="space-y-1">
          <label
            htmlFor="verify-order-id"
            className="block text-xs font-medium"
            style={{ color: "var(--text)" }}
          >
            Order ID
          </label>
          <input
            ref={orderIdInputRef}
            id="verify-order-id"
            name="order_id"
            type="text"
            autoComplete="off"
            value={orderId}
            onChange={(e) => setOrderId(e.target.value)}
            disabled={submitting}
            placeholder="DMX-100001"
            aria-describedby={activeError ? "verify-form-error" : undefined}
            aria-invalid={activeError ? true : undefined}
            className="w-full min-h-[44px] min-w-0 px-3 py-2 rounded-[var(--radius-sm)] border text-sm"
            style={{
              backgroundColor: "var(--background)",
              borderColor: "var(--border)",
              color: "var(--text)",
            }}
          />
        </div>

        <div className="space-y-1">
          <label
            htmlFor="verify-order-pin"
            className="block text-xs font-medium"
            style={{ color: "var(--text)" }}
          >
            Order PIN
          </label>
          <input
            id="verify-order-pin"
            name="order_pin"
            type="password"
            inputMode="numeric"
            autoComplete="off"
            maxLength={16}
            value={pin}
            onChange={(e) => setPin(e.target.value)}
            disabled={submitting}
            placeholder="6-digit PIN"
            aria-describedby={activeError ? "verify-form-error" : undefined}
            aria-invalid={activeError ? true : undefined}
            className="w-full min-h-[44px] min-w-0 px-3 py-2 rounded-[var(--radius-sm)] border text-sm"
            style={{
              backgroundColor: "var(--background)",
              borderColor: "var(--border)",
              color: "var(--text)",
            }}
          />
        </div>

        {activeError && (
          <p
            id="verify-form-error"
            role={isLockedOut ? "status" : "alert"}
            aria-live="polite"
            className="rounded-[var(--radius-sm)] px-3 py-2 text-xs break-words border"
            style={
              isLockedOut
                ? {
                    backgroundColor: "var(--surface-subtle)",
                    borderColor: "var(--border)",
                    color: "var(--text)",
                  }
                : {
                    backgroundColor: "var(--error-bg)",
                    borderColor: "var(--border)",
                    color: "var(--error-text)",
                  }
            }
          >
            {activeError}
          </p>
        )}

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="submit"
            disabled={submitting}
            className="min-h-[44px] px-4 py-2 rounded-[var(--radius-sm)] text-sm font-medium transition-opacity hover:opacity-90 disabled:opacity-50 cursor-pointer"
            style={{
              backgroundColor: "var(--primary)",
              color: "var(--on-primary)",
            }}
          >
            {submitting ? "Verifying..." : "Verify order"}
          </button>
          <button
            type="button"
            disabled={submitting}
            onClick={() => {
              setPin("");
              onCancel();
            }}
            className="min-h-[44px] px-4 py-2 rounded-[var(--radius-sm)] border text-sm font-medium transition-opacity hover:opacity-90 disabled:opacity-50 cursor-pointer"
            style={{
              backgroundColor: "var(--surface)",
              borderColor: "var(--border)",
              color: "var(--text)",
            }}
          >
            Cancel
          </button>
        </div>
      </form>
    </section>
  );
}
