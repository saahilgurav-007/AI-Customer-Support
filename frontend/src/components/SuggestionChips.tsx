"use client";

const SUGGESTIONS = [
  "What can you help with?",
  "Help me choose a laptop",
  "Explain a gadget term",
  "Talk to a person",
];

interface SuggestionChipsProps {
  onSelect: (text: string) => void;
  disabled?: boolean;
}

export function SuggestionChips({ onSelect, disabled }: SuggestionChipsProps) {
  return (
    <div className="flex flex-col items-center justify-center text-center px-3 py-6 gap-4">
      <div
        className="w-12 h-12 rounded-[var(--radius-full)] flex items-center justify-center"
        style={{
          backgroundColor: "var(--surface-subtle)",
          color: "var(--primary)",
        }}
        aria-hidden="true"
      >
        <svg
          width="24"
          height="24"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <circle cx="12" cy="12" r="10" />
          <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3" />
          <line x1="12" y1="17" x2="12.01" y2="17" />
        </svg>
      </div>
      <div className="max-w-sm space-y-1">
        <p className="text-base font-semibold" style={{ color: "var(--text)" }}>
          How can I help today?
        </p>
        <p className="text-sm" style={{ color: "var(--text-muted)" }}>
          Ask general tech &amp; gadget questions, or choose a topic below to get started.
        </p>
      </div>

      <div className="flex flex-wrap justify-center gap-2 w-full max-w-md">
        {SUGGESTIONS.map((prompt) => (
          <button
            key={prompt}
            type="button"
            disabled={disabled}
            onClick={() => onSelect(prompt)}
            className="min-h-[44px] px-4 py-2 rounded-[var(--radius-full)] border text-sm font-medium transition-transform hover:opacity-90 active:scale-[0.98] disabled:opacity-50 cursor-pointer"
            style={{
              backgroundColor: "var(--surface)",
              borderColor: "var(--border)",
              color: "var(--text)",
            }}
          >
            {prompt}
          </button>
        ))}
      </div>
    </div>
  );
}
