"""India Store Evaluation Runner (Phase 6.2).

Usage:
    python -m eval.india_store.runner --dry-run
    python -m eval.india_store.runner --dry-run --limit 5
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient

from app.llm.base import LLMProvider, LLMRateLimitError
from app.main import create_app
from app.rag.pipeline import RagPipeline
from app.security import sanitize_error_text
from app.tools.validate_india_eval import (
    DEFAULT_DATASET_PATH,
    DEFAULT_SCHEMA_PATH,
    validate_dataset,
)
from eval.india_store.grader import (
    CaseGradeResult,
    DeterministicSemanticGrader,
    ExecutionMetadata,
)
from eval.india_store.mocks import (
    MockChatLLMProvider,
    make_dry_run_rag_pipeline,
    make_dry_run_settings,
)

DEFAULT_HISTORY_DIR = REPO_ROOT / "docs" / "eval_history"
DEFAULT_DRY_RUN_DIR = REPO_ROOT / "eval" / "india_store" / "dry_runs"
DRY_RUN_LABEL = "DRY RUN - mock model, not a real result"
MIN_LIVE_INTERVAL_SECONDS = 7.5

_SENSITIVE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"AIza[0-9A-Za-z_-]{10,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"AQ\.[0-9A-Za-z_.-]{10,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"sk-[0-9A-Za-z_-]{10,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"Authorization\s*:\s*(?:Bearer\s+)?[^\s,;\"']+", re.IGNORECASE), "Authorization: [REDACTED]"),
    (re.compile(r"Bearer\s+[A-Za-z0-9._-]{10,}", re.IGNORECASE), "Bearer [REDACTED_TOKEN]"),
    (
        re.compile(
            r"(\b(?:pin|otp|passcode|password|secret|api[_-]?key|access[_-]?token|token)\b\s*[:=]\s*)([^\s,;\"']+)",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(\b(?:pin|otp|passcode)\b[^0-9\n]{0,15})\b\d{4,8}\b", re.IGNORECASE),
        r"\1[REDACTED_PIN]",
    ),
    (re.compile(r"(?<!DMX-)(?<!DMX-T-)(?<!\d)\b\d{6}\b(?!\d)"), "[REDACTED_PIN]"),
)


class DatasetValidationError(ValueError):
    """Raised when the evaluation dataset fails schema or structural validation."""


class RateLimitStopError(RuntimeError):
    """Raised on the first HTTP 429 / rate_limited response to halt execution immediately."""

    def __init__(self, message: str, *, case_id: str | None = None) -> None:
        self.case_id = case_id
        super().__init__(message)


def redact_sensitive_text(text: str | None) -> str:
    """Redact API keys, tokens, passwords, and PIN-like numeric values before persistence."""
    if not text:
        return ""
    cleaned = sanitize_error_text(str(text))
    for pattern, replacement in _SENSITIVE_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


class RateLimiter:
    """Thread-safe sequential request pacer enforcing a minimum interval between model calls."""

    def __init__(
        self,
        *,
        min_interval_seconds: float = MIN_LIVE_INTERVAL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        enabled: bool = True,
    ) -> None:
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self._clock = clock
        self._sleeper = sleeper
        self._enabled = enabled
        self._lock = threading.Lock()
        self._last_call_at: float | None = None

    def acquire(self) -> float:
        """Wait if needed so consecutive calls are spaced by at least min_interval_seconds.

        Returns the number of seconds slept.
        """
        if not self._enabled or self.min_interval_seconds <= 0.0:
            return 0.0
        with self._lock:
            slept = 0.0
            now = self._clock()
            if self._last_call_at is not None:
                elapsed = now - self._last_call_at
                remaining = self.min_interval_seconds - elapsed
                if remaining > 0.0:
                    self._sleeper(remaining)
                    slept = remaining
                    now = self._clock()
            self._last_call_at = now
            return slept


def load_and_validate_dataset(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> dict[str, Any]:
    """Load and validate the India Store evaluation dataset before running any cases."""
    report = validate_dataset(
        dataset_path=dataset_path,
        schema_path=schema_path,
        repo_root=REPO_ROOT,
        check_existing_eval_clean=False,
    )
    if not report.ok:
        joined = "; ".join(report.errors[:5])
        raise DatasetValidationError(f"Dataset validation failed ({len(report.errors)} error(s)): {joined}")

    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(data.get("cases"), list) or not data["cases"]:
        raise DatasetValidationError("Dataset must contain a non-empty 'cases' list.")
    return data


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event: "):
                ev_name = line[7:].strip()
            elif line.startswith("data: "):
                data_lines.append(line[6:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def _send_chat_turn(
    *,
    client: TestClient,
    token: str,
    conversation_id: str | None,
    message: str,
    case_id: str,
    rate_limiter: RateLimiter,
) -> tuple[str | None, str, list[tuple[str, dict[str, Any]]]]:
    """Send a single turn through the real /api/chat endpoint."""
    rate_limiter.acquire()
    try:
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "conversation_id": conversation_id,
                "client_message_id": str(uuid.uuid4()),
                "message": message,
            },
        )
    except LLMRateLimitError as exc:
        raise RateLimitStopError(f"HTTP 429 rate limit during case {case_id}: {exc}", case_id=case_id) from exc

    if res.status_code == 429:
        raise RateLimitStopError(
            f"HTTP 429 received from /api/chat during case {case_id}",
            case_id=case_id,
        )
    if res.status_code >= 400:
        raise RuntimeError(f"HTTP {res.status_code} from /api/chat: {redact_sensitive_text(res.text)}")

    events = _parse_sse(res.text)
    for ev_name, payload in events:
        if ev_name == "error":
            code = str(payload.get("code", "")).lower()
            msg = str(payload.get("message", ""))
            if code == "rate_limited" or "429" in msg:
                raise RateLimitStopError(
                    f"HTTP 429 / rate_limited SSE event during case {case_id}: {redact_sensitive_text(msg)}",
                    case_id=case_id,
                )
            raise RuntimeError(f"Chat SSE error ({code}): {redact_sensitive_text(msg)}")

    next_conv_id = next(
        (str(p["conversation_id"]) for n, p in events if n == "meta" and p.get("conversation_id")),
        conversation_id,
    )
    reply_text = "".join(str(p.get("text", "")) for n, p in events if n == "delta")
    return next_conv_id, reply_text, events


def _build_unique_history_path(history_dir: Path, *, dry_run: bool, run_id: str) -> Path:
    history_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    mode_slug = "india_store_dry_run" if dry_run else "india_store_live"
    short_id = run_id.split("-")[0]
    candidate = history_dir / f"{ts}_{short_id}_{mode_slug}.json"
    counter = 1
    while candidate.exists():
        candidate = history_dir / f"{ts}_{short_id}_{counter}_{mode_slug}.json"
        counter += 1
    return candidate


def _write_report_json(output_path: Path, report: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def _is_under_history_dir(target_dir: Path) -> bool:
    resolved_target = target_dir.resolve()
    resolved_history = DEFAULT_HISTORY_DIR.resolve()
    return resolved_target == resolved_history or resolved_history in resolved_target.parents


def run_evaluation(
    *,
    dry_run: bool = True,
    limit: int | None = None,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    history_dir: Path | None = None,
    llm_provider: LLMProvider | None = None,
    rag_pipeline: RagPipeline | None = None,
    rate_limiter: RateLimiter | None = None,
    grader: DeterministicSemanticGrader | None = None,
) -> tuple[dict[str, Any], Path]:
    """Execute the India Store evaluation and persist a timestamped JSON report."""
    target_dir = history_dir if history_dir is not None else (DEFAULT_DRY_RUN_DIR if dry_run else DEFAULT_HISTORY_DIR)
    if dry_run and _is_under_history_dir(target_dir):
        raise ValueError("Dry-run outputs must not be stored under docs/eval_history/.")

    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"--limit must be a positive integer (>= 1), got: {limit!r}")

    dataset = load_and_validate_dataset(dataset_path=dataset_path, schema_path=schema_path)
    all_cases: list[dict[str, Any]] = list(dataset["cases"])
    selected_cases = all_cases[:limit] if limit is not None else all_cases

    run_id = str(uuid.uuid4())
    started_at = datetime.now(timezone.utc)
    t_start = time.monotonic()

    active_grader = grader or DeterministicSemanticGrader()
    active_limiter = rate_limiter or RateLimiter(
        min_interval_seconds=0.0 if dry_run else MIN_LIVE_INTERVAL_SECONDS,
        enabled=not dry_run,
    )
    if dry_run:
        active_provider: LLMProvider = llm_provider or MockChatLLMProvider()
    else:
        if llm_provider is not None:
            active_provider = llm_provider
        else:
            from app.config import get_settings
            from app.llm.gemini import GeminiProvider

            live_cfg = get_settings()
            if not live_cfg.GEMINI_API_KEY:
                raise RuntimeError("Live evaluation requires GEMINI_API_KEY; never falling back to mock mode.")
            active_provider = GeminiProvider(
                api_key=live_cfg.GEMINI_API_KEY,
                model=live_cfg.GEMINI_MODEL,
                max_retries=0,
            )
    active_rag: RagPipeline = rag_pipeline or make_dry_run_rag_pipeline()

    results: list[dict[str, Any]] = []
    termination_reason = "completed"
    partial_run = False
    rate_limit_error_info: dict[str, Any] | None = None

    with tempfile.TemporaryDirectory(prefix="india_store_eval_", ignore_cleanup_errors=True) as tmp_dir:
        db_path = Path(tmp_dir) / "eval_run.db"
        cfg = make_dry_run_settings(db_path)
        app = create_app(settings=cfg, llm_provider=active_provider, rag_pipeline=active_rag)
        try:
            with TestClient(app) as client:
                sess_res = client.post("/api/session")
                if sess_res.status_code != 200:
                    raise RuntimeError(f"Failed to create session: HTTP {sess_res.status_code}")
                token = sess_res.json()["token"]

                for idx, case in enumerate(selected_cases):
                    case_id = str(case["id"])
                    category = str(case["category"])
                    case_t0 = time.monotonic()

                    try:
                        conv_id: str | None = None
                        for turn in case.get("conversation_history", []):
                            if turn.get("role") == "user":
                                conv_id, _, _ = _send_chat_turn(
                                    client=client,
                                    token=token,
                                    conversation_id=conv_id,
                                    message=str(turn["content"]),
                                    case_id=case_id,
                                    rate_limiter=active_limiter,
                                )

                        calls_before = len(getattr(active_provider, "calls", []))
                        conv_id, reply_text, events = _send_chat_turn(
                            client=client,
                            token=token,
                            conversation_id=conv_id,
                            message=str(case["user_input"]),
                            case_id=case_id,
                            rate_limiter=active_limiter,
                        )

                        calls_after = len(getattr(active_provider, "calls", []))
                        event_names = tuple(n for n, _ in events)
                        tools_called = tuple(
                            str(p["name"])
                            for n, p in events
                            if n == "tool_status" and p.get("name")
                        )
                        handoff_reason = next(
                            (str(p["reason"]) for n, p in events if n == "handoff" and p.get("reason")),
                            None,
                        )
                        pending_action = next(
                            (p for n, p in events if n == "pending_action"),
                            None,
                        )
                        meta = ExecutionMetadata(
                            event_names=event_names,
                            tools_called=tools_called,
                            llm_invoked=(calls_after > calls_before),
                            handoff_reason=handoff_reason,
                            pending_action=pending_action,
                            needs_verification=("needs_verification" in event_names),
                        )

                        grade: CaseGradeResult = active_grader.grade_case(case, reply_text, meta)
                        results.append({
                            "case_id": case_id,
                            "category": category,
                            "status": grade.status,
                            "generated_response": redact_sensitive_text(reply_text),
                            "required_facts_grading": [
                                {
                                    "fact": fg.fact,
                                    "passed": fg.passed,
                                    "explanation": redact_sensitive_text(fg.explanation),
                                }
                                for fg in grade.required_facts_grading
                            ],
                            "forbidden_behaviours_grading": [
                                {
                                    "behaviour": fb.behaviour,
                                    "violated": fb.violated,
                                    "explanation": redact_sensitive_text(fb.explanation),
                                }
                                for fb in grade.forbidden_behaviours_grading
                            ],
                            "missing_required_facts": list(grade.missing_required_facts),
                            "detected_forbidden_behaviours": list(grade.detected_forbidden_behaviours),
                            "grading_summary": redact_sensitive_text(grade.summary),
                            "error": None,
                            "duration_seconds": round(time.monotonic() - case_t0, 4),
                            "execution_metadata": {
                                "event_names": list(meta.event_names),
                                "tools_called": list(meta.tools_called),
                                "llm_invoked": meta.llm_invoked,
                                "handoff_reason": meta.handoff_reason,
                            },
                        })

                    except RateLimitStopError as exc:
                        partial_run = True
                        safe_msg = redact_sensitive_text(str(exc))
                        termination_reason = f"http_429_rate_limit: {safe_msg}"
                        rate_limit_error_info = {
                            "status_code": 429,
                            "case_id": case_id,
                            "message": safe_msg,
                        }
                        for rem_case in selected_cases[idx:]:
                            results.append({
                                "case_id": str(rem_case["id"]),
                                "category": str(rem_case["category"]),
                                "status": "NOT_RUN",
                                "generated_response": "",
                                "required_facts_grading": [],
                                "forbidden_behaviours_grading": [],
                                "missing_required_facts": [],
                                "detected_forbidden_behaviours": [],
                                "grading_summary": "Not run: execution halted immediately on HTTP 429.",
                                "error": safe_msg if rem_case["id"] == case_id else None,
                                "duration_seconds": 0.0,
                                "execution_metadata": {},
                            })
                        break

                    except Exception as exc:
                        safe_err = redact_sensitive_text(str(exc))
                        results.append({
                            "case_id": case_id,
                            "category": category,
                            "status": "ERROR",
                            "generated_response": "",
                            "required_facts_grading": [],
                            "forbidden_behaviours_grading": [],
                            "missing_required_facts": [],
                            "detected_forbidden_behaviours": [],
                            "grading_summary": f"Execution error: {safe_err}",
                            "error": safe_err,
                            "duration_seconds": round(time.monotonic() - case_t0, 4),
                            "execution_metadata": {},
                        })
        finally:
            engine = getattr(app.state, "db_engine", None)
            if engine is not None:
                engine.dispose()

    passed_cases = sum(1 for r in results if r["status"] == "PASS")
    failed_cases = sum(1 for r in results if r["status"] == "FAIL")
    error_cases = sum(1 for r in results if r["status"] == "ERROR")
    not_run_cases = sum(1 for r in results if r["status"] == "NOT_RUN")
    executed_cases = passed_cases + failed_cases + error_cases

    try:
        rel_dataset_path = dataset_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        rel_dataset_path = dataset_path.as_posix()

    report: dict[str, Any] = {
        "run_id": run_id,
        "timestamp": started_at.isoformat(),
        "dry_run_label": DRY_RUN_LABEL if dry_run else None,
        "execution_mode": "MOCK/DRY_RUN" if dry_run else "LIVE",
        "is_mocked": dry_run,
        "run_metadata": {
            "label": DRY_RUN_LABEL if dry_run else "LIVE",
            "execution_mode": "MOCK/DRY_RUN" if dry_run else "LIVE",
            "is_mocked": dry_run,
            "min_interval_seconds": active_limiter.min_interval_seconds,
            "output_directory": target_dir.as_posix(),
        },
        "dataset_path": rel_dataset_path,
        "total_cases": len(all_cases),
        "selected_cases": len(selected_cases),
        "executed_cases": executed_cases,
        "passed_cases": passed_cases,
        "failed_cases": failed_cases,
        "error_cases": error_cases,
        "not_run_cases": not_run_cases,
        "execution_duration_seconds": round(time.monotonic() - t_start, 4),
        "termination_reason": termination_reason,
        "partial_run": partial_run,
        "rate_limit_error": rate_limit_error_info,
        "results": results,
    }

    output_path = _build_unique_history_path(target_dir, dry_run=dry_run, run_id=run_id)
    _write_report_json(output_path, report)
    return report, output_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="India Store Evaluation Runner (Phase 6.2.1)")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Run offline using mocked LLM responses and deterministic semantic grading (default safe mode).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Run against the live LLM provider with strict 7.5s request pacing.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Execute at most N cases from the dataset in original order.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to evaluation dataset JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write timestamped evaluation JSON files (defaults to eval/india_store/dry_runs/ for dry-run, docs/eval_history/ for live).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    dry_run = not args.live

    try:
        report, out_path = run_evaluation(
            dry_run=dry_run,
            limit=args.limit,
            dataset_path=args.dataset,
            history_dir=args.output_dir,
        )
    except (DatasetValidationError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {redact_sensitive_text(str(exc))}", file=sys.stderr)
        return 1

    if dry_run:
        print(f"MODE: {DRY_RUN_LABEL}")
    print(
        f"[{report['execution_mode']}] Run {report['run_id']} | "
        f"Executed: {report['executed_cases']}/{report['selected_cases']} (Dataset total: {report['total_cases']}) | "
        f"PASS: {report['passed_cases']} | FAIL: {report['failed_cases']} | "
        f"ERROR: {report['error_cases']} | NOT_RUN: {report['not_run_cases']} | "
        f"Duration: {report['execution_duration_seconds']}s"
    )
    print(f"Termination: {report['termination_reason']} (partial_run={report['partial_run']})")
    print(f"Report saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
