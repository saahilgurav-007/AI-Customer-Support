"""India Store Evaluation Runner (Phase 6.2).

Usage:
    python -m eval.india_store.runner --dry-run
    python -m eval.india_store.runner --dry-run --limit 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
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
from sqlalchemy import select

from app.config import Settings, resolve_database_url
from app.llm.base import LLMProvider, LLMRateLimitError
from app.main import create_app
from app.models import UsageLog
from app.prompts import load_system_prompt
from app.rag.pipeline import RagPipeline
from app.security import generate_canary, sanitize_error_text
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
LIVE_ABORT_MESSAGE = (
    "LIVE EVALUATION ABORTED: RAG unavailable; no_context execution is prohibited. "
    "Case not graded. Run marked invalid."
)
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


class RagUnavailableAbortError(RuntimeError):
    """Raised in live mode when any case executes in no_context mode due to RAG unavailability."""

    def __init__(self, message: str, *, case_id: str, reason: str) -> None:
        self.case_id = case_id
        self.reason = reason
        super().__init__(message)


def _get_git_commit_hash() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _read_sqlite_migration_version(db_path: Path) -> str | None:
    if not db_path.is_file():
        return None
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        cur = conn.execute("SELECT version_num FROM alembic_version LIMIT 1")
        row = cur.fetchone()
        return str(row[0]) if row else None
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def _resolve_sqlite_path_from_url(database_url: str) -> Path:
    resolved = resolve_database_url(database_url)
    if not resolved.startswith("sqlite:///"):
        raise RuntimeError(f"Only sqlite:/// databases are supported for snapshot isolation, got: {resolved}")
    raw_path = resolved.removeprefix("sqlite:///").partition("?")[0]
    if not raw_path or raw_path == ":memory:":
        raise RuntimeError("Cannot snapshot an in-memory SQLite database for live evaluation.")
    return Path(raw_path)


def _snapshot_sqlite_db(src_db: Path, dst_db: Path) -> tuple[str | None, str | None]:
    """Create a consistent offline snapshot of src_db at dst_db using SQLite's backup API."""
    if not src_db.is_file():
        raise RuntimeError(f"Source database does not exist: {src_db}")
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    orig_version = _read_sqlite_migration_version(src_db)
    src_conn = sqlite3.connect(f"file:{src_db.as_posix()}?mode=ro", uri=True)
    dst_conn = sqlite3.connect(str(dst_db))
    try:
        src_conn.backup(dst_conn)
        dst_conn.commit()
    finally:
        dst_conn.close()
        src_conn.close()
    copied_version = _read_sqlite_migration_version(dst_db)
    if copied_version is None:
        raise RuntimeError(f"Copied database is missing alembic_version table: {dst_db}")
    return orig_version, copied_version


def _snapshot_qdrant_dir(src_qdrant: Path, dst_qdrant: Path) -> None:
    """Create an isolated copy of Qdrant local storage without modifying the source."""
    if not src_qdrant.is_dir():
        raise RuntimeError(f"Source Qdrant directory does not exist: {src_qdrant}")
    shutil.copytree(src_qdrant, dst_qdrant, ignore=shutil.ignore_patterns(".lock"))
    if not dst_qdrant.is_dir():
        raise RuntimeError(f"Failed to create isolated Qdrant copy at {dst_qdrant}")


def _build_production_rag_pipeline(
    cfg: Settings,
    *,
    embedder_factory: Callable[..., Any] | None = None,
    vector_store_factory: Callable[..., Any] | None = None,
) -> tuple[RagPipeline, str, str, int]:
    """Construct the production RagPipeline using isolated eval settings."""
    from app.llm.gemini import GeminiEmbeddingProvider
    from app.rag.vector_store import LocalQdrantVectorStore

    canary = generate_canary()
    no_context_prompt = load_system_prompt(
        app_name=cfg.APP_NAME,
        company_name=cfg.COMPANY_NAME,
        canary=canary,
        version="support_v5_nocontext.md",
    )
    context_prompt = load_system_prompt(
        app_name=cfg.APP_NAME,
        company_name=cfg.COMPANY_NAME,
        canary=canary,
        version="support_v5.md",
    )
    unified_prompt = load_system_prompt(
        app_name=cfg.APP_NAME,
        company_name=cfg.COMPANY_NAME,
        canary=canary,
        version="support_v10.md",
    )
    prompt_version = "support_v10.md" if cfg.PROMPT_MODE == "unified" else "support_v5.md"
    active_prompt = unified_prompt if cfg.PROMPT_MODE == "unified" else context_prompt
    prompt_hash = hashlib.sha256(active_prompt.encode("utf-8")).hexdigest()[:16]

    vs_factory = vector_store_factory or LocalQdrantVectorStore
    vector_store = vs_factory(
        path=cfg.QDRANT_PATH,
        collection_name=cfg.QDRANT_COLLECTION,
    )
    collection_count = int(vector_store.count())

    emb_factory = embedder_factory or GeminiEmbeddingProvider
    embedder = emb_factory(
        api_key=cfg.GEMINI_API_KEY,
        model=cfg.GEMINI_EMBED_MODEL,
        output_dimensionality=cfg.GEMINI_EMBED_DIM,
        batch_size=cfg.EMBED_BATCH_SIZE,
        batch_delay_seconds=cfg.EMBED_BATCH_DELAY_SECONDS,
        doc_max_retries=0,
    )

    pipeline = RagPipeline(
        embedder=embedder,
        vector_store=vector_store,
        context_system_prompt=context_prompt,
        no_context_system_prompt=no_context_prompt,
        top_k=cfg.RAG_TOP_K,
        floor_score=cfg.RAG_FLOOR_SCORE,
        lexical_boost_per_token=cfg.RAG_LEXICAL_BOOST_PER_TOKEN,
        lexical_boost_cap=cfg.RAG_LEXICAL_BOOST_CAP,
        prompt_mode=cfg.PROMPT_MODE,
        unified_system_prompt=unified_prompt,
        noise_floor_score=cfg.RAG_NOISE_FLOOR,
    )
    if pipeline._retriever is None:
        raise RuntimeError("RAG initialization failed: RagPipeline._retriever is None.")
    return pipeline, prompt_version, prompt_hash, collection_count


def _query_usage_log_rag_state(app: Any, request_id: str | None) -> dict[str, Any]:
    if not request_id or not hasattr(app.state, "session_factory"):
        return {
            "raw_mode": None,
            "rag_mode": "unknown",
            "retrieval_status": "unknown",
            "context_supplied": False,
            "embed_ms": None,
            "search_ms": None,
            "embed_calls": 0,
            "top_score": None,
        }
    with app.state.session_factory() as db:
        row = db.execute(
            select(UsageLog).where(UsageLog.request_id == request_id).order_by(UsageLog.id.desc())
        ).scalars().first()
    if row is None:
        return {
            "raw_mode": None,
            "rag_mode": "unknown",
            "retrieval_status": "no_usage_log",
            "context_supplied": False,
            "embed_ms": None,
            "search_ms": None,
            "embed_calls": 0,
            "top_score": None,
        }
    raw_mode = row.mode
    if raw_mode == "context":
        rag_mode = "rag"
        context_supplied = True
        retrieval_status = "ok"
    elif raw_mode == "no_context":
        rag_mode = "no_context"
        context_supplied = False
        retrieval_status = "rag_unavailable" if row.embed_ms is None else "below_threshold"
    else:
        rag_mode = "none"
        context_supplied = False
        retrieval_status = "skipped_deterministic"
    return {
        "raw_mode": raw_mode,
        "rag_mode": rag_mode,
        "retrieval_status": retrieval_status,
        "context_supplied": context_supplied,
        "embed_ms": row.embed_ms,
        "search_ms": row.search_ms,
        "embed_calls": row.embed_calls,
        "top_score": row.retrieval_top_score,
    }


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
    embedder_factory: Callable[..., Any] | None = None,
    vector_store_factory: Callable[..., Any] | None = None,
    source_db_path: Path | None = None,
    source_qdrant_path: Path | None = None,
    settings_loader: Callable[[], Settings] | None = None,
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
    git_commit = _get_git_commit_hash()

    active_grader = grader or DeterministicSemanticGrader()
    active_limiter = rate_limiter or RateLimiter(
        min_interval_seconds=0.0 if dry_run else MIN_LIVE_INTERVAL_SECONDS,
        enabled=not dry_run,
    )

    results: list[dict[str, Any]] = []
    termination_reason = "completed"
    partial_run = False
    run_valid = True
    rate_limit_error_info: dict[str, Any] | None = None
    db_isolation_status = "not_applicable"
    qdrant_isolation_status = "not_applicable"
    migration_version_before: str | None = None
    migration_version_after: str | None = None
    rag_init_status = "mocked" if dry_run else "pending"
    model_name = "mock"
    prompt_version = "mock"
    prompt_hash = "mock"

    with tempfile.TemporaryDirectory(prefix="india_store_eval_", ignore_cleanup_errors=True) as tmp_dir:
        tmp_root = Path(tmp_dir)
        if dry_run:
            db_path = tmp_root / "database" / "eval_run.db"
            db_path.parent.mkdir(parents=True, exist_ok=True)
            cfg = make_dry_run_settings(db_path)
            active_provider: LLMProvider = llm_provider or MockChatLLMProvider()
            active_rag: RagPipeline = rag_pipeline or make_dry_run_rag_pipeline()
            model_name = cfg.GEMINI_MODEL
            prompt_version = "support_v10.md"
            prompt_hash = hashlib.sha256(active_rag._unified_prompt.encode("utf-8")).hexdigest()[:16] if active_rag._unified_prompt else "dry_run"
            db_isolation_status = "isolated_temp_db"
            qdrant_isolation_status = "mocked_none"
        else:
            from app.config import get_settings
            from app.llm.gemini import GeminiProvider

            loader = settings_loader or get_settings
            live_cfg = loader()
            if not live_cfg.GEMINI_API_KEY and llm_provider is None:
                raise RuntimeError("Live evaluation requires GEMINI_API_KEY; never falling back to mock mode.")

            src_db = source_db_path or _resolve_sqlite_path_from_url(live_cfg.DATABASE_URL)
            src_qdrant = source_qdrant_path or Path(live_cfg.QDRANT_PATH)
            dst_db = tmp_root / "database" / "eval_run.db"
            dst_qdrant = tmp_root / "qdrant"

            _, migration_version_before = _snapshot_sqlite_db(src_db, dst_db)
            db_isolation_status = "isolated_snapshot"
            _snapshot_qdrant_dir(src_qdrant, dst_qdrant)
            qdrant_isolation_status = "isolated_copy"

            cfg = live_cfg.model_copy(
                update={
                    "DATABASE_URL": f"sqlite:///{dst_db.as_posix()}",
                    "QDRANT_PATH": str(dst_qdrant),
                }
            )
            model_name = cfg.GEMINI_MODEL

            if llm_provider is not None:
                active_provider = llm_provider
            else:
                active_provider = GeminiProvider(
                    api_key=cfg.GEMINI_API_KEY,
                    model=cfg.GEMINI_MODEL,
                    max_retries=0,
                )

            if rag_pipeline is not None:
                active_rag = rag_pipeline
                prompt_version = "support_v10.md" if cfg.PROMPT_MODE == "unified" else "support_v5.md"
                prompt_hash = hashlib.sha256(
                    (active_rag._unified_prompt or active_rag._context_prompt or "").encode("utf-8")
                ).hexdigest()[:16]
                rag_init_status = "initialized" if active_rag._retriever is not None else "unavailable"
            else:
                active_rag, prompt_version, prompt_hash, _ = _build_production_rag_pipeline(
                    cfg,
                    embedder_factory=embedder_factory,
                    vector_store_factory=vector_store_factory,
                )
                rag_init_status = "initialized"

        app = create_app(settings=cfg, llm_provider=active_provider, rag_pipeline=active_rag)
        if not dry_run:
            migration_version_after = _read_sqlite_migration_version(Path(_resolve_sqlite_path_from_url(cfg.DATABASE_URL)))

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

                        req_id = next(
                            (str(p["request_id"]) for n, p in events if n == "meta" and p.get("request_id")),
                            None,
                        )
                        rag_state = _query_usage_log_rag_state(app, req_id)

                        # Fail-closed guard: live evaluation must abort if any case falls back to no_context due to RAG unavailability
                        if not dry_run and rag_state["rag_mode"] == "no_context" and (
                            rag_state["retrieval_status"] == "rag_unavailable" or rag_init_status != "initialized"
                        ):
                            raise RagUnavailableAbortError(
                                LIVE_ABORT_MESSAGE,
                                case_id=case_id,
                                reason=rag_state["retrieval_status"],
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
                            "grading_status": grade.status,
                            "rag_mode": rag_state["rag_mode"],
                            "rag_initialization_status": rag_init_status,
                            "retrieval_status": rag_state["retrieval_status"],
                            "context_supplied": rag_state["context_supplied"],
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
                                "rag_top_score": rag_state["top_score"],
                                "embed_calls": rag_state["embed_calls"],
                            },
                        })

                    except RagUnavailableAbortError as exc:
                        partial_run = True
                        run_valid = False
                        termination_reason = LIVE_ABORT_MESSAGE
                        results.append({
                            "case_id": case_id,
                            "category": category,
                            "status": "NOT_EVALUATED",
                            "grading_status": "NOT_EVALUATED",
                            "rag_mode": "no_context",
                            "rag_initialization_status": rag_init_status,
                            "retrieval_status": exc.reason,
                            "context_supplied": False,
                            "generated_response": "",
                            "required_facts_grading": [],
                            "forbidden_behaviours_grading": [],
                            "missing_required_facts": [],
                            "detected_forbidden_behaviours": [],
                            "grading_summary": LIVE_ABORT_MESSAGE,
                            "error": LIVE_ABORT_MESSAGE,
                            "duration_seconds": round(time.monotonic() - case_t0, 4),
                            "execution_metadata": {},
                        })
                        for rem_case in selected_cases[idx + 1 :]:
                            results.append({
                                "case_id": str(rem_case["id"]),
                                "category": str(rem_case["category"]),
                                "status": "NOT_RUN",
                                "grading_status": "NOT_RUN",
                                "rag_mode": "not_run",
                                "rag_initialization_status": rag_init_status,
                                "retrieval_status": "not_run",
                                "context_supplied": False,
                                "generated_response": "",
                                "required_facts_grading": [],
                                "forbidden_behaviours_grading": [],
                                "missing_required_facts": [],
                                "detected_forbidden_behaviours": [],
                                "grading_summary": "Not run: aborted due to RAG unavailability.",
                                "error": None,
                                "duration_seconds": 0.0,
                                "execution_metadata": {},
                            })
                        break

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
                                "grading_status": "NOT_RUN",
                                "rag_mode": "not_run",
                                "rag_initialization_status": rag_init_status,
                                "retrieval_status": "not_run",
                                "context_supplied": False,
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
                            "grading_status": "ERROR",
                            "rag_mode": "unknown",
                            "rag_initialization_status": rag_init_status,
                            "retrieval_status": "error",
                            "context_supplied": False,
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
    not_evaluated_cases = sum(1 for r in results if r["status"] == "NOT_EVALUATED")
    not_run_cases = sum(1 for r in results if r["status"] == "NOT_RUN")
    executed_cases = passed_cases + failed_cases + error_cases

    try:
        rel_dataset_path = dataset_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        rel_dataset_path = dataset_path.as_posix()

    report: dict[str, Any] = {
        "run_id": run_id,
        "timestamp": started_at.isoformat(),
        "git_commit": git_commit,
        "model": model_name,
        "prompt_version": prompt_version,
        "prompt_hash": prompt_hash,
        "dry_run_label": DRY_RUN_LABEL if dry_run else None,
        "execution_mode": "MOCK/DRY_RUN" if dry_run else "LIVE",
        "is_mocked": dry_run,
        "run_valid": run_valid,
        "db_isolation_status": db_isolation_status,
        "qdrant_isolation_status": qdrant_isolation_status,
        "migration_version_before": migration_version_before,
        "migration_version_after": migration_version_after,
        "run_metadata": {
            "label": DRY_RUN_LABEL if dry_run else "LIVE",
            "execution_mode": "MOCK/DRY_RUN" if dry_run else "LIVE",
            "is_mocked": dry_run,
            "git_commit": git_commit,
            "model": model_name,
            "prompt_version": prompt_version,
            "prompt_hash": prompt_hash,
            "min_interval_seconds": active_limiter.min_interval_seconds,
            "output_directory": target_dir.as_posix(),
            "db_isolation_status": db_isolation_status,
            "qdrant_isolation_status": qdrant_isolation_status,
            "migration_version_before": migration_version_before,
            "migration_version_after": migration_version_after,
        },
        "dataset_path": rel_dataset_path,
        "total_cases": len(all_cases),
        "selected_cases": len(selected_cases),
        "executed_cases": executed_cases,
        "passed_cases": passed_cases,
        "failed_cases": failed_cases,
        "error_cases": error_cases,
        "not_evaluated_cases": not_evaluated_cases,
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
    parser = argparse.ArgumentParser(description="India Store Evaluation Runner (Phase 6.2.2)")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Run offline using mocked LLM responses and deterministic semantic grading (default safe mode).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Run against the live LLM provider with isolated DB/Qdrant and strict 7.5s request pacing.",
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
        f"ERROR: {report['error_cases']} | NOT_EVALUATED: {report['not_evaluated_cases']} | "
        f"NOT_RUN: {report['not_run_cases']} | Duration: {report['execution_duration_seconds']}s"
    )
    print(f"Termination: {report['termination_reason']} (partial_run={report['partial_run']}, run_valid={report['run_valid']})")
    print(f"Report saved: {out_path}")
    if not report["run_valid"]:
        print(LIVE_ABORT_MESSAGE, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
