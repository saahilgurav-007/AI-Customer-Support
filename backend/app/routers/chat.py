"""Chat streaming endpoint with auth, rate limiting, idempotency, PII redaction, and output guard."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select

from app.auth import require_active_session
from app.handoff import DEFAULT_SAFETY_GUIDANCE, evaluate_handoff
from app.latency import LatencyTracker, reset_latency_tracker, set_latency_tracker
from app.llm.base import (
    ChatMessage,
    LLMAuthError,
    LLMRateLimitError,
    LLMSafetyBlockedError,
    LLMTimeoutOrNetworkError,
    ToolCallRequest,
    ToolCallResult,
    UsageInfo,
)
from app.logging_config import request_id_var
from app.models import (
    Conversation,
    Message,
    OrderVerification,
    PendingAction,
    SessionRecord,
    Ticket,
    UsageLog,
)
from app.outcomes import classify_outcome
from app.rag.pipeline import PipelineResult, RagPipeline, validate_citations
from app.security import (
    SAFE_FALSE_TICKET_MESSAGE,
    InternalMarkupSanitizer,
    OutputGuard,
    TicketClaimGuard,
    detect_injection,
    extract_ticket_ids,
    redact_pii,
    sanitize_error_text,
    strip_internal_markup,
    wrap_user_message,
)
from app.store_tools import (
    MAX_TOOL_ROUNDS,
    create_pending_ticket_action,
    execute_tool_call,
    get_tool_specs,
    should_attach_tools,
)
from app.traffic import LimiterTicket, LimiterWaitExceeded

logger = logging.getLogger(__name__)
router = APIRouter()


class ChatRequest(BaseModel):
    conversation_id: str | None = Field(default=None, max_length=64)
    client_message_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=1000)

    @field_validator("message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Message cannot be empty.")
        if len(stripped) > 1000:
            raise ValueError("Message cannot exceed 1000 characters.")
        return stripped

    @field_validator("client_message_id")
    @classmethod
    def validate_client_message_id(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("client_message_id cannot be empty.")
        return stripped


def _sse_event(event: str, data: dict[str, object]) -> str:
    if event == "error" and isinstance(data.get("message"), str):
        data = {**data, "message": sanitize_error_text(str(data["message"]))}
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _estimate_tokens_for_trimming(text: str) -> int:
    return max(1, len(text) // 4)


def _rate_limit_response(detail: str, retry_after: int) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={"detail": detail, "retry_after": retry_after},
        headers={"Retry-After": str(retry_after)},
    )


def _collect_allowed_ticket_ids(
    db, *, session_id: str, current_user_message: str
) -> set[str]:
    """Collect DMX-T-###### IDs issued/returned in this session or typed by the user."""
    allowed = extract_ticket_ids(current_user_message)

    session_tickets = db.execute(
        select(Ticket.ticket_id).where(Ticket.session_id == session_id)
    ).scalars().all()
    allowed.update(tid.upper() for tid in session_tickets if tid)

    used_actions = db.execute(
        select(PendingAction).where(
            PendingAction.session_id == session_id,
            PendingAction.action == "create_support_ticket",
            PendingAction.used_at.is_not(None),
        )
    ).scalars().all()
    for pa in used_actions:
        try:
            payload = json.loads(pa.payload_json)
        except ValueError:
            continue
        order_id = payload.get("order_id")
        if not order_id:
            continue
        category = str(payload.get("category", "other"))
        dup_tickets = db.execute(
            select(Ticket.ticket_id).where(
                Ticket.order_id == str(order_id),
                Ticket.category == category,
            )
        ).scalars().all()
        allowed.update(tid.upper() for tid in dup_tickets if tid)

    user_msgs = db.execute(
        select(Message.content)
        .join(Conversation, Message.conversation_id == Conversation.id)
        .where(
            Conversation.session_id == session_id,
            Message.role == "user",
        )
    ).scalars().all()
    for text in user_msgs:
        if text:
            allowed.update(extract_ticket_ids(text))

    return allowed


def _extract_safety_guidance_from_rag(rag_result: PipelineResult | None) -> str:
    """Extract documented safety guidance line with [S#] citation from retrieved context, or default."""
    if rag_result is None or rag_result.mode != "context" or not rag_result.context_block:
        return DEFAULT_SAFETY_GUIDANCE
    import re as _re

    best_score = -1
    best_match: tuple[int, str] | None = None
    for m in _re.finditer(r'<source id="S(\d+)"([^>]*)>\n(.*?)\n</source>', rag_result.context_block, _re.DOTALL):
        src_n = int(m.group(1))
        attrs = m.group(2)
        body = m.group(3).replace("&lt;", "<").replace("&gt;", ">")
        for line in body.splitlines():
            clean = line.strip(" -*\t")
            if not clean:
                continue
            score = 0
            if "power it off" in clean.lower() or "thermal shutdown" in clean.lower() or "stop using" in attrs.lower():
                score += 3
            if _re.search(r"(?:battery swelling|burning plastic|unplug all cables)", clean, _re.I):
                score += 2
            elif _re.search(r"(?:unplug|burning|smoke|shock)", clean, _re.I):
                score += 1
            if score > best_score and score > 0:
                best_score = score
                best_match = (src_n, clean)
    if best_match is not None:
        return f"{best_match[1]} [S{best_match[0]}]"
    return DEFAULT_SAFETY_GUIDANCE


@router.post("/api/chat")
async def chat(request: Request, body: ChatRequest):
    tracker = LatencyTracker()
    tracker_token = set_latency_tracker(tracker)
    delegated_to_stream = False
    early_status = "success"
    early_error_cat: str | None = None
    try:
        response, delegated_to_stream, early_status, early_error_cat = await _chat_impl(
            request, body, tracker
        )
        return response
    except HTTPException as exc:
        early_status = "failure"
        early_error_cat = "auth_error" if exc.status_code == 401 else "http_error"
        raise
    except Exception:
        early_status = "failure"
        early_error_cat = "internal_error"
        raise
    finally:
        reset_latency_tracker(tracker_token)
        if not delegated_to_stream:
            tracker.flush(status=early_status, error_category=early_error_cat)


async def _chat_impl(request: Request, body: ChatRequest, tracker: LatencyTracker):
    settings = request.app.state.settings
    session_factory = request.app.state.session_factory
    traffic = request.app.state.traffic
    provider = request.app.state.llm_provider
    system_prompt = request.app.state.system_prompt
    canary = request.app.state.canary
    req_id = request_id_var.get("-")

    # 1. Verify session token
    session_id, session_tokens_used = require_active_session(request)
    client_ip = request.client.host if request.client else "unknown"

    # 2. Rate limits (per session & per IP)
    allowed_sess, retry_sess = traffic.session_limiter.allow(session_id)
    if not allowed_sess:
        with session_factory() as db:
            db.add(
                UsageLog(
                    request_id=req_id,
                    session_id=session_id,
                    status="rate_limited",
                    flagged=False,
                    outcome="error",
                )
            )
            db.commit()
        return (
            _rate_limit_response(
                "You are sending messages too quickly. Please wait a moment and try again.",
                retry_sess,
            ),
            False,
            "failure",
            "rate_limit",
        )

    allowed_ip, retry_ip = traffic.ip_limiter.allow(client_ip)
    if not allowed_ip:
        with session_factory() as db:
            db.add(
                UsageLog(
                    request_id=req_id,
                    session_id=session_id,
                    status="rate_limited",
                    flagged=False,
                    outcome="error",
                )
            )
            db.commit()
        return (
            _rate_limit_response(
                "Too many requests from your network. Please wait a moment and try again.",
                retry_ip,
            ),
            False,
            "failure",
            "rate_limit",
        )

    # 3. Idempotency check (duplicate client_message_id returns stored result)
    with session_factory() as db:
        existing_user_msg = db.execute(
            select(Message)
            .join(Conversation, Message.conversation_id == Conversation.id)
            .where(
                Conversation.session_id == session_id,
                Message.client_message_id == body.client_message_id,
                Message.role == "user",
            )
        ).scalar_one_or_none()

        if existing_user_msg is not None:
            assistant_reply = db.execute(
                select(Message).where(
                    Message.conversation_id == existing_user_msg.conversation_id,
                    Message.client_message_id == f"{body.client_message_id}:assistant",
                    Message.role == "assistant",
                )
            ).scalar_one_or_none()

            conv_id = existing_user_msg.conversation_id

            async def replay_stream() -> AsyncIterator[str]:
                stream_token = set_latency_tracker(tracker)
                replay_err: str | None = None
                try:
                    yield _sse_event(
                        "meta",
                        {"conversation_id": conv_id, "request_id": req_id, "cached": True},
                    )
                    if assistant_reply is not None and assistant_reply.content:
                        yield _sse_event("delta", {"text": assistant_reply.content})
                        reply_status = assistant_reply.status
                    else:
                        reply_status = assistant_reply.status if assistant_reply else "error"
                        yield _sse_event(
                            "error",
                            {
                                "code": "cached_error",
                                "message": "The previous attempt for this message failed. Please send a new message.",
                            },
                        )
                    yield _sse_event(
                        "done",
                        {
                            "status": reply_status,
                            "message_id": assistant_reply.id if assistant_reply else None,
                            "cached": True,
                        },
                    )
                except asyncio.CancelledError:
                    replay_err = "client_disconnected"
                    raise
                except Exception:
                    replay_err = "internal_error"
                    raise
                finally:
                    reset_latency_tracker(stream_token)
                    tracker.flush(
                        status="failure" if replay_err else "success",
                        error_category=replay_err,
                    )

            return StreamingResponse(replay_stream(), media_type="text/event-stream"), True, "success", None

    # 4. Session token budget
    if session_tokens_used >= settings.SESSION_TOKEN_BUDGET:
        with session_factory() as db:
            db.add(
                UsageLog(
                    request_id=req_id,
                    session_id=session_id,
                    status="budget_exceeded",
                    flagged=False,
                    outcome="error",
                )
            )
            db.commit()
        return (
            _rate_limit_response(
                "Session token budget reached. Please start a new session to continue.",
                60,
            ),
            False,
            "failure",
            "budget_exceeded",
        )

    # 5. Flag injection patterns (log only) & redact PII
    injection_hits = detect_injection(body.message)
    flagged = len(injection_hits) > 0
    if flagged:
        logger.warning("Prompt injection pattern detected: %s", ",".join(injection_hits))

    clean_message = redact_pii(body.message)

    # 6. Load or create conversation, trim history to HISTORY_TOKEN_BUDGET, check handoff, store user message
    with session_factory() as db:
        if body.conversation_id:
            conv = db.execute(
                select(Conversation).where(
                    Conversation.id == body.conversation_id,
                    Conversation.session_id == session_id,
                )
            ).scalar_one_or_none()
            if conv is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Conversation not found",
                )
        else:
            conv = Conversation(
                id=str(uuid.uuid4()),
                session_id=session_id,
            )
            db.add(conv)
            db.flush()

        conversation_id = conv.id

        prior_rows = (
            db.execute(
                select(Message)
                .where(
                    Message.conversation_id == conversation_id,
                    Message.status.in_(["complete", "partial"]),
                )
                .order_by(Message.created_at.asc())
            )
            .scalars()
            .all()
        )

        # Fetch last 2 turn outcomes for consecutive-deflection handoff rule
        prior_user_ids = [r.id for r in prior_rows if r.role == "user"]
        prior_outcomes: list[str] = []
        if prior_user_ids:
            prior_logs = (
                db.execute(
                    select(UsageLog)
                    .where(UsageLog.user_message_id.in_(prior_user_ids))
                    .order_by(UsageLog.created_at.asc())
                )
                .scalars()
                .all()
            )
            prior_outcomes = [str(ul.outcome) for ul in prior_logs if ul.outcome]
        if not prior_outcomes:
            prior_outcomes = [
                classify_outcome(reply_text=r.content, cited_count=0, status=r.status)
                for r in prior_rows
                if r.role == "assistant"
            ]

        prior_assistant_text = next(
            (r.content for r in reversed(prior_rows) if r.role == "assistant" and r.content),
            None,
        )

        # Trim history from oldest so total fits within HISTORY_TOKEN_BUDGET
        current_tokens = _estimate_tokens_for_trimming(clean_message)
        budget_left = max(0, settings.HISTORY_TOKEN_BUDGET - current_tokens)
        selected_history: list[ChatMessage] = []
        for row in reversed(prior_rows):
            if not row.content:
                continue
            cost = _estimate_tokens_for_trimming(row.content)
            if cost > budget_left:
                break
            budget_left -= cost
            content = (
                wrap_user_message(row.content)
                if row.role == "user"
                else strip_internal_markup(row.content)
            )
            role = "user" if row.role == "user" else "assistant"
            selected_history.append(ChatMessage(role=role, content=content))
        selected_history.reverse()
        while selected_history and selected_history[0].role != "user":
            selected_history.pop(0)
        selected_history.append(ChatMessage(role="user", content=wrap_user_message(clean_message)))

        user_msg_id = str(uuid.uuid4())
        user_msg = Message(
            id=user_msg_id,
            conversation_id=conversation_id,
            client_message_id=body.client_message_id,
            role="user",
            content=clean_message,
            status="complete",
        )
        db.add(user_msg)
        db.commit()

        allowed_ticket_ids = _collect_allowed_ticket_ids(
            db, session_id=session_id, current_user_message=clean_message
        )

        handoff_trigger = evaluate_handoff(
            db,
            message=clean_message,
            session_id=session_id,
            prior_outcomes=prior_outcomes,
        )

        now_utc = datetime.now(timezone.utc)
        verif_expiries = (
            db.execute(
                select(OrderVerification.expires_at).where(
                    OrderVerification.session_id == session_id
                )
            )
            .scalars()
            .all()
        )
        has_verified_order = any(
            (exp.replace(tzinfo=timezone.utc) if exp.tzinfo is None else exp) > now_utc
            for exp in verif_expiries
        )

    rag_pipeline: RagPipeline | None = getattr(request.app.state, "rag_pipeline", None)
    assistant_msg_id = str(uuid.uuid4())
    assistant_client_id = f"{body.client_message_id}:assistant"

    # 6b. Deterministic handoff path (skips LLM completely)
    if handoff_trigger is not None:
        async def handoff_stream() -> AsyncIterator[str]:
            stream_token = set_latency_tracker(tracker)
            handoff_err: str | None = None
            start_time = time.monotonic()
            rag_result: PipelineResult | None = None
            rag_sources = []
            embed_calls = 0
            try:
                yield _sse_event(
                    "meta",
                    {"conversation_id": conversation_id, "request_id": req_id, "cached": False},
                )

                reply_text = handoff_trigger.reply_text
                if handoff_trigger.include_safety_retrieval:
                    if rag_pipeline is not None:
                        if rag_pipeline.can_retrieve:
                            embed_ticket = await traffic.embed_limiter.acquire_or_queue()
                            if embed_ticket.allowed:
                                if embed_ticket.queued:
                                    try:
                                        await traffic.embed_limiter.wait_for_ticket(embed_ticket)
                                    except LimiterWaitExceeded:
                                        rag_result = rag_pipeline.no_context_result(
                                            fallback_reason="embed_rate_limited"
                                        )
                                if rag_result is None:
                                    rag_result = await asyncio.to_thread(
                                        rag_pipeline.prepare_context, clean_message
                                    )
                            else:
                                rag_result = rag_pipeline.no_context_result(fallback_reason="embed_rate_limited")
                        else:
                            rag_result = rag_pipeline.prepare_context(clean_message)
                        embed_calls = rag_result.embed_calls
                        if embed_calls > 0:
                            traffic.daily_cap.record_extra_calls(embed_calls)
                        rag_sources = rag_result.sources
                    safety_guidance = _extract_safety_guidance_from_rag(rag_result)
                    reply_text = f"{safety_guidance}\n\n{handoff_trigger.reply_text}"

                with session_factory() as db:
                    _, pending_sse = create_pending_ticket_action(
                        db,
                        session_id=session_id,
                        session_secret=settings.SESSION_SECRET,
                        category=handoff_trigger.category,
                        summary=clean_message[:300],
                        priority=handoff_trigger.priority,
                        order_id=handoff_trigger.order_id,
                    )

                yield _sse_event(
                    "handoff",
                    {"reason": handoff_trigger.reason, "ticket_category": handoff_trigger.category},
                )
                if pending_sse is not None:
                    yield _sse_event("pending_action", pending_sse)

                yield _sse_event("delta", {"text": reply_text})

                cited_nums = (
                    validate_citations(reply_text, rag_sources)
                    if rag_result is not None and rag_result.mode == "context"
                    else []
                )
                latency_ms = int((time.monotonic() - start_time) * 1000)
                with session_factory() as db:
                    db.add(
                        Message(
                            id=assistant_msg_id,
                            conversation_id=conversation_id,
                            client_message_id=assistant_client_id,
                            role="assistant",
                            content=redact_pii(reply_text),
                            status="complete",
                        )
                    )
                    db.add(
                        UsageLog(
                            request_id=req_id,
                            session_id=session_id,
                            latency_ms=latency_ms,
                            status="complete",
                            flagged=flagged,
                            mode=rag_result.mode if rag_result else "no_context",
                            retrieval_top_score=rag_result.top_score if rag_result else None,
                            retrieval_chunks=rag_result.retrieval_chunks if rag_result else None,
                            embed_calls=embed_calls,
                            queue_wait_ms=0,
                            outcome="answered",
                            user_message_id=user_msg_id,
                        )
                    )
                    db.commit()

                if cited_nums and rag_sources:
                    cited_set = set(cited_nums)
                    cited_sources = [s for s in rag_sources if s.n in cited_set]
                    if cited_sources:
                        yield _sse_event(
                            "sources",
                            {
                                "sources": [
                                    {
                                        "n": s.n,
                                        "doc_id": s.doc_id,
                                        "title": s.title,
                                        "section": s.section,
                                    }
                                    for s in cited_sources
                                ]
                            },
                        )

                yield _sse_event(
                    "done",
                    {
                        "status": "complete",
                        "message_id": assistant_msg_id,
                        "cited": cited_nums,
                        "usage": {"input_tokens": None, "output_tokens": None},
                    },
                )
            except asyncio.CancelledError:
                handoff_err = "client_disconnected"
                raise
            except Exception:
                handoff_err = "internal_error"
                raise
            finally:
                reset_latency_tracker(stream_token)
                tracker.flush(
                    status="failure" if handoff_err else "success",
                    error_category=handoff_err,
                )

        return StreamingResponse(handoff_stream(), media_type="text/event-stream"), True, "success", None

    # 7. Global daily cap & generation RPM limiter (for LLM path)
    allowed_daily, retry_daily = traffic.daily_cap.allow()
    if not allowed_daily:
        with session_factory() as db:
            db.add(
                UsageLog(
                    request_id=req_id,
                    session_id=session_id,
                    status="daily_cap",
                    flagged=False,
                    outcome="error",
                )
            )
            db.commit()
        return (
            _rate_limit_response(
                "Daily service capacity reached. Please try again tomorrow.",
                retry_daily,
            ),
            False,
            "failure",
            "rate_limit",
        )

    gen_ticket = await traffic.gen_limiter.acquire_or_queue()
    if not gen_ticket.allowed:
        traffic.daily_cap.release()
        with session_factory() as db:
            db.add(
                UsageLog(
                    request_id=req_id,
                    session_id=session_id,
                    status="rate_limited",
                    flagged=False,
                    outcome="error",
                )
            )
            db.commit()
        return (
            _rate_limit_response(
                "Our AI assistant is temporarily busy. Please try again in a moment.",
                gen_ticket.retry_after,
            ),
            False,
            "failure",
            "rate_limit",
        )

    attach_tools = should_attach_tools(
        clean_message,
        prior_assistant_text,
        has_verified_order=has_verified_order,
    )
    attached_tools = get_tool_specs() if attach_tools else None

    async def event_stream() -> AsyncIterator[str]:
        nonlocal flagged
        stream_token = set_latency_tracker(tracker)
        stream_error_cat: str | None = None
        start_time = time.monotonic()
        gen_start: float | None = None
        gen_ms: int | None = None
        ttft_ms: int | None = None
        queue_wait_ms = 0
        rag_result: PipelineResult | None = None
        rag_sources = []
        active_system_prompt = system_prompt
        guard_prompt = system_prompt
        accumulated: list[str] = []
        usage_info: UsageInfo | None = None
        final_status = "complete"
        saved = False
        client_disconnected = False
        guard_triggered = False
        safety_blocked = False
        cited_nums: list[int] = []
        shutdown_event: asyncio.Event | None = getattr(request.app.state, "shutdown_event", None)

        try:
            yield _sse_event(
                "meta",
                {"conversation_id": conversation_id, "request_id": req_id, "cached": False},
            )
            if gen_ticket.queued:
                logger.info(
                    "Generation request queued: estimated_wait_s=%.1f",
                    gen_ticket.estimated_wait,
                )
                yield _sse_event(
                    "queued",
                    {"estimated_wait_seconds": round(max(0.1, gen_ticket.estimated_wait), 1)},
                )
                queue_wait_ms = await traffic.gen_limiter.wait_for_ticket(gen_ticket)

            if rag_pipeline is not None:
                if rag_pipeline.can_retrieve:
                    embed_ticket = await traffic.embed_limiter.acquire_or_queue()
                    if not embed_ticket.allowed:
                        logger.warning(
                            "Query embedding rate-limited (estimated wait %.1fs); falling back to no_context mode",
                            embed_ticket.estimated_wait,
                        )
                        rag_result = rag_pipeline.no_context_result(fallback_reason="embed_rate_limited")
                    else:
                        if embed_ticket.queued:
                            if not gen_ticket.queued:
                                logger.info(
                                    "Embedding request queued: estimated_wait_s=%.1f",
                                    embed_ticket.estimated_wait,
                                )
                                yield _sse_event(
                                    "queued",
                                    {
                                        "estimated_wait_seconds": round(
                                            max(0.1, embed_ticket.estimated_wait), 1
                                        )
                                    },
                                )
                            try:
                                queue_wait_ms += await traffic.embed_limiter.wait_for_ticket(embed_ticket)
                            except LimiterWaitExceeded:
                                logger.warning(
                                    "Query embedding queue max wait exceeded; falling back to no_context mode"
                                )
                                rag_result = rag_pipeline.no_context_result(
                                    fallback_reason="embed_rate_limited"
                                )
                        if rag_result is None:
                            rag_result = await asyncio.to_thread(
                                rag_pipeline.prepare_context, clean_message
                            )
                else:
                    rag_result = rag_pipeline.prepare_context(clean_message)

                if rag_result.embed_calls > 0:
                    traffic.daily_cap.record_extra_calls(rag_result.embed_calls)
                active_system_prompt = rag_result.system_prompt
                guard_prompt = rag_result.guard_system_prompt
                rag_sources = rag_result.sources

            output_guard = OutputGuard(canary=canary, system_prompt=guard_prompt)
            markup_sanitizer = InternalMarkupSanitizer()
            ticket_guard = TicketClaimGuard(allowed_ticket_ids)
            round_messages = list(selected_history)
            round_tickets: list[LimiterTicket] = [gen_ticket]
            total_in_tok = 0
            total_out_tok = 0
            saw_usage = False

            for round_idx in range(MAX_TOOL_ROUNDS + 1):
                round_tools = attached_tools if round_idx < MAX_TOOL_ROUNDS else None
                if round_idx > 0:
                    allowed_daily_r, _ = traffic.daily_cap.allow()
                    if not allowed_daily_r:
                        raise LLMRateLimitError("Daily service capacity reached during tool round")
                    round_ticket = await traffic.gen_limiter.acquire_or_queue()
                    if not round_ticket.allowed:
                        traffic.daily_cap.release()
                        raise LLMRateLimitError("Rate limit reached during tool round")
                    round_tickets.append(round_ticket)
                    if round_ticket.queued:
                        yield _sse_event(
                            "queued",
                            {"estimated_wait_seconds": round(max(0.1, round_ticket.estimated_wait), 1)},
                        )
                        queue_wait_ms += await traffic.gen_limiter.wait_for_ticket(round_ticket)

                pending_tool_calls: list[ToolCallRequest] = []
                async with traffic.llm_semaphore:
                    if gen_start is None:
                        gen_start = time.monotonic()
                    model_t0 = time.perf_counter()
                    model_status = "success"
                    model_err_cat: str | None = None
                    try:
                        stream_iter = (
                            provider.stream_chat(active_system_prompt, round_messages, tools=round_tools)
                            if round_tools
                            else provider.stream_chat(active_system_prompt, round_messages)
                        )
                        async for chunk in stream_iter:
                            if await request.is_disconnected() or (
                                shutdown_event is not None and shutdown_event.is_set()
                            ):
                                client_disconnected = True
                                final_status = "partial" if accumulated else "error"
                                break
                            if chunk.delta:
                                safe_delta = markup_sanitizer.feed(chunk.delta)
                                if safe_delta:
                                    safe_delta = ticket_guard.feed(safe_delta)
                                    if ticket_guard.triggered:
                                        logger.warning(
                                            "False ticket claim blocked: %s",
                                            ",".join(ticket_guard.blocked_ids),
                                        )
                                        flagged = True
                                        guard_triggered = True
                                        final_status = "error"
                                        accumulated = [SAFE_FALSE_TICKET_MESSAGE]
                                        yield _sse_event(
                                            "error",
                                            {
                                                "code": "output_blocked",
                                                "message": SAFE_FALSE_TICKET_MESSAGE,
                                            },
                                        )
                                        break
                                if safe_delta:
                                    if ttft_ms is None:
                                        ttft_ms = int((time.monotonic() - gen_start) * 1000)
                                    candidate_text = "".join(accumulated) + safe_delta
                                    incident = output_guard.check(candidate_text)
                                    if incident is not None:
                                        logger.error("Output guard triggered: %s", incident)
                                        flagged = True
                                        guard_triggered = True
                                        final_status = "error"
                                        accumulated = [
                                            f"I cannot share that information. How else can I help you with {settings.COMPANY_NAME} or general tech questions?"
                                        ]
                                        yield _sse_event(
                                            "error",
                                            {
                                                "code": "output_blocked",
                                                "message": accumulated[0],
                                            },
                                        )
                                        break
                                    accumulated.append(safe_delta)
                                    yield _sse_event("delta", {"text": safe_delta})

                            if getattr(chunk, "tool_calls", None):
                                pending_tool_calls.extend(chunk.tool_calls)

                            if chunk.done and chunk.usage is not None:
                                saw_usage = True
                                if chunk.usage.input_tokens is not None:
                                    total_in_tok += chunk.usage.input_tokens
                                if chunk.usage.output_tokens is not None:
                                    total_out_tok += chunk.usage.output_tokens
                                usage_info = UsageInfo(
                                    input_tokens=total_in_tok if saw_usage else None,
                                    output_tokens=total_out_tok if saw_usage else None,
                                )
                    except asyncio.CancelledError:
                        model_status = "failure"
                        model_err_cat = "client_disconnected"
                        raise
                    except LLMAuthError:
                        model_status = "failure"
                        model_err_cat = "auth_error"
                        raise
                    except LLMRateLimitError:
                        model_status = "failure"
                        model_err_cat = "rate_limit"
                        raise
                    except LLMSafetyBlockedError:
                        model_status = "failure"
                        model_err_cat = "safety_blocked"
                        raise
                    except LLMTimeoutOrNetworkError:
                        model_status = "failure"
                        model_err_cat = "timeout_or_network"
                        raise
                    except Exception:
                        model_status = "failure"
                        model_err_cat = "model_error"
                        raise
                    finally:
                        model_duration_ms = (time.perf_counter() - model_t0) * 1000.0
                        if client_disconnected and model_status == "success":
                            model_status = "failure"
                            model_err_cat = "client_disconnected"
                        elif guard_triggered and model_status == "success":
                            model_status = "failure"
                            model_err_cat = "output_blocked"
                        tracker.record_stage(
                            stage="model_call",
                            duration_ms=model_duration_ms,
                            status=model_status,
                            error_category=model_err_cat,
                            invocation_index=round_idx,
                        )

                if not client_disconnected and not guard_triggered:
                    tail_parts: list[str] = []
                    markup_tail = markup_sanitizer.flush()
                    if markup_tail:
                        fed_tail = ticket_guard.feed(markup_tail)
                        if fed_tail:
                            tail_parts.append(fed_tail)
                    if not ticket_guard.triggered:
                        ticket_tail = ticket_guard.flush()
                        if ticket_tail:
                            tail_parts.append(ticket_tail)
                    if ticket_guard.triggered:
                        logger.warning(
                            "False ticket claim blocked on flush: %s",
                            ",".join(ticket_guard.blocked_ids),
                        )
                        flagged = True
                        guard_triggered = True
                        final_status = "error"
                        accumulated = [SAFE_FALSE_TICKET_MESSAGE]
                        yield _sse_event(
                            "error",
                            {
                                "code": "output_blocked",
                                "message": SAFE_FALSE_TICKET_MESSAGE,
                            },
                        )
                    else:
                        tail_delta = "".join(tail_parts)
                        if tail_delta:
                            if ttft_ms is None and gen_start is not None:
                                ttft_ms = int((time.monotonic() - gen_start) * 1000)
                            candidate_text = "".join(accumulated) + tail_delta
                            incident = output_guard.check(candidate_text)
                            if incident is not None:
                                logger.error("Output guard triggered: %s", incident)
                                flagged = True
                                guard_triggered = True
                                final_status = "error"
                                accumulated = [
                                    f"I cannot share that information. How else can I help you with {settings.COMPANY_NAME} or general tech questions?"
                                ]
                                yield _sse_event(
                                    "error",
                                    {
                                        "code": "output_blocked",
                                        "message": accumulated[0],
                                    },
                                )
                            else:
                                accumulated.append(tail_delta)
                                yield _sse_event("delta", {"text": tail_delta})

                if client_disconnected or guard_triggered or not pending_tool_calls:
                    break
                if round_idx >= MAX_TOOL_ROUNDS:
                    logger.warning("Max tool rounds (%d) reached; ignoring extra tool calls", MAX_TOOL_ROUNDS)
                    if not accumulated:
                        fallback_msg = (
                            "I couldn't complete that request within the allowed lookup steps. "
                            "Please try rephrasing or contact support for help."
                        )
                        accumulated.append(fallback_msg)
                        yield _sse_event("delta", {"text": fallback_msg})
                    break

                tool_results: list[ToolCallResult] = []
                for tc in pending_tool_calls:
                    yield _sse_event("tool_status", {"name": tc.name})
                    outcome = await execute_tool_call(
                        session_factory=session_factory,
                        session_id=session_id,
                        session_secret=settings.SESSION_SECRET,
                        call=tc,
                    )
                    for ev_name, ev_data in outcome.sse_events:
                        yield _sse_event(ev_name, ev_data)
                    tool_results.append(
                        ToolCallResult(call_id=tc.id, name=tc.name, response=outcome.response)
                    )

                round_messages.append(
                    ChatMessage(role="assistant", content="", tool_calls=tuple(pending_tool_calls))
                )
                round_messages.append(
                    ChatMessage(role="tool", content="", tool_results=tuple(tool_results))
                )

        except asyncio.CancelledError:
            client_disconnected = True
            stream_error_cat = "client_disconnected"
            if accumulated:
                final_status = "partial"
            else:
                final_status = "error"
            raise
        except LimiterWaitExceeded:
            final_status = "error"
            stream_error_cat = "queue_timeout"
            logger.warning("Global generation queue max wait exceeded")
            yield _sse_event(
                "error",
                {
                    "code": "rate_limited",
                    "message": "Our AI assistant is temporarily busy. Please try again in a moment.",
                },
            )
        except LLMAuthError:
            final_status = "error"
            stream_error_cat = "auth_error"
            logger.error("LLM authentication failed (auth_failed). Check backend/.env.")
            yield _sse_event(
                "error",
                {
                    "code": "auth_failed",
                    "message": "The AI assistant is temporarily unavailable. Please try again later.",
                },
            )
        except LLMRateLimitError:
            final_status = "error"
            stream_error_cat = "rate_limit"
            logger.warning("LLM rate limit after retries")
            yield _sse_event(
                "error",
                {
                    "code": "rate_limited",
                    "message": "Our AI assistant is temporarily busy. Please try again in a moment.",
                },
            )
        except LLMSafetyBlockedError as exc:
            logger.warning("LLM safety/empty response: %s", exc.reason)
            safety_blocked = True
            stream_error_cat = "safety_blocked"
            fallback = (
                f"I'm sorry, I couldn't generate a response for that request. "
                f"Please try rephrasing or contact {settings.COMPANY_NAME} support for help."
            )
            if not accumulated:
                accumulated = [fallback]
                yield _sse_event("delta", {"text": fallback})
            final_status = "complete"
        except LLMTimeoutOrNetworkError as exc:
            logger.error("LLM timeout/network error: %s", sanitize_error_text(str(exc)))
            stream_error_cat = "timeout_or_network"
            final_status = "partial" if accumulated else "error"
            yield _sse_event(
                "error",
                {
                    "code": "provider_error",
                    "message": "Unable to reach the AI service right now. Please try again.",
                },
            )
        except Exception:
            logger.exception("Unexpected streaming error")
            stream_error_cat = "internal_error"
            if accumulated:
                final_status = "partial"
            else:
                final_status = "error"
                yield _sse_event(
                    "error",
                    {
                        "code": "internal_error",
                        "message": "Something went wrong while generating a response.",
                    },
                )
        finally:
            await traffic.gen_limiter.cancel(gen_ticket)
            if "round_tickets" in locals():
                for rt in round_tickets[1:]:
                    await traffic.gen_limiter.cancel(rt)
            if not saved:
                saved = True
                now_mono = time.monotonic()
                latency_ms = int((now_mono - start_time) * 1000)
                if gen_start is not None:
                    gen_ms = int((now_mono - gen_start) * 1000)
                logger.info(
                    "Chat completed: status=%s mode=%s queue_wait_ms=%d ttft_ms=%s gen_ms=%s latency_ms=%d",
                    final_status,
                    rag_result.mode if rag_result else "none",
                    queue_wait_ms,
                    ttft_ms,
                    gen_ms,
                    latency_ms,
                )
                raw_reply = "".join(accumulated) if accumulated else ""
                stored_text = redact_pii(strip_internal_markup(raw_reply)) if raw_reply else ""
                if not stored_text and final_status == "complete":
                    final_status = "error"

                cited_nums = (
                    validate_citations(stored_text, rag_sources)
                    if rag_result is not None and rag_result.mode == "context" and not guard_triggered
                    else []
                )
                outcome = classify_outcome(
                    reply_text=stored_text,
                    cited_count=len(cited_nums),
                    status=final_status,
                    guard_triggered=guard_triggered,
                    safety_blocked=safety_blocked,
                )

                in_tok = usage_info.input_tokens if usage_info else None
                out_tok = usage_info.output_tokens if usage_info else None

                with session_factory() as db:
                    if stored_text:
                        db.add(
                            Message(
                                id=assistant_msg_id,
                                conversation_id=conversation_id,
                                client_message_id=assistant_client_id,
                                role="assistant",
                                content=stored_text,
                                status=final_status,
                            )
                        )
                    if in_tok is not None or out_tok is not None:
                        sess = db.get(SessionRecord, session_id)
                        if sess is not None:
                            sess.tokens_used += (in_tok or 0) + (out_tok or 0)

                    db.add(
                        UsageLog(
                            request_id=req_id,
                            session_id=session_id,
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                            latency_ms=latency_ms,
                            status=final_status,
                            flagged=flagged,
                            mode=rag_result.mode if rag_result else None,
                            retrieval_top_score=rag_result.top_score if rag_result else None,
                            retrieval_chunks=rag_result.retrieval_chunks if rag_result else None,
                            embed_ms=(
                                int(rag_result.embed_ms)
                                if rag_result and rag_result.fallback_reason is None
                                else None
                            ),
                            search_ms=(
                                int(rag_result.search_ms)
                                if rag_result and rag_result.fallback_reason is None
                                else None
                            ),
                            gen_ms=gen_ms,
                            embed_calls=rag_result.embed_calls if rag_result else 0,
                            queue_wait_ms=queue_wait_ms,
                            ttft_ms=ttft_ms,
                            outcome=outcome,
                            user_message_id=user_msg_id,
                        )
                    )
                    db.commit()

            reset_latency_tracker(stream_token)
            if stream_error_cat is None:
                if client_disconnected:
                    stream_error_cat = "client_disconnected"
                elif guard_triggered:
                    stream_error_cat = "output_blocked"
                elif final_status != "complete":
                    stream_error_cat = "internal_error"
            total_status = "failure" if final_status != "complete" else "success"
            total_err_cat = (
                stream_error_cat
                if (total_status == "failure" or safety_blocked)
                else None
            )
            tracker.flush(
                status=total_status,
                error_category=total_err_cat,
            )

        if client_disconnected:
            return

        if cited_nums and rag_sources and not guard_triggered:
            cited_set = set(cited_nums)
            cited_sources = [s for s in rag_sources if s.n in cited_set]
            if cited_sources:
                yield _sse_event(
                    "sources",
                    {
                        "sources": [
                            {
                                "n": s.n,
                                "doc_id": s.doc_id,
                                "title": s.title,
                                "section": s.section,
                            }
                            for s in cited_sources
                        ]
                    },
                )

        yield _sse_event(
            "done",
            {
                "status": final_status,
                "message_id": assistant_msg_id if accumulated else None,
                "cited": cited_nums,
                "usage": {
                    "input_tokens": usage_info.input_tokens if usage_info else None,
                    "output_tokens": usage_info.output_tokens if usage_info else None,
                },
            },
        )

    return StreamingResponse(event_stream(), media_type="text/event-stream"), True, "success", None
