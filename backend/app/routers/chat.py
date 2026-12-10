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

from app.llm.base import (
    ChatMessage,
    LLMAuthError,
    LLMRateLimitError,
    LLMSafetyBlockedError,
    LLMTimeoutOrNetworkError,
    UsageInfo,
)
from app.logging_config import request_id_var
from app.models import Conversation, Message, SessionRecord, UsageLog
from app.outcomes import classify_outcome
from app.rag.pipeline import PipelineResult, RagPipeline, validate_citations
from app.security import (
    OutputGuard,
    SessionTokenError,
    detect_injection,
    redact_pii,
    sanitize_error_text,
    verify_session_token,
    wrap_user_message,
)
from app.traffic import LimiterWaitExceeded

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


def _extract_bearer_token(request: Request) -> str:
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def _rate_limit_response(detail: str, retry_after: int) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={"detail": detail, "retry_after": retry_after},
        headers={"Retry-After": str(retry_after)},
    )


@router.post("/api/chat")
async def chat(request: Request, body: ChatRequest):
    settings = request.app.state.settings
    session_factory = request.app.state.session_factory
    traffic = request.app.state.traffic
    provider = request.app.state.llm_provider
    system_prompt = request.app.state.system_prompt
    canary = request.app.state.canary
    req_id = request_id_var.get("-")

    # 1. Verify session token
    token = _extract_bearer_token(request)
    try:
        claims = verify_session_token(token, settings.SESSION_SECRET)
    except SessionTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc

    session_id = claims.session_id
    client_ip = request.client.host if request.client else "unknown"

    with session_factory() as db:
        session_record = db.get(SessionRecord, session_id)
        if session_record is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Session not found",
            )
        exp = session_record.expires_at
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) >= exp:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Session expired",
            )
        session_tokens_used = session_record.tokens_used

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
        return _rate_limit_response(
            "You are sending messages too quickly. Please wait a moment and try again.",
            retry_sess,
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
        return _rate_limit_response(
            "Too many requests from your network. Please wait a moment and try again.",
            retry_ip,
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

            return StreamingResponse(replay_stream(), media_type="text/event-stream")

    # 4. Session token budget & global daily cap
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
        return _rate_limit_response(
            "Session token budget reached. Please start a new session to continue.",
            60,
        )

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
        return _rate_limit_response(
            "Daily service capacity reached. Please try again tomorrow.",
            retry_daily,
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
        return _rate_limit_response(
            "Our AI assistant is temporarily busy. Please try again in a moment.",
            gen_ticket.retry_after,
        )

    try:
        # 5. Flag injection patterns (log only) & redact PII
        injection_hits = detect_injection(body.message)
        flagged = len(injection_hits) > 0
        if flagged:
            logger.warning("Prompt injection pattern detected: %s", ",".join(injection_hits))

        clean_message = redact_pii(body.message)

        # 6. Load or create conversation, trim history to HISTORY_TOKEN_BUDGET, store user message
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
                content = wrap_user_message(row.content) if row.role == "user" else row.content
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
    except BaseException:
        await traffic.gen_limiter.cancel(gen_ticket)
        raise

    # 7. Retrieve context (inside stream after queue wait) and stream response
    rag_pipeline: RagPipeline | None = getattr(request.app.state, "rag_pipeline", None)
    assistant_msg_id = str(uuid.uuid4())
    assistant_client_id = f"{body.client_message_id}:assistant"

    async def event_stream() -> AsyncIterator[str]:
        nonlocal flagged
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

        yield _sse_event(
            "meta",
            {"conversation_id": conversation_id, "request_id": req_id, "cached": False},
        )

        try:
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

                if rag_result.mode == "context" and rag_sources:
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
                                for s in rag_sources
                            ]
                        },
                    )

            output_guard = OutputGuard(canary=canary, system_prompt=guard_prompt)

            async with traffic.llm_semaphore:
                gen_start = time.monotonic()
                async for chunk in provider.stream_chat(active_system_prompt, selected_history):
                    if await request.is_disconnected() or (
                        shutdown_event is not None and shutdown_event.is_set()
                    ):
                        client_disconnected = True
                        final_status = "partial" if accumulated else "error"
                        break
                    if chunk.delta:
                        if ttft_ms is None:
                            ttft_ms = int((time.monotonic() - gen_start) * 1000)
                        candidate_text = "".join(accumulated) + chunk.delta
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
                        accumulated.append(chunk.delta)
                        yield _sse_event("delta", {"text": chunk.delta})

                    if chunk.done and chunk.usage is not None:
                        usage_info = chunk.usage

        except asyncio.CancelledError:
            client_disconnected = True
            if accumulated:
                final_status = "partial"
            else:
                final_status = "error"
            raise
        except LimiterWaitExceeded:
            final_status = "error"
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
            if accumulated:
                final_status = "partial"
            else:
                final_status = "error"
                yield _sse_event(
                    "error",
                    {
                        "code": "provider_error",
                        "message": "Unable to reach the AI service right now. Please try again.",
                    },
                )
        except Exception:
            logger.exception("Unexpected streaming error")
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
                stored_text = redact_pii(raw_reply) if raw_reply else ""
                if not stored_text and final_status == "complete":
                    final_status = "error"

                cited_nums = (
                    validate_citations(raw_reply, rag_sources)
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

        if client_disconnected:
            return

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

    return StreamingResponse(event_stream(), media_type="text/event-stream")
