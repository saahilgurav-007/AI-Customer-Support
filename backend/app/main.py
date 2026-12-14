"""FastAPI application factory."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.db import create_db_engine, create_session_factory, ensure_database_migrated
from app.llm.base import LLMProvider
from app.llm.gemini import GeminiEmbeddingProvider, GeminiProvider
from app.logging_config import request_id_var, setup_logging
from app.prompts import load_system_prompt
from app.rag.pipeline import RagPipeline
from app.rag.vector_store import LocalQdrantVectorStore, VectorStoreLockError
from app.routers import chat, health, session, staff, store
from app.security import generate_canary, register_secret, sanitize_error_text
from app.traffic import TrafficController

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    llm_provider: LLMProvider | None = None,
    rag_pipeline: RagPipeline | None = None,
) -> FastAPI:
    setup_logging()
    cfg = settings or get_settings()
    register_secret(cfg.GEMINI_API_KEY)
    register_secret(cfg.SESSION_SECRET)

    engine = create_db_engine(cfg.DATABASE_URL)
    ensure_database_migrated(engine, cfg.DATABASE_URL)
    session_factory = create_session_factory(engine)

    canary = generate_canary()
    no_context_system_prompt = load_system_prompt(
        app_name=cfg.APP_NAME,
        company_name=cfg.COMPANY_NAME,
        canary=canary,
        version="support_v5_nocontext.md",
    )
    context_system_prompt = load_system_prompt(
        app_name=cfg.APP_NAME,
        company_name=cfg.COMPANY_NAME,
        canary=canary,
        version="support_v5.md",
    )
    unified_system_prompt = load_system_prompt(
        app_name=cfg.APP_NAME,
        company_name=cfg.COMPANY_NAME,
        canary=canary,
        version="support_v10.md",
    )
    system_prompt = unified_system_prompt if cfg.PROMPT_MODE == "unified" else no_context_system_prompt

    provider = llm_provider or GeminiProvider(
        api_key=cfg.GEMINI_API_KEY,
        model=cfg.GEMINI_MODEL,
    )

    vector_store = None
    if rag_pipeline is None:
        if llm_provider is None:
            try:
                vector_store = LocalQdrantVectorStore(
                    path=cfg.QDRANT_PATH,
                    collection_name=cfg.QDRANT_COLLECTION,
                )
            except VectorStoreLockError as exc:
                logger.warning("Qdrant local storage unavailable at startup: %s", exc)
                vector_store = None
            except Exception as exc:
                logger.warning("Failed to open Qdrant local storage at startup: %s", exc)
                vector_store = None
            embedder = (
                GeminiEmbeddingProvider(
                    api_key=cfg.GEMINI_API_KEY,
                    model=cfg.GEMINI_EMBED_MODEL,
                    output_dimensionality=cfg.GEMINI_EMBED_DIM,
                    batch_size=cfg.EMBED_BATCH_SIZE,
                    batch_delay_seconds=cfg.EMBED_BATCH_DELAY_SECONDS,
                    doc_max_retries=0,
                )
                if vector_store is not None
                else None
            )
        else:
            embedder = None
        rag_pipeline = RagPipeline(
            embedder=embedder,
            vector_store=vector_store,
            context_system_prompt=context_system_prompt,
            no_context_system_prompt=no_context_system_prompt,
            top_k=cfg.RAG_TOP_K,
            floor_score=cfg.RAG_FLOOR_SCORE,
            lexical_boost_per_token=cfg.RAG_LEXICAL_BOOST_PER_TOKEN,
            lexical_boost_cap=cfg.RAG_LEXICAL_BOOST_CAP,
            prompt_mode=cfg.PROMPT_MODE,
            unified_system_prompt=unified_system_prompt,
            noise_floor_score=cfg.RAG_NOISE_FLOOR,
            session_factory=session_factory,
        )

    traffic = TrafficController(
        rate_limit_per_min=cfg.RATE_LIMIT_PER_MIN,
        global_daily_cap=cfg.GLOBAL_DAILY_REQUEST_CAP,
        max_concurrent_llm_calls=cfg.MAX_CONCURRENT_LLM_CALLS,
        gemini_rpm=cfg.GEMINI_RPM,
        gemini_embed_rpm=cfg.GEMINI_EMBED_RPM,
        gemini_queue_max_wait_seconds=cfg.GEMINI_QUEUE_MAX_WAIT_SECONDS,
        session_factory=session_factory,
    )

    default_daily_cap = Settings.model_fields["GLOBAL_DAILY_REQUEST_CAP"].default
    default_rate_limit = Settings.model_fields["RATE_LIMIT_PER_MIN"].default
    if (
        cfg.GLOBAL_DAILY_REQUEST_CAP == default_daily_cap
        or cfg.RATE_LIMIT_PER_MIN == default_rate_limit
    ):
        logger.info(
            "Startup traffic config: GLOBAL_DAILY_REQUEST_CAP=%d, RATE_LIMIT_PER_MIN=%d, "
            "GEMINI_RPM=%d, GEMINI_EMBED_RPM=%d, GEMINI_QUEUE_MAX_WAIT_SECONDS=%g "
            "(reminder: still using default limit(s); adjust in backend/.env as needed)",
            cfg.GLOBAL_DAILY_REQUEST_CAP,
            cfg.RATE_LIMIT_PER_MIN,
            cfg.GEMINI_RPM,
            cfg.GEMINI_EMBED_RPM,
            cfg.GEMINI_QUEUE_MAX_WAIT_SECONDS,
        )
    else:
        logger.info(
            "Startup traffic config: GLOBAL_DAILY_REQUEST_CAP=%d, RATE_LIMIT_PER_MIN=%d, "
            "GEMINI_RPM=%d, GEMINI_EMBED_RPM=%d, GEMINI_QUEUE_MAX_WAIT_SECONDS=%g",
            cfg.GLOBAL_DAILY_REQUEST_CAP,
            cfg.RATE_LIMIT_PER_MIN,
            cfg.GEMINI_RPM,
            cfg.GEMINI_EMBED_RPM,
            cfg.GEMINI_QUEUE_MAX_WAIT_SECONDS,
        )

    shutdown_event = asyncio.Event()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            shutdown_event.set()
            if vector_store is not None:
                vector_store.close()

    app = FastAPI(title=cfg.APP_NAME, version="1.0.0", lifespan=lifespan)
    app.state.shutdown_event = shutdown_event

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail
        if isinstance(detail, str):
            detail = sanitize_error_text(detail)
        return JSONResponse(status_code=exc.status_code, content={"detail": detail}, headers=exc.headers)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled application error: %s", sanitize_error_text(str(exc)))
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    app.state.settings = cfg
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.llm_provider = provider
    app.state.system_prompt = system_prompt
    app.state.canary = canary
    app.state.traffic = traffic
    app.state.rag_pipeline = rag_pipeline

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.allowed_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
        expose_headers=["Retry-After"],
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        token = request_id_var.set(req_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            request_id_var.reset(token)

    app.include_router(health.router)
    app.include_router(session.router)
    app.include_router(chat.router)
    app.include_router(store.router)
    app.include_router(staff.router)

    return app


def __getattr__(name: str):
    if name == "app":
        app_instance = create_app()
        globals()["app"] = app_instance
        return app_instance
    raise AttributeError(name)
