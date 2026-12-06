"""FastAPI application factory."""

from __future__ import annotations

import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.db import create_db_engine, create_session_factory
from app.llm.base import LLMProvider
from app.llm.gemini import GeminiProvider
from app.logging_config import request_id_var, setup_logging
from app.prompts import load_system_prompt
from app.routers import chat, health, session
from app.security import generate_canary
from app.traffic import TrafficController


def create_app(
    settings: Settings | None = None,
    llm_provider: LLMProvider | None = None,
) -> FastAPI:
    setup_logging()
    cfg = settings or get_settings()

    engine = create_db_engine(cfg.DATABASE_URL)
    session_factory = create_session_factory(engine)

    canary = generate_canary()
    system_prompt = load_system_prompt(
        app_name=cfg.APP_NAME,
        company_name=cfg.COMPANY_NAME,
        canary=canary,
    )

    provider = llm_provider or GeminiProvider(
        api_key=cfg.GEMINI_API_KEY,
        model=cfg.GEMINI_MODEL,
    )

    traffic = TrafficController(
        rate_limit_per_min=cfg.RATE_LIMIT_PER_MIN,
        global_daily_cap=cfg.GLOBAL_DAILY_REQUEST_CAP,
        max_concurrent_llm_calls=cfg.MAX_CONCURRENT_LLM_CALLS,
    )

    app = FastAPI(title=cfg.APP_NAME, version="1.0.0")

    app.state.settings = cfg
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.llm_provider = provider
    app.state.system_prompt = system_prompt
    app.state.canary = canary
    app.state.traffic = traffic

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.allowed_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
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

    return app


def __getattr__(name: str):
    if name == "app":
        return create_app()
    raise AttributeError(name)
