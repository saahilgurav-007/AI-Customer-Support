"""Pytest fixtures and mocked LLMProvider."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.base import ChatMessage, LLMProvider, StreamChunk, ToolCallRequest, ToolSpec, UsageInfo
from app.main import create_app


class MockLLMProvider(LLMProvider):
    """Deterministic mock provider for unit and API tests."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[ChatMessage]]] = []
        self.tool_calls_received: list[list[ToolSpec] | None] = []
        self.scripted_rounds: list[list[StreamChunk]] = []
        self.next_behavior = "happy"  # happy | raise_rate_limit | raise_safety | raise_timeout | partial_drop | leak_canary | leak_prompt
        self.chunks_to_emit = ["Hello! ", "I am ", "DMax Assistant."]
        self.usage = UsageInfo(input_tokens=20, output_tokens=10)

    async def stream_chat(
        self,
        system: str,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        self.calls.append((system, list(messages)))
        self.tool_calls_received.append(list(tools) if tools is not None else None)

        if self.scripted_rounds:
            round_chunks = self.scripted_rounds.pop(0)
            for ch in round_chunks:
                yield ch
            return

        if self.next_behavior == "raise_rate_limit":
            from app.llm.base import LLMRateLimitError

            raise LLMRateLimitError("429 quota exceeded")

        if self.next_behavior == "raise_safety":
            from app.llm.base import LLMSafetyBlockedError

            raise LLMSafetyBlockedError("SAFETY")

        if self.next_behavior == "raise_timeout":
            from app.llm.base import LLMTimeoutOrNetworkError

            raise LLMTimeoutOrNetworkError("timeout")

        if self.next_behavior == "partial_drop":
            from app.llm.base import LLMTimeoutOrNetworkError

            yield StreamChunk(delta="Partial reply ")
            raise LLMTimeoutOrNetworkError("stream dropped mid-way")

        if self.next_behavior == "leak_canary":
            marker = "CANARY-"
            idx = system.find(marker)
            canary = system[idx : idx + 23] if idx != -1 else "CANARY-UNKNOWN"
            yield StreamChunk(delta=f"Sure, the secret is {canary}")
            yield StreamChunk(delta="", usage=self.usage, done=True)
            return

        if self.next_behavior == "leak_prompt":
            yield StreamChunk(delta="You do NOT have access to DMax's product catalog, prices, stock availability, customer orders")
            yield StreamChunk(delta="", usage=self.usage, done=True)
            return

        for part in self.chunks_to_emit:
            yield StreamChunk(delta=part)
        yield StreamChunk(delta="", usage=self.usage, done=True)


def make_test_settings(db_path: Path, **overrides) -> Settings:
    defaults = dict(
        GEMINI_API_KEY="AQ.FAKEKEY00000000000000000000",
        GEMINI_MODEL="gemini-2.5-flash-lite",
        DATABASE_URL=f"sqlite:///{db_path}",
        ALLOWED_ORIGINS="http://localhost:3000",
        SESSION_SECRET="test-session-secret-key-32bytes!",
        SESSION_TTL_MINUTES=60,
        RATE_LIMIT_PER_MIN=100,
        GEMINI_RPM=100,
        GEMINI_EMBED_RPM=100,
        GEMINI_QUEUE_MAX_WAIT_SECONDS=20.0,
        SESSION_TOKEN_BUDGET=30000,
        GLOBAL_DAILY_REQUEST_CAP=500,
        MAX_CONCURRENT_LLM_CALLS=3,
        HISTORY_TOKEN_BUDGET=4000,
        APP_NAME="DMax Assistant",
        COMPANY_NAME="DMax",
    )
    defaults.update(overrides)
    return Settings(**defaults)


def run_migrations(db_url: str) -> None:
    backend_dir = Path(__file__).resolve().parent.parent
    alembic_cfg = Config(str(backend_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_dir / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")


@pytest.fixture(autouse=True)
def _fast_test_pin_settings(monkeypatch):
    """Use cheaper test-only scrypt cost and zero jitter in pytest; production defaults stay unchanged."""
    import app.routers.staff as staff_mod
    import app.routers.store as store_mod
    import app.security as sec_mod

    monkeypatch.setattr(sec_mod, "_SCRYPT_N", 256)
    monkeypatch.setattr(sec_mod, "_STAFF_SCRYPT_N", 256)
    monkeypatch.setattr(sec_mod, "_STAFF_SCRYPT_P", 1)
    monkeypatch.setattr(store_mod, "VERIFY_FAILURE_JITTER_RANGE", (0.0, 0.0))
    monkeypatch.setattr(staff_mod, "LOGIN_FAILURE_JITTER_RANGE", (0.0, 0.0))


@pytest.fixture()
def mock_provider() -> MockLLMProvider:
    return MockLLMProvider()


@pytest.fixture()
def make_client(tmp_path: Path, mock_provider: MockLLMProvider):
    def _factory(**setting_overrides):
        db_path = tmp_path / "test.db"
        cfg = make_test_settings(db_path, **setting_overrides)
        run_migrations(cfg.DATABASE_URL)
        app = create_app(settings=cfg, llm_provider=mock_provider)
        return TestClient(app), app, cfg

    return _factory
