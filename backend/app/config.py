"""Application configuration loaded via pydantic-settings."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from dotenv import dotenv_values
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic_settings.sources import ENV_FILE_SENTINEL

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = BACKEND_DIR / "data"
DEFAULT_DATABASE_URL = f"sqlite:///{(DEFAULT_DATA_DIR / 'dmax_support.db').as_posix()}"


def _clean_env_str(v: str) -> str:
    """Strip surrounding whitespace and a single pair of matching quotes."""
    s = v.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    return s


def check_env_txt_mistake(env_file: Path) -> None:
    """Fail clearly if .env.txt exists beside .env.example and .env is missing."""
    env_dir = env_file.parent
    if (env_dir / ".env.example").exists() and (env_dir / ".env.txt").exists() and not env_file.exists():
        raise ValueError(
            f"Found '{env_dir / '.env.txt'}' beside '.env.example', but '{env_file}' does not exist. "
            "Windows Explorer may have hidden the '.txt' extension. Rename '.env.txt' to '.env'."
        )


def resolve_database_url(database_url: str) -> str:
    """Resolve relative file-backed SQLite URLs against BACKEND_DIR so all entrypoints share one DB."""
    cleaned = _clean_env_str(database_url)
    if not cleaned:
        return DEFAULT_DATABASE_URL
    if not cleaned.startswith("sqlite:///"):
        return cleaned
    raw_path = cleaned.removeprefix("sqlite:///")
    path_part, sep, query = raw_path.partition("?")
    if not path_part or path_part == ":memory:":
        return cleaned
    db_path = Path(path_part)
    if not db_path.is_absolute():
        db_path = (BACKEND_DIR / db_path).resolve()
    else:
        db_path = db_path.resolve()
    return f"sqlite:///{db_path.as_posix()}{sep}{query}"


def load_env_values(env_file: Path | None = None) -> dict[str, str]:
    """Load non-empty env values from .env (utf-8-sig) with os.environ taking precedence."""
    target = env_file or (BACKEND_DIR / ".env")
    check_env_txt_mistake(target)
    merged: dict[str, str] = {}
    if target.exists():
        for k, v in dotenv_values(target, encoding="utf-8-sig").items():
            if v is not None and v.strip() != "":
                merged[k] = v
    for k, v in os.environ.items():
        if v.strip() != "":
            merged[k] = v
    return merged


def get_database_url(env_file: Path | None = None) -> str:
    """Resolve DATABASE_URL using the same config rules as Settings (without requiring API keys)."""
    values = load_env_values(env_file)
    return resolve_database_url(values.get("DATABASE_URL", DEFAULT_DATABASE_URL))


def get_session_secret(env_file: Path | None = None) -> str:
    """Load SESSION_SECRET using the same config rules as Settings (without requiring API keys)."""
    values = load_env_values(env_file)
    return _clean_env_str(values.get("SESSION_SECRET", ""))


def load_gemini_api_key(env_file: Path | None = None) -> str:
    """Load and validate GEMINI_API_KEY using the same config rules as Settings."""
    values = load_env_values(env_file)
    raw_key = values.get("GEMINI_API_KEY", "")
    return Settings.validate_gemini_api_key(raw_key)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8-sig",
        env_ignore_empty=True,
        extra="ignore",
    )

    def __init__(self, _env_file: Any = ENV_FILE_SENTINEL, **values: Any) -> None:
        if _env_file is ENV_FILE_SENTINEL:
            check_env_txt_mistake(BACKEND_DIR / ".env")
        elif isinstance(_env_file, (str, Path)):
            check_env_txt_mistake(Path(_env_file))
        super().__init__(_env_file=_env_file, **values)

    GEMINI_API_KEY: str = Field(..., description="Google Gemini API key")
    GEMINI_MODEL: str = Field(..., description="Gemini model name (no default; must be set)")
    DATABASE_URL: str = Field(default=DEFAULT_DATABASE_URL)
    ALLOWED_ORIGINS: str = Field(default="http://localhost:3000")
    SESSION_SECRET: str = Field(..., description="HMAC secret for signing session tokens")
    SESSION_TTL_MINUTES: int = Field(default=60, ge=1, le=1440)
    RATE_LIMIT_PER_MIN: int = Field(default=6, ge=1)
    GEMINI_RPM: int = Field(default=10, ge=1)
    GEMINI_EMBED_RPM: int = Field(default=40, ge=1)
    GEMINI_QUEUE_MAX_WAIT_SECONDS: float = Field(default=20.0, ge=0.0)
    SESSION_TOKEN_BUDGET: int = Field(default=30000, ge=100)
    GLOBAL_DAILY_REQUEST_CAP: int = Field(default=500, ge=1)
    MAX_CONCURRENT_LLM_CALLS: int = Field(default=3, ge=1)
    HISTORY_TOKEN_BUDGET: int = Field(default=4000, ge=100)
    APP_NAME: str = Field(default="DMax Assistant")
    COMPANY_NAME: str = Field(default="DMax")

    # RAG / Embeddings (Phase 2A)
    GEMINI_EMBED_MODEL: str = Field(default="gemini-embedding-001")
    GEMINI_EMBED_DIM: int | None = Field(default=768, ge=1)
    EMBED_BATCH_SIZE: int = Field(default=20, ge=1)
    EMBED_BATCH_DELAY_SECONDS: float = Field(default=0.5, ge=0.0)
    QDRANT_PATH: str = Field(default=str(DEFAULT_DATA_DIR / "qdrant"))
    QDRANT_COLLECTION: str = Field(default="dmax_corpus")
    RAG_TOP_K: int = Field(default=6, ge=1)
    # Derived from Phase 2C Tune splits (100% tune answerable pass-through, 0/4 colloquial tune must_refuse)
    RAG_FLOOR_SCORE: float = Field(default=0.65, ge=0.0, le=1.0)
    # Derived from Tune answerable + general_advice min (0.5996) - 0.03 = 0.5696
    RAG_NOISE_FLOOR: float = Field(default=0.5696, ge=0.0, le=1.0)
    PROMPT_MODE: Literal["two_mode", "unified"] = Field(default="unified")
    RAG_LEXICAL_BOOST_PER_TOKEN: float = Field(default=0.03, ge=0.0, le=0.2)
    RAG_LEXICAL_BOOST_CAP: float = Field(default=0.06, ge=0.0, le=0.5)

    @field_validator("PROMPT_MODE", mode="before")
    @classmethod
    def validate_prompt_mode(cls, v: Any) -> str:
        cleaned = _clean_env_str(str(v)).lower() if v is not None else "two_mode"
        if cleaned not in ("two_mode", "unified"):
            raise ValueError("PROMPT_MODE must be 'two_mode' or 'unified'.")
        return cleaned

    @field_validator("GEMINI_MODEL")
    @classmethod
    def validate_gemini_model(cls, v: str) -> str:
        cleaned = _clean_env_str(v)
        if not cleaned:
            raise ValueError(
                "GEMINI_MODEL is required and has no default. "
                "Run 'python scripts/list_models.py' and set GEMINI_MODEL in backend/.env."
            )
        return cleaned

    @field_validator("GEMINI_API_KEY")
    @classmethod
    def validate_gemini_api_key(cls, v: str) -> str:
        cleaned = _clean_env_str(v)
        if not cleaned:
            raise ValueError("GEMINI_API_KEY is required and must be non-empty.")
        if any(ch.isspace() for ch in cleaned):
            raise ValueError("GEMINI_API_KEY must not contain whitespace.")
        if len(cleaned) < 20:
            raise ValueError("GEMINI_API_KEY must be at least 20 characters long.")
        if not (cleaned.startswith("AIza") or cleaned.startswith("AQ.")):
            logger.warning(
                "GEMINI_API_KEY starts with neither 'AIza' nor 'AQ.'; verify the key if API calls fail."
            )
        return cleaned

    @field_validator("SESSION_SECRET")
    @classmethod
    def validate_session_secret(cls, v: str) -> str:
        cleaned = _clean_env_str(v)
        if not cleaned or len(cleaned) < 32:
            raise ValueError(
                "SESSION_SECRET must be at least 32 characters long. "
                "Generate one with: python -c \"import secrets; print(secrets.token_urlsafe(32))\""
            )
        return cleaned

    @field_validator("DATABASE_URL")
    @classmethod
    def validate_database_url(cls, v: str) -> str:
        return resolve_database_url(v)

    @field_validator("QDRANT_PATH")
    @classmethod
    def validate_qdrant_path(cls, v: str) -> str:
        cleaned = _clean_env_str(v)
        if not cleaned:
            return str((DEFAULT_DATA_DIR / "qdrant").resolve())
        p = Path(cleaned)
        if not p.is_absolute():
            p = (BACKEND_DIR / p).resolve()
        else:
            p = p.resolve()
        return str(p)

    @property
    def allowed_origins_list(self) -> list[str]:
        raw = self.ALLOWED_ORIGINS.strip()
        if not raw:
            return []
        if raw.startswith("["):
            import json

            parsed = json.loads(raw)
            return [str(o).strip() for o in parsed if str(o).strip()]
        return [o.strip() for o in raw.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
