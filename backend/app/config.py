"""Application configuration loaded via pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    GEMINI_API_KEY: str = Field(..., description="Google Gemini API key")
    GEMINI_MODEL: str = Field(..., description="Gemini model name (no default; must be set)")
    DATABASE_URL: str = Field(default="sqlite:///./dmax_support.db")
    ALLOWED_ORIGINS: str = Field(default="http://localhost:3000")
    SESSION_SECRET: str = Field(..., description="HMAC secret for signing session tokens")
    SESSION_TTL_MINUTES: int = Field(default=60, ge=1, le=1440)
    RATE_LIMIT_PER_MIN: int = Field(default=15, ge=1)
    SESSION_TOKEN_BUDGET: int = Field(default=20000, ge=100)
    GLOBAL_DAILY_REQUEST_CAP: int = Field(default=500, ge=1)
    MAX_CONCURRENT_LLM_CALLS: int = Field(default=3, ge=1)
    HISTORY_TOKEN_BUDGET: int = Field(default=4000, ge=100)
    APP_NAME: str = Field(default="DMax Assistant")
    COMPANY_NAME: str = Field(default="DMax")

    @field_validator("GEMINI_MODEL")
    @classmethod
    def validate_gemini_model(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError(
                "GEMINI_MODEL is required and has no default. "
                "Run 'python scripts/list_models.py' and set GEMINI_MODEL in backend/.env."
            )
        return v.strip()

    @field_validator("GEMINI_API_KEY")
    @classmethod
    def validate_gemini_api_key(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("GEMINI_API_KEY is required and must be non-empty.")
        return v.strip()

    @field_validator("SESSION_SECRET")
    @classmethod
    def validate_session_secret(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("SESSION_SECRET is required and must be non-empty.")
        return v.strip()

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
