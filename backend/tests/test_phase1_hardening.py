"""Targeted Phase 1 hardening tests: config, redaction, auth_failed, daily cap, DB path, secret scan."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from alembic.config import Config
from fastapi.testclient import TestClient

from app.config import BACKEND_DIR, Settings, get_database_url, resolve_database_url
from app.llm.base import (
    ChatMessage,
    LLMAuthError,
    LLMProvider,
    LLMTimeoutOrNetworkError,
    StreamChunk,
)
from app.llm.gemini import GeminiProvider
from app.logging_config import JsonFormatter, SecretRedactingFilter
from app.main import create_app
from app.models import UsageLog
from app.security import (
    clear_registered_secrets,
    redact_pii,
    redact_secrets,
    register_secret,
)
from tests.conftest import make_test_settings


def _clear_env(monkeypatch) -> None:
    for key in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "SESSION_SECRET",
        "DATABASE_URL",
        "ALLOWED_ORIGINS",
        "APP_NAME",
        "COMPANY_NAME",
    ):
        monkeypatch.delenv(key, raising=False)


# --- 1. Config parsing & validation ---


def test_config_accepts_fake_aq_and_aiza_keys_and_parses_bom_quotes_spaces_crlf(monkeypatch, tmp_path, caplog):
    _clear_env(monkeypatch)

    fake_aq = "AQ.FAKEKEY12345678901234567890"
    fake_aiza = "AIzaFAKEKEY12345678901234567890"
    fake_secret = "a" * 32

    env_file = tmp_path / ".env"
    raw_bytes = (
        "\ufeff"
        f'GEMINI_API_KEY = "  {fake_aq}  "\r\n'
        'GEMINI_MODEL = \'gemini-2.5-flash-lite\'\r\n'
        f'SESSION_SECRET = " {fake_secret} "\r\n'
    ).encode("utf-8")
    env_file.write_bytes(raw_bytes)

    cfg = Settings(_env_file=str(env_file))
    assert cfg.GEMINI_API_KEY == fake_aq
    assert cfg.GEMINI_MODEL == "gemini-2.5-flash-lite"
    assert cfg.SESSION_SECRET == fake_secret

    # AIza key also accepted
    env_file.write_text(
        f"GEMINI_API_KEY={fake_aiza}\nGEMINI_MODEL=gemini-2.5-flash-lite\nSESSION_SECRET={fake_secret}\n",
        encoding="utf-8",
    )
    cfg2 = Settings(_env_file=str(env_file))
    assert cfg2.GEMINI_API_KEY == fake_aiza

    # Unknown prefix warns without leaking the key
    unknown_key = "UNKNOWN_PREFIX_KEY_1234567890123"
    env_file.write_text(
        f"GEMINI_API_KEY={unknown_key}\nGEMINI_MODEL=gemini-2.5-flash-lite\nSESSION_SECRET={fake_secret}\n",
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING):
        cfg3 = Settings(_env_file=str(env_file))
    assert cfg3.GEMINI_API_KEY == unknown_key
    assert "neither 'AIza' nor 'AQ.'" in caplog.text
    assert unknown_key not in caplog.text


def test_config_rejects_short_or_whitespace_key_and_short_session_secret(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    fake_secret = "b" * 32
    env_file = tmp_path / ".env"

    # Too short key
    env_file.write_text(
        f"GEMINI_API_KEY=AQ.short\nGEMINI_MODEL=m\nSESSION_SECRET={fake_secret}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="at least 20"):
        Settings(_env_file=str(env_file))

    # Whitespace inside key
    env_file.write_text(
        f"GEMINI_API_KEY=AQ.FAKEKEY 123456789012345\nGEMINI_MODEL=m\nSESSION_SECRET={fake_secret}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="whitespace"):
        Settings(_env_file=str(env_file))

    # Short SESSION_SECRET (< 32)
    env_file.write_text(
        "GEMINI_API_KEY=AQ.FAKEKEY123456789012345\nGEMINI_MODEL=m\nSESSION_SECRET=too-short\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="at least 32"):
        Settings(_env_file=str(env_file))


def test_config_fails_clearly_on_env_txt_beside_env_example(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    (tmp_path / ".env.example").write_text("GEMINI_API_KEY=\n", encoding="utf-8")
    (tmp_path / ".env.txt").write_text("GEMINI_API_KEY=AQ.FAKEKEY123456789012345\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"\.env\.txt"):
        Settings(_env_file=str(tmp_path / ".env"))


# --- 2. Redaction (exact secrets + regexes in logs, error responses, DB rows, GeminiProvider) ---


def test_secret_redaction_exact_and_regex_in_logs_and_text():
    clear_registered_secrets()
    exact_key = "CUSTOM_CONFIGURED_KEY_987654321"
    exact_session_secret = "SUPER_SECRET_SESSION_VALUE_1234567890"
    register_secret(exact_key)
    register_secret(exact_session_secret)

    aiza_sample = "AIzaSyFAKEPatternKey1234567890abcdef"
    aq_sample = "AQ.Ab8RN6FAKEPatternKey1234567890_.-xyz"

    raw = f"err key={exact_key} sec={exact_session_secret} k1={aiza_sample} k2={aq_sample}"
    redacted = redact_secrets(raw)
    assert exact_key not in redacted
    assert exact_session_secret not in redacted
    assert aiza_sample not in redacted
    assert aq_sample not in redacted
    assert "[REDACTED_SECRET]" in redacted
    assert "[REDACTED_API_KEY]" in redacted

    # Logging filter + JsonFormatter
    record = logging.LogRecord(
        name="test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Failure with key %s and secret %s and %s",
        args=(exact_key, exact_session_secret, aq_sample),
        exc_info=None,
    )
    flt = SecretRedactingFilter()
    assert flt.filter(record) is True
    formatted = JsonFormatter().format(record)
    assert exact_key not in formatted
    assert exact_session_secret not in formatted
    assert aq_sample not in formatted

    # DB/PII redaction also scrubs secrets
    db_clean = redact_pii(f"user sent {aiza_sample} and {aq_sample} and {exact_session_secret}")
    assert aiza_sample not in db_clean
    assert aq_sample not in db_clean
    assert exact_session_secret not in db_clean


@pytest.mark.anyio
async def test_redaction_in_api_error_responses_and_logs(tmp_path, caplog):
    fake_key = "AQ.FAKEKEYREDACT123456789012345"
    fake_secret = "SESSION_SECRET_FOR_REDACT_TEST_32CHARS!"

    class LeakyErrorProvider(LLMProvider):
        async def stream_chat(self, system: str, messages: list[ChatMessage]) -> AsyncIterator[StreamChunk]:
            raise LLMTimeoutOrNetworkError(
                f"upstream failed with {fake_key} and {fake_secret} and AIzaSyFAKEPatternKey1234567890abcdef"
            )
            yield  # pragma: no cover

    db_path = tmp_path / "redact.db"
    cfg = make_test_settings(db_path, GEMINI_API_KEY=fake_key, SESSION_SECRET=fake_secret)
    app = create_app(settings=cfg, llm_provider=LeakyErrorProvider())
    client = TestClient(app)

    sess_res = client.post("/api/session")
    token = sess_res.json()["token"]

    with caplog.at_level(logging.ERROR):
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"client_message_id": "redact-1", "message": "hello"},
        )
    assert res.status_code == 200
    assert fake_key not in res.text
    assert fake_secret not in res.text
    assert "AIzaSyFAKEPatternKey1234567890abcdef" not in res.text
    assert fake_key not in caplog.text
    assert fake_secret not in caplog.text


# --- 3. Auth errors (401/403/suspended/invalid-credentials -> auth_failed, no retry) ---


@pytest.mark.anyio
@pytest.mark.parametrize(
    "status_code,body_msg",
    [
        (401, "Unauthorized"),
        (403, "API key suspended"),
        (400, "API_KEY_INVALID: Invalid credentials"),
    ],
)
async def test_gemini_provider_auth_errors_never_retried(status_code, body_msg):
    from google.genai import errors

    fake_key = "AQ.FAKEKEYAUTH123456789012345678"
    provider = GeminiProvider(
        api_key=fake_key,
        model="gemini-2.5-flash-lite",
        max_retries=3,
        base_backoff=0.001,
    )

    api_err = errors.APIError(status_code, {"error": {"message": f"{body_msg} key={fake_key}"}})
    mock_stream_fn = MagicMock(side_effect=[api_err, api_err, api_err])
    provider._client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=mock_stream_fn))
    )

    with pytest.raises(LLMAuthError) as exc_info:
        async for _ in provider.stream_chat("sys", [ChatMessage(role="user", content="hi")]):
            pass

    assert mock_stream_fn.call_count == 1
    assert str(exc_info.value) == "The AI service rejected the API key. Check backend/.env."
    assert fake_key not in str(exc_info.value)


def test_chat_returns_generic_auth_failed_sse_error(tmp_path):
    class AuthFailProvider(LLMProvider):
        async def stream_chat(self, system: str, messages: list[ChatMessage]) -> AsyncIterator[StreamChunk]:
            raise LLMAuthError("The AI service rejected the API key. Check backend/.env.")
            yield  # pragma: no cover

    cfg = make_test_settings(tmp_path / "auth.db")
    app = create_app(settings=cfg, llm_provider=AuthFailProvider())
    client = TestClient(app)

    token = client.post("/api/session").json()["token"]
    res = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"client_message_id": "auth-1", "message": "hello"},
    )
    assert res.status_code == 200
    assert '"code": "auth_failed"' in res.text
    assert "backend/.env" not in res.text
    assert "API key" not in res.text


# --- 5. Daily cap persistence across restart ---


def test_global_daily_cap_survives_restart(tmp_path):
    from tests.conftest import MockLLMProvider

    db_path = tmp_path / "shared_cap.db"
    cfg1 = make_test_settings(db_path, GLOBAL_DAILY_REQUEST_CAP=2, RATE_LIMIT_PER_MIN=100)
    app1 = create_app(settings=cfg1, llm_provider=MockLLMProvider())
    client1 = TestClient(app1)
    token1 = client1.post("/api/session").json()["token"]

    r1 = client1.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token1}"},
        json={"client_message_id": "cap-1", "message": "one"},
    )
    assert r1.status_code == 200

    # Simulate restart: brand-new app instance pointing to the same DB
    cfg2 = make_test_settings(db_path, GLOBAL_DAILY_REQUEST_CAP=2, RATE_LIMIT_PER_MIN=100)
    app2 = create_app(settings=cfg2, llm_provider=MockLLMProvider())
    client2 = TestClient(app2)

    r2 = client2.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token1}"},
        json={"client_message_id": "cap-2", "message": "two"},
    )
    assert r2.status_code == 200

    # 3rd request on a 3rd restarted instance must be rejected with 429
    cfg3 = make_test_settings(db_path, GLOBAL_DAILY_REQUEST_CAP=2, RATE_LIMIT_PER_MIN=100)
    app3 = create_app(settings=cfg3, llm_provider=MockLLMProvider())
    client3 = TestClient(app3)
    r3 = client3.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token1}"},
        json={"client_message_id": "cap-3", "message": "three"},
    )
    assert r3.status_code == 429


# --- 6. Shared DB path & fresh clone auto-migration ---


def test_app_and_alembic_resolve_same_absolute_sqlite_path_from_other_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", "sqlite:///./data/dmax_support.db")
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.FAKEKEY12345678901234567890")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
    monkeypatch.setenv("SESSION_SECRET", "s" * 32)

    cfg = Settings(_env_file=str(tmp_path / "nonexistent.env"))
    expected = f"sqlite:///{(BACKEND_DIR / 'data' / 'dmax_support.db').resolve().as_posix()}"
    assert cfg.DATABASE_URL == expected
    assert get_database_url(tmp_path / "nonexistent.env") == expected
    assert resolve_database_url("sqlite:///data/dmax_support.db") == expected

    # Verify alembic.ini default also resolves to the exact same path
    alembic_cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    assert resolve_database_url(alembic_cfg.get_main_option("sqlalchemy.url") or "") == expected


def test_fresh_clone_without_data_folder_auto_migrates(tmp_path):
    from tests.conftest import MockLLMProvider

    fresh_db = tmp_path / "fresh_data" / "nested" / "dmax_support.db"
    assert not fresh_db.parent.exists()

    cfg = make_test_settings(fresh_db)
    app = create_app(settings=cfg, llm_provider=MockLLMProvider())
    client = TestClient(app)

    res = client.post("/api/session")
    assert res.status_code == 200
    assert fresh_db.exists()


def test_startup_upgrades_db_from_older_revision(tmp_path, monkeypatch):
    from alembic import command
    from alembic.runtime.migration import MigrationContext
    from alembic.script import ScriptDirectory
    from sqlalchemy import create_engine, inspect

    from tests.conftest import MockLLMProvider

    db_path = tmp_path / "older_rev.db"
    cfg = make_test_settings(db_path)

    alembic_cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", cfg.DATABASE_URL)

    # Start with a DB stamped at base (older than head)
    command.stamp(alembic_cfg, "base")
    head_rev = ScriptDirectory.from_config(alembic_cfg).get_current_head()
    assert head_rev is not None

    engine = create_engine(cfg.DATABASE_URL, future=True)
    with engine.connect() as conn:
        assert MigrationContext.configure(conn).get_current_revision() is None
    engine.dispose()

    # App startup must upgrade the DB to head
    create_app(settings=cfg, llm_provider=MockLLMProvider())

    engine = create_engine(cfg.DATABASE_URL, future=True)
    with engine.connect() as conn:
        assert MigrationContext.configure(conn).get_current_revision() == head_rev
    assert inspect(engine).has_table("sessions")
    engine.dispose()

    # Subsequent startup on already-migrated DB must still invoke upgrade("head") idempotently
    upgrade_calls: list[str] = []
    real_upgrade = command.upgrade

    def spy_upgrade(config_obj, revision, *args, **kwargs):
        upgrade_calls.append(revision)
        return real_upgrade(config_obj, revision, *args, **kwargs)

    monkeypatch.setattr(command, "upgrade", spy_upgrade)
    create_app(settings=cfg, llm_provider=MockLLMProvider())
    assert upgrade_calls == ["head"]


def test_startup_logs_traffic_limits_and_default_reminder(tmp_path):
    import logging

    from tests.conftest import MockLLMProvider

    captured: list[str] = []

    class ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(self.format(record))

    app_logger = logging.getLogger("app.main")
    prev_level = app_logger.level
    app_logger.setLevel(logging.INFO)
    handler = ListHandler()
    app_logger.addHandler(handler)
    try:
        # 1. Default limits: logs values and reminder
        cfg_default = make_test_settings(
            tmp_path / "default_limits.db", RATE_LIMIT_PER_MIN=15, GLOBAL_DAILY_REQUEST_CAP=500
        )
        create_app(settings=cfg_default, llm_provider=MockLLMProvider())
        default_msgs = [m for m in captured if "Startup traffic config:" in m]
        assert len(default_msgs) == 1
        assert "GLOBAL_DAILY_REQUEST_CAP=500" in default_msgs[0]
        assert "RATE_LIMIT_PER_MIN=15" in default_msgs[0]
        assert "default" in default_msgs[0].lower()
        assert cfg_default.GEMINI_API_KEY not in default_msgs[0]
        assert cfg_default.SESSION_SECRET not in default_msgs[0]

        captured.clear()

        # 2. Custom limits: logs values without default reminder
        cfg_custom = make_test_settings(
            tmp_path / "custom_limits.db", RATE_LIMIT_PER_MIN=30, GLOBAL_DAILY_REQUEST_CAP=250
        )
        create_app(settings=cfg_custom, llm_provider=MockLLMProvider())
        custom_msgs = [m for m in captured if "Startup traffic config:" in m]
        assert len(custom_msgs) == 1
        assert "GLOBAL_DAILY_REQUEST_CAP=250" in custom_msgs[0]
        assert "RATE_LIMIT_PER_MIN=30" in custom_msgs[0]
        assert "reminder" not in custom_msgs[0].lower()
        assert cfg_custom.GEMINI_API_KEY not in custom_msgs[0]
        assert cfg_custom.SESSION_SECRET not in custom_msgs[0]
    finally:
        app_logger.removeHandler(handler)
        app_logger.setLevel(prev_level)


def test_support_v3_prompt_loads_and_contains_canary_placeholder():
    from app.prompts import load_system_prompt

    v3_path = BACKEND_DIR / "prompts" / "support_v3.md"
    assert v3_path.exists()
    raw = v3_path.read_text(encoding="utf-8")
    assert "{{CANARY}}" in raw
    assert "I don't have access to that information right now." in raw

    rendered = load_system_prompt(
        app_name="DMax Assistant",
        company_name="DMax",
        canary="CANARY-UNITTEST01",
    )
    assert "CANARY-UNITTEST01" in rendered
    assert "120 words" in rendered
    assert "DMax Assistant" in rendered


# --- 7. Secret scan script & .env.example check ---


def test_env_example_has_no_secret_values():
    env_example = BACKEND_DIR / ".env.example"
    assert env_example.exists()
    values: dict[str, str] = {}
    for line in env_example.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        values[k.strip()] = v.strip()

    assert values.get("GEMINI_API_KEY", "") == ""
    assert values.get("SESSION_SECRET", "") == ""


def test_check_no_secrets_script_detects_and_redacts():
    repo_root = BACKEND_DIR.parent
    script_path = repo_root / "scripts" / "check_no_secrets.py"
    assert script_path.exists()

    # Import and unit-test text_has_secret without printing any real secret
    sys.path.insert(0, str(repo_root / "scripts"))
    import check_no_secrets  # type: ignore[import-not-found]

    real_looking_aiza = "AIzaSy" + "TestOnly9876543210abcdef"
    real_looking_aq = "AQ.Ab8RN6" + "TestOnly9876543210_.-xyz"
    fake_aq = "AQ.FAKEKEY12345678901234567890"
    exact_secret = "MY_EXACT_ENV_SECRET_VALUE_12345"

    assert check_no_secrets.text_has_secret(real_looking_aiza, []) is True
    assert check_no_secrets.text_has_secret(real_looking_aq, []) is True
    assert check_no_secrets.text_has_secret(f"secret={exact_secret}", [exact_secret]) is True
    assert check_no_secrets.text_has_secret(fake_aq, []) is False
    assert check_no_secrets.text_has_secret("clean text", [exact_secret]) is False

    # Also run the CLI script against the repo and verify output has only filename: True/False
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for line in proc.stdout.strip().splitlines():
        assert line.endswith(": False")
