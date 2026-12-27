"""Unit tests for AI configuration loading and secret redaction."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.ai import (
    AIConfigurationError,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    GroqConfig,
    load_groq_config,
    redact_secrets,
)
from src.data_loader import load_csv
from src.sql_engine import SqlQueryRequest, execute_query, get_schema
from tests.conftest import FAKE_API_KEY, FAKE_MODEL

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.usefixtures("isolated_ai_env")
def test_load_config_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", FAKE_API_KEY)
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")

    config = load_groq_config()

    assert config.api_key == FAKE_API_KEY
    assert config.model == "openai/gpt-oss-20b"
    assert config.timeout_seconds == DEFAULT_TIMEOUT_SECONDS


@pytest.mark.usefixtures("isolated_ai_env")
def test_load_config_from_dotenv(isolated_ai_env: Path) -> None:
    (isolated_ai_env / ".env").write_text(
        f"GROQ_API_KEY={FAKE_API_KEY}\nGROQ_MODEL={FAKE_MODEL}\n", encoding="utf-8"
    )

    config = load_groq_config()

    assert config.api_key == FAKE_API_KEY
    assert config.model == FAKE_MODEL


@pytest.mark.usefixtures("isolated_ai_env")
def test_default_model_when_only_key_is_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", FAKE_API_KEY)

    assert load_groq_config().model == DEFAULT_MODEL == "openai/gpt-oss-120b"


@pytest.mark.usefixtures("isolated_ai_env")
def test_environment_variables_take_precedence_over_dotenv(
    isolated_ai_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (isolated_ai_env / ".env").write_text(
        "GROQ_API_KEY=gsk_dotenv_fake_key_1111111111\nGROQ_MODEL=dotenv/fake-model\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GROQ_API_KEY", FAKE_API_KEY)
    monkeypatch.setenv("GROQ_MODEL", "env/fake-model")

    config = load_groq_config()

    assert config.api_key == FAKE_API_KEY
    assert config.model == "env/fake-model"


@pytest.mark.usefixtures("isolated_ai_env")
def test_blank_environment_model_overrides_dotenv_model(
    isolated_ai_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (isolated_ai_env / ".env").write_text(
        f"GROQ_API_KEY={FAKE_API_KEY}\nGROQ_MODEL=dotenv/fake-model\n", encoding="utf-8"
    )
    monkeypatch.setenv("GROQ_MODEL", "")

    assert load_groq_config().model == DEFAULT_MODEL


@pytest.mark.usefixtures("isolated_ai_env")
def test_missing_credentials_raise_controlled_error() -> None:
    with pytest.raises(AIConfigurationError, match="GROQ_API_KEY") as exc_info:
        load_groq_config()
    assert FAKE_API_KEY not in str(exc_info.value)


@pytest.mark.usefixtures("isolated_ai_env")
def test_empty_dotenv_credential_raises_controlled_error(isolated_ai_env: Path) -> None:
    (isolated_ai_env / ".env").write_text(
        "GROQ_API_KEY=\nGROQ_MODEL=openai/gpt-oss-120b\n", encoding="utf-8"
    )

    with pytest.raises(AIConfigurationError, match="GROQ_API_KEY"):
        load_groq_config()


@pytest.mark.usefixtures("isolated_ai_env")
def test_explicit_env_file(isolated_ai_env: Path) -> None:
    custom = isolated_ai_env / "local.env"
    custom.write_text(f"GROQ_API_KEY={FAKE_API_KEY}\n", encoding="utf-8")

    config = load_groq_config(env_file=custom)

    assert config.api_key == FAKE_API_KEY
    assert config.model == DEFAULT_MODEL


@pytest.mark.parametrize(
    "kwargs",
    [
        {"api_key": ""},
        {"api_key": "   "},
        {"api_key": FAKE_API_KEY, "model": "  "},
        {"api_key": FAKE_API_KEY, "timeout_seconds": 0},
        {"api_key": FAKE_API_KEY, "max_completion_tokens": -1},
    ],
)
def test_groq_config_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(AIConfigurationError):
        GroqConfig(**kwargs)  # type: ignore[arg-type]


def test_env_example_has_empty_credentials_and_default_model() -> None:
    content = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "GROQ_API_KEY=\n" in content
    assert f"GROQ_MODEL={DEFAULT_MODEL}" in content
    assert "gsk_" not in content


def test_redact_secrets() -> None:
    secret = "gsk_live_secret_value_9876543210"
    message = (
        f"Authorization: Bearer {secret} | api_key={secret} | "
        "sk-another-token-123456 | key=" + FAKE_API_KEY
    )

    redacted = redact_secrets(message, (secret, FAKE_API_KEY))

    assert secret not in redacted
    assert FAKE_API_KEY not in redacted
    assert "sk-another-token-123456" not in redacted
    assert "[REDACTED]" in redacted
    assert "Bearer" in redacted


def test_no_api_calls_or_credentials_at_import_time() -> None:
    script = """
import socket
def blocked(*args, **kwargs):
    raise AssertionError("network access attempted at import time")
socket.socket.connect = blocked
import groq
def no_sdk_client(*args, **kwargs):
    raise AssertionError("Groq SDK client constructed at import time")
groq.Groq = no_sdk_client
import src.ai
import src.ai.groq_client
import src.ai.config
print("IMPORT_OK")
"""
    env = os.environ.copy()
    env["GROQ_API_KEY"] = FAKE_API_KEY
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "IMPORT_OK" in result.stdout


@pytest.mark.usefixtures("isolated_ai_env")
def test_existing_application_features_work_without_credentials() -> None:
    df = load_csv(io.StringIO("country,revenue\nDE,10\nFR,20\nDE,30\n"))
    schema = get_schema(df)
    result = execute_query(
        df,
        SqlQueryRequest(sql="SELECT country, SUM(revenue) AS total FROM dataset GROUP BY country"),
    )

    assert schema.row_count == 3
    assert result.ok
    assert result.row_count == 2
