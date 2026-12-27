"""Shared test fixtures."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

FAKE_API_KEY = "gsk_test_fake_key_000000000000000000"
FAKE_MODEL = "openai/gpt-oss-120b"


@pytest.fixture
def isolated_ai_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep AI tests away from real credentials, real .env files and the network."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    def _blocked_connect(self, *args, **kwargs):  # noqa: ANN001, ANN202, ARG001
        raise AssertionError("Network access is disabled in AI unit tests.")

    monkeypatch.setattr(socket.socket, "connect", _blocked_connect)

    from src.ai import config as ai_config

    real_dotenv_values = ai_config.dotenv_values

    def _guarded_dotenv_values(dotenv_path=None, *args, **kwargs):  # noqa: ANN001, ANN202
        resolved = Path(dotenv_path).resolve() if dotenv_path is not None else (tmp_path / ".env").resolve()
        assert resolved.parent == tmp_path.resolve(), "AI tests must not read .env outside tmp_path"
        return real_dotenv_values(resolved, *args, **kwargs)

    monkeypatch.setattr(ai_config, "dotenv_values", _guarded_dotenv_values)
    return tmp_path
