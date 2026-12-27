"""Configuration for the Groq LLM provider.

Credentials are read on demand (never at import time) from environment
variables first and from a local ``.env`` file second. This module is
independent of Streamlit and does not mutate ``os.environ``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

from .exceptions import AIConfigurationError

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_COMPLETION_TOKENS = 1024

API_KEY_VAR = "GROQ_API_KEY"
MODEL_VAR = "GROQ_MODEL"
DEFAULT_ENV_FILENAME = ".env"


@dataclass(frozen=True, slots=True)
class GroqConfig:
    """Validated configuration required to construct a Groq client."""

    api_key: str
    model: str = DEFAULT_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS

    def __post_init__(self) -> None:
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise AIConfigurationError(
                "GROQ_API_KEY is not configured. Set it in the environment or in a local .env file."
            )
        if not isinstance(self.model, str) or not self.model.strip():
            raise AIConfigurationError("GROQ_MODEL must be a non-empty model identifier.")
        if not isinstance(self.timeout_seconds, (int, float)) or self.timeout_seconds <= 0:
            raise AIConfigurationError("Groq timeout_seconds must be a positive number.")
        if (
            not isinstance(self.max_completion_tokens, int)
            or isinstance(self.max_completion_tokens, bool)
            or self.max_completion_tokens <= 0
        ):
            raise AIConfigurationError("Groq max_completion_tokens must be a positive integer.")


def load_groq_config(
    *,
    env_file: str | Path | None = None,
) -> GroqConfig:
    """Load Groq configuration from environment variables and a local ``.env`` file.

    ``env_file`` defaults to ``.env`` in the current working directory. An
    explicit path is read directly (no ancestor search). Environment variables
    always take precedence over values in the file. Missing credentials raise
    :class:`AIConfigurationError` only when this function is called.
    """
    dotenv_path = Path(env_file) if env_file is not None else Path.cwd() / DEFAULT_ENV_FILENAME
    try:
        file_values = dotenv_values(dotenv_path)
    except (OSError, UnicodeError, ValueError) as exc:
        raise AIConfigurationError(
            "Could not read local .env configuration. Check the file encoding and permissions."
        ) from None

    if API_KEY_VAR in os.environ:
        api_key = os.environ[API_KEY_VAR].strip()
    else:
        api_key = str(file_values.get(API_KEY_VAR) or "").strip()

    if not api_key:
        raise AIConfigurationError(
            "GROQ_API_KEY is not configured. Set it in the environment or in a local .env file."
        )

    if MODEL_VAR in os.environ:
        model = os.environ[MODEL_VAR].strip() or DEFAULT_MODEL
    else:
        model = str(file_values.get(MODEL_VAR) or "").strip() or DEFAULT_MODEL

    return GroqConfig(api_key=api_key, model=model)
