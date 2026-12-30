"""Controlled exceptions and secret redaction for the AI client.

All exceptions raised by this package carry user-facing messages that never
include API credentials or raw provider response payloads.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_FULL_SECRET_RE = re.compile(r"(?i)\b(?:gsk|sk)[-_][A-Za-z0-9_-]{6,}\b")
_PREFIX_SECRET_RE = re.compile(
    r"(?i)(\bBearer\s+|\bapi[_-]?key\s*[:=]\s*['\"]?)([A-Za-z0-9._~+/=-]{4,})"
)


def redact_secrets(text: str, secrets: Iterable[str] = ()) -> str:
    """Replace known secrets and credential-like tokens with ``[REDACTED]``."""
    result = "" if text is None else str(text)
    for secret in secrets:
        if isinstance(secret, str) and len(secret) >= 4:
            result = result.replace(secret, "[REDACTED]")
    result = _FULL_SECRET_RE.sub("[REDACTED]", result)
    return _PREFIX_SECRET_RE.sub(r"\1[REDACTED]", result)


class AIClientError(RuntimeError):
    """Base error for controlled AI client failures."""

    code = "AI_ERROR"


class AIConfigurationError(AIClientError):
    """Required AI configuration is missing or invalid."""

    code = "CONFIGURATION"


class AIAuthenticationError(AIClientError):
    """Provider rejected the credentials or denied access."""

    code = "AUTHENTICATION"


class AIRateLimitError(AIClientError):
    """Provider rate limit or quota was exceeded."""

    code = "RATE_LIMIT"

    def __init__(
        self,
        message: str = "Groq rate limit or free-tier quota exceeded. Wait before making another request.",
        *,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class AITimeoutError(AIClientError):
    """Provider request timed out."""

    code = "TIMEOUT"


class AIConnectionError(AIClientError):
    """Could not connect to the provider."""

    code = "CONNECTION"


class AIInvalidRequestError(AIClientError):
    """Request was invalid (including an invalid model name)."""

    code = "INVALID_REQUEST"


class AIProviderError(AIClientError):
    """Unexpected provider or server-side error."""

    code = "PROVIDER_ERROR"


class AIMalformedResponseError(AIClientError):
    """Provider response did not match the expected structure."""

    code = "MALFORMED_RESPONSE"
