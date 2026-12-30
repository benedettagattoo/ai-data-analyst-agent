"""Groq implementation of the provider-independent ``LLMClient`` interface."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

from .client import LLMClient
from .config import GroqConfig, load_groq_config
from .exceptions import (
    AIAuthenticationError,
    AIClientError,
    AIConnectionError,
    AIInvalidRequestError,
    AIMalformedResponseError,
    AIProviderError,
    AIRateLimitError,
    AITimeoutError,
    redact_secrets,
)
from .schemas import (
    ChatMessage,
    LLMRequest,
    LLMResponse,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)

# Bounded requests protect free-tier quotas; SDK retries are disabled below.
MAX_TIMEOUT_SECONDS = 120.0
MAX_COMPLETION_TOKENS = 4096

VALID_TOOL_CALL_TYPES = frozenset({"function"})


class GroqClient:
    """Chat completion client backed by the official ``groq`` Python SDK.

    Constructing the client does not make an API call. Credentials are loaded
    lazily only when ``config`` is omitted.
    """

    def __init__(self, config: GroqConfig | None = None, *, client: Any | None = None) -> None:
        self._config = config if config is not None else load_groq_config()
        self._client = client if client is not None else self._build_sdk_client(self._config)

    @staticmethod
    def _build_sdk_client(config: GroqConfig) -> Any:
        from groq import Groq

        # max_retries=0 avoids automatic retry loops that consume free-tier quota.
        return Groq(
            api_key=config.api_key,
            timeout=config.timeout_seconds,
            max_retries=0,
        )

    @property
    def model(self) -> str:
        return self._config.model

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Send one bounded chat completion request and return a structured response."""
        kwargs = self._build_request_kwargs(request)
        started = time.monotonic()
        try:
            raw_response = self._client.chat.completions.create(**kwargs)
        except AIClientError:
            raise
        except Exception as exc:
            raise _translate_error(exc, self._config.api_key) from None
        duration = max(0.0, time.monotonic() - started)
        return _parse_response(raw_response, self._config.model, duration)

    def _build_request_kwargs(self, request: LLMRequest) -> dict[str, Any]:
        if not isinstance(request, LLMRequest):
            raise AIInvalidRequestError("A structured LLMRequest is required.")

        max_tokens = (
            request.max_completion_tokens
            if request.max_completion_tokens is not None
            else self._config.max_completion_tokens
        )
        if (
            not isinstance(max_tokens, int)
            or isinstance(max_tokens, bool)
            or not (0 < max_tokens <= MAX_COMPLETION_TOKENS)
        ):
            raise AIInvalidRequestError(
                f"max_completion_tokens must be an integer between 1 and {MAX_COMPLETION_TOKENS}."
            )

        timeout = (
            request.timeout_seconds
            if request.timeout_seconds is not None
            else self._config.timeout_seconds
        )
        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or not (0 < timeout <= MAX_TIMEOUT_SECONDS)
        ):
            raise AIInvalidRequestError(
                f"timeout_seconds must be a number between 0 and {MAX_TIMEOUT_SECONDS}."
            )

        temperature = request.temperature
        if temperature is not None and (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or not (0.0 <= temperature <= 2.0)
        ):
            raise AIInvalidRequestError("temperature must be a number between 0 and 2.")

        messages = _build_messages(request.messages)
        if not messages:
            raise AIInvalidRequestError("At least one message is required.")

        kwargs: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "max_completion_tokens": max_tokens,
            "timeout": float(timeout),
            "stream": False,
        }
        if request.tools:
            kwargs["tools"] = [_serialize_tool_definition(tool) for tool in request.tools]
        if temperature is not None:
            # Only sent when explicitly requested; some Groq models reject temperature.
            kwargs["temperature"] = float(temperature)
        return kwargs


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read a field from either an SDK object or a mapping."""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _serialize_tool_call(tool_call: ToolCall) -> dict[str, Any]:
    if tool_call.type not in VALID_TOOL_CALL_TYPES:
        raise AIInvalidRequestError("Only function tool calls are supported.")
    if (
        not isinstance(tool_call.id, str)
        or not tool_call.id
        or not isinstance(tool_call.name, str)
        or not tool_call.name
        or not isinstance(tool_call.arguments, str)
    ):
        raise AIInvalidRequestError("Assistant tool calls require id, name and string arguments.")
    return {
        "id": tool_call.id,
        "type": "function",
        "function": {"name": tool_call.name, "arguments": tool_call.arguments},
    }


def _build_messages(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for message in messages:
        role = message.role
        if role in ("system", "user"):
            if not isinstance(message.content, str):
                raise AIInvalidRequestError(f"A {role} message must have string content.")
            payload.append({"role": role, "content": message.content})
        elif role == "assistant":
            item: dict[str, Any] = {"role": "assistant", "content": message.content}
            if message.tool_calls:
                item["tool_calls"] = [_serialize_tool_call(tc) for tc in message.tool_calls]
            payload.append(item)
        elif role == "tool":
            if not isinstance(message.content, str):
                raise AIInvalidRequestError("A tool message must have string content.")
            if not isinstance(message.tool_call_id, str) or not message.tool_call_id:
                raise AIInvalidRequestError("A tool message must include tool_call_id.")
            payload.append(
                {
                    "role": "tool",
                    "content": message.content,
                    "tool_call_id": message.tool_call_id,
                }
            )
        else:
            raise AIInvalidRequestError(f"Unsupported message role: {role!r}")
    return payload


def _serialize_tool_definition(tool: ToolDefinition) -> dict[str, Any]:
    if not isinstance(tool.name, str) or not tool.name:
        raise AIInvalidRequestError("Tool definitions require a non-empty name.")
    if not isinstance(tool.parameters, Mapping):
        raise AIInvalidRequestError("Tool definition parameters must be a mapping.")
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description if isinstance(tool.description, str) else "",
            "parameters": dict(tool.parameters),
        },
    }


def _translate_error(exc: Exception, api_key: str) -> AIClientError:
    """Map Groq SDK exceptions to controlled, credential-free exceptions."""
    from groq import (
        APIConnectionError,
        APIStatusError,
        APITimeoutError,
        AuthenticationError,
        BadRequestError,
        NotFoundError,
        PermissionDeniedError,
        RateLimitError,
        UnprocessableEntityError,
    )

    if isinstance(exc, (APITimeoutError, TimeoutError)):
        return AITimeoutError("Groq request timed out. Wait before trying again.")
    if isinstance(exc, APIConnectionError):
        return AIConnectionError("Could not connect to Groq. Check network connectivity.")
    if isinstance(exc, RateLimitError):
        retry_after = _parse_retry_after(exc)
        message = "Groq rate limit or free-tier quota exceeded. Wait before making another request."
        if retry_after is not None:
            message += f" Retry after {retry_after:g} seconds."
        return AIRateLimitError(message, retry_after_seconds=retry_after)
    if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
        return AIAuthenticationError(
            "Groq authentication failed. Check GROQ_API_KEY and access to the configured model."
        )
    if isinstance(exc, (BadRequestError, UnprocessableEntityError, NotFoundError)):
        status = _field(exc, "status_code")
        if isinstance(exc, NotFoundError) or status == 404:
            return AIInvalidRequestError("Groq rejected the model identifier. Check GROQ_MODEL.")
        return AIInvalidRequestError(
            "Groq rejected the request. Check the messages, tools and request parameters."
        )
    if isinstance(exc, APIStatusError):
        status = _field(exc, "status_code")
        suffix = f" (HTTP {status})" if isinstance(status, int) else ""
        return AIProviderError(f"Groq returned an unexpected server error{suffix}.")
    # Never include provider exception text or response bodies, which may hold
    # credentials or sensitive payloads; only a redacted error class name is safe.
    error_type = redact_secrets(type(exc).__name__, (api_key,))[:80]
    return AIProviderError(f"Unexpected Groq provider error ({error_type}).")


def _parse_retry_after(exc: Any) -> float | None:
    """Read only safe numeric retry-after headers from a rate-limit response."""
    response = _field(exc, "response")
    headers = _field(response, "headers")
    if not isinstance(headers, Mapping):
        get_header = getattr(headers, "get", None)
        if not callable(get_header):
            return None

        def read(name: str) -> Any:
            return get_header(name)

    else:
        read = headers.get

    def seconds(raw: Any, *, millis: bool = False) -> float | None:
        try:
            value = float(str(raw).strip().rstrip("s"))
        except (TypeError, ValueError):
            return None
        if millis:
            value /= 1000.0
        if value < 0 or value > 86400 or value != value or value in (float("inf"), float("-inf")):
            return None
        return value

    for name, millis in (
        ("retry-after-ms", True),
        ("retry-after", False),
        ("x-ratelimit-reset-requests", False),
    ):
        candidate = seconds(read(name), millis=millis)
        if candidate is not None:
            return candidate
    return None


def _optional_non_negative_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _parse_tool_call(raw: Any) -> ToolCall:
    call_id = _field(raw, "id")
    function = _field(raw, "function")
    name = _field(function, "name")
    arguments = _field(function, "arguments")
    if (
        not isinstance(call_id, str)
        or not call_id
        or not isinstance(name, str)
        or not name
        or not isinstance(arguments, str)
    ):
        raise AIMalformedResponseError("Groq response contains a malformed tool call.")
    return ToolCall(id=call_id, name=name, arguments=arguments)


def _parse_response(raw: Any, configured_model: str, duration: float) -> LLMResponse:
    choices = _field(raw, "choices")
    if not isinstance(choices, (list, tuple)) or not choices:
        raise AIMalformedResponseError("Groq response did not contain any choices.")

    message = _field(choices[0], "message")
    if message is None or isinstance(message, (str, bytes, list, tuple)):
        raise AIMalformedResponseError("Groq response choice did not contain a message object.")

    content = _field(message, "content")
    if content is not None and not isinstance(content, str):
        raise AIMalformedResponseError("Groq response message content is not a string.")

    raw_tool_calls = _field(message, "tool_calls")
    if raw_tool_calls is None:
        tool_calls: tuple[ToolCall, ...] = ()
    elif isinstance(raw_tool_calls, (list, tuple)):
        tool_calls = tuple(_parse_tool_call(tc) for tc in raw_tool_calls)
    else:
        raise AIMalformedResponseError("Groq response tool_calls field is not a list.")

    finish_reason = _field(choices[0], "finish_reason")
    model = _field(raw, "model")
    raw_usage = _field(raw, "usage")
    usage: TokenUsage | None = None
    if raw_usage is not None:
        usage = TokenUsage(
            prompt_tokens=_optional_non_negative_int(_field(raw_usage, "prompt_tokens")),
            completion_tokens=_optional_non_negative_int(_field(raw_usage, "completion_tokens")),
            total_tokens=_optional_non_negative_int(_field(raw_usage, "total_tokens")),
        )

    return LLMResponse(
        content=content,
        tool_calls=tool_calls,
        model=model if isinstance(model, str) and model else configured_model,
        finish_reason=finish_reason if isinstance(finish_reason, str) else None,
        duration_seconds=duration,
        usage=usage,
    )
