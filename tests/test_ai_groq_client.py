"""Unit tests for the Groq LLM client using mocked SDK responses and exceptions."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest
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
from groq.types.chat.chat_completion import ChatCompletion, Choice
from groq.types.chat.chat_completion_message import ChatCompletionMessage
from groq.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
    Function,
)
from groq.types.completion_usage import CompletionUsage

from src.ai import (
    AIAuthenticationError,
    AIConfigurationError,
    AIConnectionError,
    AIInvalidRequestError,
    AIMalformedResponseError,
    AIProviderError,
    AIRateLimitError,
    AITimeoutError,
    ChatMessage,
    DEFAULT_MODEL,
    GroqClient,
    GroqConfig,
    LLMClient,
    LLMRequest,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)
from tests.conftest import FAKE_API_KEY

REQUEST_URL = "https://api.groq.com/openai/v1/chat/completions"


class FakeCompletions:
    def __init__(self, response: Any = None, error: BaseException | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeGroqSDK:
    def __init__(self, response: Any = None, error: BaseException | None = None) -> None:
        self.completions = FakeCompletions(response, error)
        self.chat = SimpleNamespace(completions=self.completions)

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self.completions.calls


def make_tool_call(
    call_id: str = "call_1", name: str = "run_sql", arguments: str = '{"sql": "SELECT 1"}'
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=arguments),
    )


def make_completion(
    *,
    content: str | None = "Hello from Groq",
    tool_calls: list[ChatCompletionMessageToolCall] | None = None,
    usage: Any = None,
    model: str = DEFAULT_MODEL,
    finish_reason: str = "stop",
) -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-fake",
        choices=[
            Choice(
                finish_reason=finish_reason,  # type: ignore[arg-type]
                index=0,
                message=ChatCompletionMessage(
                    role="assistant", content=content, tool_calls=tool_calls
                ),
            )
        ],
        created=0,
        model=model,
        object="chat.completion",
        usage=usage,
    )


def make_usage(prompt_tokens: int = 12, completion_tokens: int = 5, total_tokens: int = 17) -> CompletionUsage:
    return CompletionUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


def make_status_error(exc_type: type[APIStatusError], status_code: int, message: str = "provider error"):
    request = httpx.Request("POST", REQUEST_URL)
    response = httpx.Response(status_code, request=request, json={"error": "sensitive provider payload"})
    return exc_type(message, response=response, body=None)


def make_client(response: Any = None, error: BaseException | None = None) -> tuple[GroqClient, FakeGroqSDK]:
    sdk = FakeGroqSDK(response, error)
    config = GroqConfig(api_key=FAKE_API_KEY, model=DEFAULT_MODEL)
    return GroqClient(config, client=sdk), sdk


@pytest.mark.usefixtures("isolated_ai_env")
def test_client_satisfies_provider_independent_protocol() -> None:
    client, _ = make_client(make_completion())
    assert isinstance(client, LLMClient)


@pytest.mark.usefixtures("isolated_ai_env")
def test_sdk_client_is_created_with_retries_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    import groq

    created: dict[str, Any] = {}

    def fake_groq(**kwargs: Any) -> object:
        created.update(kwargs)
        return object()

    monkeypatch.setattr(groq, "Groq", fake_groq)
    config = GroqConfig(api_key=FAKE_API_KEY, timeout_seconds=12.5)
    GroqClient(config)

    assert created["api_key"] == FAKE_API_KEY
    assert created["timeout"] == 12.5
    assert created["max_retries"] == 0


@pytest.mark.usefixtures("isolated_ai_env")
def test_config_is_loaded_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(AIConfigurationError, match="GROQ_API_KEY"):
        GroqClient()

    monkeypatch.setenv("GROQ_API_KEY", FAKE_API_KEY)
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    client, _ = make_client(make_completion(model="openai/gpt-oss-20b"))
    assert client.model == DEFAULT_MODEL

    from src.ai import GroqClient as RealGroqClient

    monkeypatch.setattr(RealGroqClient, "_build_sdk_client", staticmethod(lambda cfg: FakeGroqSDK()))
    lazy_client = RealGroqClient()
    assert lazy_client.model == "openai/gpt-oss-20b"


@pytest.mark.usefixtures("isolated_ai_env")
def test_successful_text_response() -> None:
    response = make_completion(content="Revenue grew 12%.", usage=make_usage())
    client, sdk = make_client(response)

    result = client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Summarize")]))

    assert result.content == "Revenue grew 12%."
    assert result.tool_calls == ()
    assert result.model == DEFAULT_MODEL
    assert result.finish_reason == "stop"
    assert isinstance(result.duration_seconds, float) and result.duration_seconds >= 0
    assert result.usage == TokenUsage(prompt_tokens=12, completion_tokens=5, total_tokens=17)
    assert sdk.calls[0]["messages"] == [{"role": "user", "content": "Summarize"}]
    assert sdk.calls[0]["model"] == DEFAULT_MODEL
    assert sdk.calls[0]["timeout"] == 30.0
    assert sdk.calls[0]["max_completion_tokens"] == 1024
    assert sdk.calls[0]["stream"] is False
    assert "temperature" not in sdk.calls[0]
    assert "tools" not in sdk.calls[0]


@pytest.mark.usefixtures("isolated_ai_env")
def test_message_serialization_for_all_roles() -> None:
    client, sdk = make_client(make_completion())
    request = LLMRequest(
        messages=[
            ChatMessage(role="system", content="You are a data analyst."),
            ChatMessage(role="user", content="What is the total?"),
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=(ToolCall(id="call_9", name="run_sql", arguments='{"sql":"SELECT SUM(x) FROM dataset"}'),),
            ),
            ChatMessage(role="tool", content='{"rows": [[42]]}', tool_call_id="call_9"),
        ]
    )

    client.complete(request)

    assert sdk.calls[0]["messages"] == [
        {"role": "system", "content": "You are a data analyst."},
        {"role": "user", "content": "What is the total?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_9",
                    "type": "function",
                    "function": {"name": "run_sql", "arguments": '{"sql":"SELECT SUM(x) FROM dataset"}'},
                }
            ],
        },
        {"role": "tool", "content": '{"rows": [[42]]}', "tool_call_id": "call_9"},
    ]


@pytest.mark.usefixtures("isolated_ai_env")
def test_tool_definitions_and_optional_temperature() -> None:
    client, sdk = make_client(make_completion())
    tool = ToolDefinition(
        name="run_sql",
        description="Run a read-only SELECT query.",
        parameters={"type": "object", "properties": {"sql": {"type": "string"}}},
    )

    client.complete(
        LLMRequest(
            messages=[ChatMessage(role="user", content="Total revenue?")],
            tools=[tool],
            temperature=0.2,
        )
    )

    assert sdk.calls[0]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "run_sql",
                "description": "Run a read-only SELECT query.",
                "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}},
            },
        }
    ]
    assert sdk.calls[0]["temperature"] == 0.2


@pytest.mark.usefixtures("isolated_ai_env")
def test_request_overrides_token_limit_and_timeout() -> None:
    client, sdk = make_client(make_completion())

    client.complete(
        LLMRequest(
            messages=[ChatMessage(role="user", content="Hi")],
            max_completion_tokens=64,
            timeout_seconds=7.5,
        )
    )

    assert sdk.calls[0]["max_completion_tokens"] == 64
    assert sdk.calls[0]["timeout"] == 7.5


@pytest.mark.usefixtures("isolated_ai_env")
def test_tool_call_response_preserves_ids_names_and_arguments() -> None:
    raw_call = make_tool_call("call_abc", "run_sql", '{"sql": "SELECT 1"}')
    client, _ = make_client(
        make_completion(content=None, tool_calls=[raw_call], finish_reason="tool_calls")
    )

    result = client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Query")]))

    assert result.content is None
    assert result.finish_reason == "tool_calls"
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].id == "call_abc"
    assert result.tool_calls[0].name == "run_sql"
    assert result.tool_calls[0].arguments == '{"sql": "SELECT 1"}'


@pytest.mark.usefixtures("isolated_ai_env")
def test_multiple_tool_calls() -> None:
    calls = [
        make_tool_call("call_1", "run_sql", '{"sql": "SELECT 1"}'),
        make_tool_call("call_2", "describe_schema", "{}"),
    ]
    client, _ = make_client(make_completion(content=None, tool_calls=calls, finish_reason="tool_calls"))

    result = client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Inspect")]))

    assert [(tc.id, tc.name, tc.arguments) for tc in result.tool_calls] == [
        ("call_1", "run_sql", '{"sql": "SELECT 1"}'),
        ("call_2", "describe_schema", "{}"),
    ]


@pytest.mark.usefixtures("isolated_ai_env")
def test_response_without_text_or_tool_calls() -> None:
    client, _ = make_client(make_completion(content=None))

    result = client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Hi")]))

    assert result.content is None
    assert result.tool_calls == ()


@pytest.mark.usefixtures("isolated_ai_env")
def test_missing_usage_is_not_invented() -> None:
    client, _ = make_client(make_completion(usage=None))

    result = client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Hi")]))

    assert result.usage is None


@pytest.mark.usefixtures("isolated_ai_env")
def test_partial_usage_is_preserved_without_invention() -> None:
    raw = SimpleNamespace(
        model=DEFAULT_MODEL,
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="ok"))],
        usage={"prompt_tokens": 21},
    )
    client, _ = make_client(raw)

    result = client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Hi")]))

    assert result.usage == TokenUsage(prompt_tokens=21, completion_tokens=None, total_tokens=None)


@pytest.mark.usefixtures("isolated_ai_env")
def test_missing_model_and_finish_reason() -> None:
    raw = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])
    client, _ = make_client(raw)

    result = client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Hi")]))

    assert result.content == "ok"
    assert result.model == DEFAULT_MODEL
    assert result.finish_reason is None
    assert result.usage is None


@pytest.mark.usefixtures("isolated_ai_env")
def test_timeout_handling_without_retries() -> None:
    request = httpx.Request("POST", REQUEST_URL)
    client, sdk = make_client(error=APITimeoutError(request=request))

    with pytest.raises(AITimeoutError, match="timed out"):
        client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Hi")]))
    assert len(sdk.calls) == 1


@pytest.mark.usefixtures("isolated_ai_env")
def test_rate_limit_handling_without_retries() -> None:
    client, sdk = make_client(error=make_status_error(RateLimitError, 429))

    with pytest.raises(AIRateLimitError, match="rate limit"):
        client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Hi")]))
    assert len(sdk.calls) == 1


@pytest.mark.parametrize(
    "exc_type",
    [AuthenticationError, PermissionDeniedError],
)
@pytest.mark.usefixtures("isolated_ai_env")
def test_authentication_errors(exc_type: type[APIStatusError]) -> None:
    client, _ = make_client(error=make_status_error(exc_type, 401 if exc_type is AuthenticationError else 403))

    with pytest.raises(AIAuthenticationError, match="authentication failed"):
        client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Hi")]))


@pytest.mark.parametrize(
    "exc_type,status_code",
    [(BadRequestError, 400), (UnprocessableEntityError, 422)],
)
@pytest.mark.usefixtures("isolated_ai_env")
def test_invalid_request_errors(exc_type: type[APIStatusError], status_code: int) -> None:
    client, _ = make_client(error=make_status_error(exc_type, status_code))

    with pytest.raises(AIInvalidRequestError, match="rejected the request"):
        client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Hi")]))


@pytest.mark.usefixtures("isolated_ai_env")
def test_invalid_model_error() -> None:
    client, _ = make_client(error=make_status_error(NotFoundError, 404))

    with pytest.raises(AIInvalidRequestError, match="GROQ_MODEL"):
        client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Hi")]))


@pytest.mark.usefixtures("isolated_ai_env")
def test_connection_error() -> None:
    client, _ = make_client(
        error=APIConnectionError(message="Connection failed", request=httpx.Request("POST", REQUEST_URL))
    )

    with pytest.raises(AIConnectionError, match="connect"):
        client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Hi")]))


@pytest.mark.usefixtures("isolated_ai_env")
def test_unexpected_provider_errors() -> None:
    status_client, _ = make_client(error=make_status_error(APIStatusError, 500))
    with pytest.raises(AIProviderError, match="HTTP 500"):
        status_client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Hi")]))

    generic_client, _ = make_client(error=RuntimeError("unexpected failure"))
    with pytest.raises(AIProviderError):
        generic_client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Hi")]))


@pytest.mark.usefixtures("isolated_ai_env")
def test_provider_error_messages_redact_credentials_and_hide_payloads() -> None:
    error = RuntimeError(
        f"Request failed with Authorization: Bearer {FAKE_API_KEY} "
        "and gsk_provider_secret_token_123456; body=sensitive provider payload"
    )
    client, _ = make_client(error=error)

    with pytest.raises(AIProviderError) as exc_info:
        client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Hi")]))

    message = str(exc_info.value)
    assert FAKE_API_KEY not in message
    assert "gsk_provider_secret_token_123456" not in message
    assert "sensitive provider payload" not in message
    assert "RuntimeError" in message
    assert exc_info.value.__cause__ is None


@pytest.mark.parametrize(
    "raw_response",
    [
        SimpleNamespace(choices=[]),
        SimpleNamespace(choices=None),
        SimpleNamespace(choices=[SimpleNamespace(message=None)]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=123))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls="bad"))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[{"function": {"name": "sql", "arguments": "{}"}}]))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[{"id": "c1", "function": {"arguments": "{}"}}]))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[{"id": "c1", "function": {"name": "sql", "arguments": {"sql": 1}}}]))]),
    ],
)
@pytest.mark.usefixtures("isolated_ai_env")
def test_malformed_responses(raw_response: Any) -> None:
    client, _ = make_client(raw_response)

    with pytest.raises(AIMalformedResponseError):
        client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Hi")]))


@pytest.mark.parametrize(
    "llm_request",
    [
        LLMRequest(messages=[]),
        LLMRequest(messages=[ChatMessage(role="tool", content="result")]),
        LLMRequest(messages=[ChatMessage(role="user", content="Hi")], max_completion_tokens=0),
        LLMRequest(messages=[ChatMessage(role="user", content="Hi")], max_completion_tokens=99999),
        LLMRequest(messages=[ChatMessage(role="user", content="Hi")], timeout_seconds=0),
        LLMRequest(messages=[ChatMessage(role="user", content="Hi")], timeout_seconds=9999),
        LLMRequest(messages=[ChatMessage(role="user", content="Hi")], temperature=3.0),
        LLMRequest(messages=[ChatMessage(role="user", content="Hi")], tools=[ToolDefinition(name="")]),
    ],
)
@pytest.mark.usefixtures("isolated_ai_env")
def test_local_request_validation_prevents_api_calls(llm_request: LLMRequest) -> None:
    client, sdk = make_client(make_completion())

    with pytest.raises(AIInvalidRequestError):
        client.complete(llm_request)
    assert sdk.calls == []


@pytest.mark.usefixtures("isolated_ai_env")
def test_only_explicit_messages_are_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_ONLY_SECRET", "gsk_local_secret_value_1234567890")
    client, sdk = make_client(make_completion())

    client.complete(LLMRequest(messages=[ChatMessage(role="user", content="Hello")]))

    payload = repr(sdk.calls[0])
    assert "LOCAL_ONLY_SECRET" not in payload
    assert "gsk_local_secret_value_1234567890" not in payload
