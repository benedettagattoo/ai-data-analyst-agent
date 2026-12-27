"""Phase 1 AI client package: provider-independent LLM interface and Groq implementation.

This package provides only a bounded chat-completion client. It does not
execute tools, orchestrate agents, or send dataset contents to any provider.
"""

from .client import LLMClient
from .config import (
    API_KEY_VAR,
    DEFAULT_MAX_COMPLETION_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    MODEL_VAR,
    GroqConfig,
    load_groq_config,
)
from .exceptions import (
    AIAuthenticationError,
    AIClientError,
    AIConfigurationError,
    AIConnectionError,
    AIInvalidRequestError,
    AIMalformedResponseError,
    AIProviderError,
    AIRateLimitError,
    AITimeoutError,
    redact_secrets,
)
from .groq_client import GroqClient
from .schemas import (
    ChatMessage,
    LLMRequest,
    LLMResponse,
    MessageRole,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)

__all__ = [
    "API_KEY_VAR",
    "DEFAULT_MAX_COMPLETION_TOKENS",
    "DEFAULT_MODEL",
    "DEFAULT_TIMEOUT_SECONDS",
    "MODEL_VAR",
    "AIAuthenticationError",
    "AIClientError",
    "AIConfigurationError",
    "AIConnectionError",
    "AIInvalidRequestError",
    "AIMalformedResponseError",
    "AIProviderError",
    "AIRateLimitError",
    "AITimeoutError",
    "ChatMessage",
    "GroqClient",
    "GroqConfig",
    "LLMClient",
    "LLMRequest",
    "LLMResponse",
    "MessageRole",
    "TokenUsage",
    "ToolCall",
    "ToolDefinition",
    "load_groq_config",
    "redact_secrets",
]
