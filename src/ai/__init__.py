"""AI package: provider-independent LLM client and deterministic analytical tools.

Phase 1 provides a bounded chat-completion client. Phase 2 adds a local,
allowlist-based tool registry, session-independent analysis context and four
deterministic analytical tools. This package never executes tools automatically,
never calls an LLM inside the tool layer, and never sends dataset contents to a
provider.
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
from .context import (
    DEFAULT_MAX_ARTIFACT_BYTES,
    DEFAULT_MAX_CHART_ARTIFACTS,
    DEFAULT_MAX_CHART_DATA_ROWS,
    DEFAULT_MAX_TOTAL_ARTIFACT_BYTES,
    ORIGINAL_DATASET_SOURCE,
    SQL_RESULT_SOURCE,
    VALID_CHART_SOURCES,
    AnalysisContext,
    ChartArtifact,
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
from .tool_schemas import (
    DEFAULT_MODEL_OUTPUT_BUDGET_BYTES,
    MAX_ARGUMENT_PAYLOAD_BYTES,
    MAX_TOOL_CALL_ID_LENGTH,
    ToolError,
    ToolExecutionData,
    ToolResult,
)
from .tools import (
    AI_SQL_MAX_ROWS,
    AI_SQL_PREVIEW_ROWS,
    AI_SQL_TIMEOUT_SECONDS,
    ToolHandler,
    ToolRegistry,
    ToolRegistryConfig,
    build_default_registry,
)

__all__ = [
    "API_KEY_VAR",
    "DEFAULT_MAX_COMPLETION_TOKENS",
    "DEFAULT_MAX_ARTIFACT_BYTES",
    "DEFAULT_MAX_CHART_ARTIFACTS",
    "DEFAULT_MAX_CHART_DATA_ROWS",
    "DEFAULT_MAX_TOTAL_ARTIFACT_BYTES",
    "DEFAULT_MODEL",
    "DEFAULT_MODEL_OUTPUT_BUDGET_BYTES",
    "DEFAULT_TIMEOUT_SECONDS",
    "MAX_ARGUMENT_PAYLOAD_BYTES",
    "MAX_TOOL_CALL_ID_LENGTH",
    "MODEL_VAR",
    "AI_SQL_MAX_ROWS",
    "AI_SQL_PREVIEW_ROWS",
    "AI_SQL_TIMEOUT_SECONDS",
    "ORIGINAL_DATASET_SOURCE",
    "SQL_RESULT_SOURCE",
    "VALID_CHART_SOURCES",
    "AIAuthenticationError",
    "AIClientError",
    "AIConfigurationError",
    "AIConnectionError",
    "AIInvalidRequestError",
    "AIMalformedResponseError",
    "AIProviderError",
    "AIRateLimitError",
    "AITimeoutError",
    "AnalysisContext",
    "ChartArtifact",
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
    "ToolError",
    "ToolExecutionData",
    "ToolHandler",
    "ToolRegistry",
    "ToolRegistryConfig",
    "ToolResult",
    "build_default_registry",
    "load_groq_config",
    "redact_secrets",
]
