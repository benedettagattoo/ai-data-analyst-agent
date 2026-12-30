"""AI agent orchestration entry point.

Phase 3 implements the provider-independent agent in ``src/ai/agent.py``. This
module re-exports the public API for callers that import ``src.agent`` directly.
"""

from __future__ import annotations

from .ai.agent import DataAnalystAgent
from .ai.agent_schemas import (
    TERMINATION_REASONS,
    AgentConfig,
    AgentError,
    AgentResult,
    AgentStep,
    TokenUsageSummary,
)
from .ai.prompts import SYSTEM_PROMPT

__all__ = [
    "TERMINATION_REASONS",
    "SYSTEM_PROMPT",
    "AgentConfig",
    "AgentError",
    "AgentResult",
    "AgentStep",
    "DataAnalystAgent",
    "TokenUsageSummary",
]
