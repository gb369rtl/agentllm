"""Provider-neutral types for chat requests with tools.

A conversation is a list of three message kinds: what the user said, what the
assistant said (text plus any tool calls), and the results of those tool calls.
Each provider adapter converts these to and from its own wire format.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

StopReason = Literal["end", "tool_use", "max_tokens", "refusal", "cancelled", "other"]  # cancelled: stream() stopped on request
# "api": a provider bills these tokens. "local": a model the user runs themselves, so there is no bill.
# "mixed": a sum of both kinds.
Billing = Literal["api", "local", "mixed"]


@dataclass(frozen=True)
class ToolSpec:
    """A tool the model may call. `input_schema` is a JSON Schema object."""

    name: str
    description: str
    input_schema: dict[str, Any]
    read_only: bool = False


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    name: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class UserMessage:
    text: str


@dataclass(frozen=True)
class AssistantMessage:
    text: str
    tool_calls: tuple[ToolCall, ...] = ()
    # The provider's own representation of this turn. It is sent back verbatim
    # to the same provider so that thinking blocks and thought signatures survive.
    raw: Any = None
    provider: str | None = None


@dataclass(frozen=True)
class ToolResultsMessage:
    results: tuple[ToolResult, ...]


Message = UserMessage | AssistantMessage | ToolResultsMessage


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    # None means the cost could not be worked out (for example, a model missing
    # from the price table). It is never guessed.
    cost_usd: float | None = None
    cost_source: str = "unknown"
    # "local" (the local: provider) means no API cost: cost_usd is 0.0, and a product
    # should say "local model, no API cost" rather than show a price. In a "mixed" sum,
    # cost_usd is what the API calls cost.
    billing: Billing = "api"

    def __add__(self, other: Usage) -> Usage:
        cost: float | None
        if self.cost_usd is None or other.cost_usd is None:
            cost = None
        else:
            cost = self.cost_usd + other.cost_usd
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            cost_usd=cost,
            cost_source=self.cost_source if self.cost_source == other.cost_source else "mixed",
            billing=self.billing if self.billing == other.billing else "mixed",
        )


@dataclass(frozen=True)
class Response:
    message: AssistantMessage
    stop: StopReason
    usage: Usage
    provider: str
    model: str
    latency_ms: float
    request_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.message.text

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        return self.message.tool_calls


class LLMError(RuntimeError):
    """Raised when a provider call fails after the SDK's own retries."""


class RefusalError(LLMError):
    """Raised by helpers that need content when the model declined."""
