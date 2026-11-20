"""The interface every provider adapter implements."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from .prices import priced
from .datatypes import Message, Response, ToolSpec

DEFAULT_MAX_TOKENS = 16_000


class LLM(ABC):
    """One model at one provider.

    `complete` sends the whole conversation and returns one assistant turn.
    Callers append `response.message` and any tool results, then call again.
    """

    provider: str
    model: str

    def __init__(self, model: str, *, price_table: str | None = None) -> None:
        self.model = model
        self.price_table = price_table

    @property
    def spec(self) -> str:
        return f"{self.provider}:{self.model}"

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = DEFAULT_MAX_TOKENS,
        json_schema: dict[str, Any] | None = None,
        effort: str | None = None,
    ) -> Response:
        started = time.perf_counter()
        response = self._complete(
            system=system,
            messages=list(messages),
            tools=list(tools),
            max_tokens=max_tokens,
            json_schema=json_schema,
            effort=effort,
            started=started,
        )
        usage = priced(response.usage, self.provider, self.model, self.price_table)
        return Response(
            message=response.message,
            stop=response.stop,
            usage=usage,
            provider=response.provider,
            model=response.model,
            latency_ms=response.latency_ms,
            request_id=response.request_id,
            extra=response.extra,
        )

    @abstractmethod
    def _complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        max_tokens: int,
        json_schema: dict[str, Any] | None,
        effort: str | None,
        started: float,
    ) -> Response: ...


def elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0
