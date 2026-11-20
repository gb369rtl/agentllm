"""The interface every provider adapter implements."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

from .prices import priced
from .datatypes import AssistantMessage, Message, Response, ToolSpec, Usage

DEFAULT_MAX_TOKENS = 16_000


class LLM(ABC):
    """One model at one provider.

    `complete` sends the whole conversation and returns one assistant turn.
    Callers append `response.message` and any tool results, then call again.
    `stream` does the same, handing each piece of text to `on_text` as it arrives.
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

    def stream(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        on_text: Callable[[str], None],
        cancelled: Callable[[], bool] | None = None,
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = DEFAULT_MAX_TOKENS,
        effort: str | None = None,
    ) -> Response:
        """Like `complete`, but calls `on_text` with each piece of the answer's text as it arrives.

        `cancelled` is polled between pieces; once it returns True the stream is closed and the
        response holds the text received so far, no tool calls, and stop "cancelled".
        `extra["first_text_ms"]` is the time to the first piece of text (None if there was none).
        Providers without streaming fall back to one piece at the end.
        """
        started = time.perf_counter()
        response = self._stream(
            system=system,
            messages=list(messages),
            tools=list(tools),
            max_tokens=max_tokens,
            effort=effort,
            on_text=on_text,
            cancelled=cancelled or (lambda: False),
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

    def _stream(self, *, system, messages, tools, max_tokens, effort, on_text, cancelled, started) -> Response:
        response = self._complete(system=system, messages=messages, tools=tools, max_tokens=max_tokens,
                                  json_schema=None, effort=effort, started=started)
        first = None
        if response.message.text and not cancelled():
            first = elapsed_ms(started)
            on_text(response.message.text)
        return Response(response.message, response.stop, response.usage, response.provider, response.model,
                        response.latency_ms, response.request_id, {**response.extra, "first_text_ms": first})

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


def cancelled_response(provider: str, model: str, text: str, started: float, first_text_ms: float | None) -> Response:
    """What a stream returns when it was stopped part-way: the text so far, nothing else."""
    return Response(
        message=AssistantMessage(text=text, provider=provider),
        stop="cancelled",
        usage=Usage(),
        provider=provider,
        model=model,
        latency_ms=elapsed_ms(started),
        extra={"first_text_ms": first_text_ms, "note": "cancelled before the end; usage not reported"},
    )
