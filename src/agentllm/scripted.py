"""A scripted model for tests and offline demos.

It returns prepared turns in order, or asks a function what to say. It makes no
network calls and costs nothing, and it records every request so tests can
check exactly what the agent sent.
"""

from __future__ import annotations

import itertools
import json
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .base import LLM, cancelled_response, elapsed_ms
from .datatypes import AssistantMessage, Message, Response, StopReason, ToolCall, ToolSpec, Usage

PROVIDER = "scripted"


@dataclass(frozen=True)
class Turn:
    """One prepared assistant turn."""

    text: str = ""
    tool_calls: Sequence[tuple[str, dict[str, Any]]] = ()
    stop: StopReason | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class Request:
    system: str
    messages: tuple[Message, ...]
    tools: tuple[ToolSpec, ...]
    json_schema: dict[str, Any] | None
    effort: str | None


Script = Iterable[Turn] | Callable[[Request], Turn]


class ScriptExhausted(AssertionError):
    pass


class ScriptedLLM(LLM):
    provider = PROVIDER

    def __init__(self, script: Script, model: str = "scripted-1", *, price_table: str | None = None,
                 first_text_delay: float = 0.0, piece_delay: float = 0.0) -> None:
        """first_text_delay and piece_delay (seconds) make stream() behave like a model with that
        time to first text and that gap between pieces; complete() ignores them."""
        super().__init__(model, price_table=price_table)
        self.first_text_delay, self.piece_delay = first_text_delay, piece_delay
        self._fn = script if callable(script) else None
        self._turns = None if callable(script) else iter(script)
        self._ids = itertools.count(1)
        self.requests: list[Request] = []

    @classmethod
    def from_file(cls, path: str, **kwargs: Any) -> ScriptedLLM:
        """Load turns from JSON: [{"text": "...", "tool_calls": [["name", {...}], ...]}, ...]."""
        turns = json.loads(Path(path).read_text(encoding="utf-8"))
        script = [
            Turn(text=t.get("text", ""), tool_calls=[(name, args) for name, args in t.get("tool_calls", [])])
            for t in turns
        ]
        return cls(script, model=Path(path).name, **kwargs)

    def _next(self, request: Request) -> Turn:
        self.requests.append(request)
        if self._fn is not None:
            return self._fn(request)
        try:
            return next(self._turns)  # type: ignore[arg-type]
        except StopIteration:
            raise ScriptExhausted(f"script ran out after {len(self.requests) - 1} turns") from None

    def _stream(self, *, system, messages, tools, max_tokens, effort, on_text, cancelled, started) -> Response:
        turn = self._next(Request(system, tuple(messages), tuple(tools), None, effort))
        first = None
        sent: list[str] = []
        if self.first_text_delay:
            time.sleep(self.first_text_delay)
        for i, piece in enumerate(re.findall(r"\S+\s*", turn.text)):
            if cancelled():
                return cancelled_response(PROVIDER, self.model, "".join(sent), started, first)
            if i and self.piece_delay:
                time.sleep(self.piece_delay)
            if first is None:
                first = elapsed_ms(started)
            sent.append(piece)
            on_text(piece)
        response = self._respond(turn, system, messages, started)
        return Response(response.message, response.stop, response.usage, response.provider, response.model,
                        response.latency_ms, response.request_id, {"first_text_ms": first})

    def _complete(self, *, system, messages, tools, max_tokens, json_schema, effort, started) -> Response:
        turn = self._next(Request(system, tuple(messages), tuple(tools), json_schema, effort))
        return self._respond(turn, system, messages, started)

    def _respond(self, turn: Turn, system: str, messages: Sequence[Message], started: float) -> Response:

        calls = tuple(
            ToolCall(id=f"call_{next(self._ids)}", name=name, arguments=dict(args)) for name, args in turn.tool_calls
        )
        stop: StopReason = turn.stop or ("tool_use" if calls else "end")
        prompt_size = len(system) + sum(len(_text_of(m)) for m in messages)
        usage = Usage(
            input_tokens=turn.input_tokens if turn.input_tokens is not None else prompt_size // 4,
            output_tokens=turn.output_tokens if turn.output_tokens is not None else max(len(turn.text) // 4, 1),
            cost_usd=0.0,
            cost_source="scripted",
        )
        return Response(
            message=AssistantMessage(text=turn.text, tool_calls=calls, provider=PROVIDER),
            stop=stop,
            usage=usage,
            provider=PROVIDER,
            model=self.model,
            latency_ms=elapsed_ms(started),
        )


def _text_of(message: Message) -> str:
    text = getattr(message, "text", None)
    if text is not None:
        calls = getattr(message, "tool_calls", ())
        return text + "".join(json.dumps(c.arguments) for c in calls)
    return "".join(r.content for r in getattr(message, "results", ()))
