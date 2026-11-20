"""Anthropic Messages API adapter (official `anthropic` SDK)."""

from __future__ import annotations

from typing import Any

from .base import LLM, cancelled_response, elapsed_ms
from .datatypes import (
    AssistantMessage,
    Message,
    Response,
    StopReason,
    ToolCall,
    ToolResultsMessage,
    ToolSpec,
    Usage,
    UserMessage,
)

PROVIDER = "anthropic"

# Models that accept the server-side refusal fallback (`fallbacks: "default"`).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

_STOP: dict[str, StopReason] = {
    "end_turn": "end",
    "stop_sequence": "end",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "refusal": "refusal",
}


def to_wire_messages(messages: list[Message]) -> list[dict[str, Any]]:
    wire: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, UserMessage):
            wire.append({"role": "user", "content": msg.text})
        elif isinstance(msg, AssistantMessage):
            if msg.provider == PROVIDER and msg.raw is not None:
                # Sent back unchanged: thinking blocks must not be edited.
                wire.append({"role": "assistant", "content": msg.raw})
                continue
            content: list[dict[str, Any]] = []
            if msg.text:
                content.append({"type": "text", "text": msg.text})
            for call in msg.tool_calls:
                content.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments})
            wire.append({"role": "assistant", "content": content})
        elif isinstance(msg, ToolResultsMessage):
            wire.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": r.call_id,
                            "content": r.content,
                            "is_error": r.is_error,
                        }
                        for r in msg.results
                    ],
                }
            )
        else:  # pragma: no cover - guarded by the type
            raise TypeError(f"unknown message type {type(msg).__name__}")
    return wire


def build_request(
    *,
    model: str,
    system: str,
    messages: list[Message],
    tools: list[ToolSpec],
    max_tokens: int,
    json_schema: dict[str, Any] | None,
    effort: str | None,
) -> dict[str, Any]:
    request: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        # The system prompt and tool list are stable within a run, so they are
        # cached. Top-level cache_control also caches the growing history.
        "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        "messages": to_wire_messages(messages),
        "cache_control": {"type": "ephemeral"},
    }
    if tools:
        request["tools"] = [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in tools
        ]
    output_config: dict[str, Any] = {}
    if effort:
        output_config["effort"] = effort
    if json_schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": json_schema}
    if output_config:
        request["output_config"] = output_config
    return request


def parse_response(raw: Any, model: str, started: float) -> Response:
    text_parts: list[str] = []
    calls: list[ToolCall] = []
    for block in raw.content:
        kind = getattr(block, "type", None)
        if kind == "text":
            text_parts.append(block.text)
        elif kind == "tool_use":
            calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input or {})))
    u = raw.usage
    usage = Usage(
        input_tokens=getattr(u, "input_tokens", 0) or 0,
        output_tokens=getattr(u, "output_tokens", 0) or 0,
        cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
        cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
    )
    stop = _STOP.get(raw.stop_reason or "", "other")
    extra: dict[str, Any] = {"stop_reason": raw.stop_reason}
    details = getattr(raw, "stop_details", None)
    if details is not None:
        extra["stop_details"] = {
            "category": getattr(details, "category", None),
            "explanation": getattr(details, "explanation", None),
        }
    served_by = getattr(raw, "model", None) or model
    return Response(
        message=AssistantMessage(
            text="".join(text_parts), tool_calls=tuple(calls), raw=list(raw.content), provider=PROVIDER
        ),
        stop=stop,
        usage=usage,
        provider=PROVIDER,
        model=served_by,
        latency_ms=elapsed_ms(started),
        request_id=getattr(raw, "_request_id", None),
        extra=extra,
    )


class AnthropicLLM(LLM):
    provider = PROVIDER

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        *,
        refusal_fallback: bool = True,
        max_retries: int = 4,
        timeout: float = 600.0,
        price_table: str | None = None,
        client: Any = None,
    ) -> None:
        super().__init__(model, price_table=price_table)
        if client is None:
            import anthropic

            client = anthropic.Anthropic(max_retries=max_retries, timeout=timeout)
        self._client = client
        self._fallback = refusal_fallback and model in FALLBACK_MODELS

    def _complete(self, *, system, messages, tools, max_tokens, json_schema, effort, started) -> Response:
        request = build_request(
            model=self.model,
            system=system,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            json_schema=json_schema,
            effort=effort,
        )
        if self._fallback:
            # On a policy decline the API re-runs the request on a fallback
            # model inside the same call; `response.model` says who answered.
            raw = self._client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **request)
        else:
            raw = self._client.messages.create(**request)
        return parse_response(raw, self.model, started)

    def _stream(self, *, system, messages, tools, max_tokens, effort, on_text, cancelled, started) -> Response:
        request = build_request(model=self.model, system=system, messages=messages, tools=tools, max_tokens=max_tokens,
                                json_schema=None, effort=effort)
        if self._fallback:
            manager = self._client.beta.messages.stream(betas=[FALLBACK_BETA], fallbacks="default", **request)
        else:
            manager = self._client.messages.stream(**request)
        text, first = [], None
        with manager as stream:
            for piece in stream.text_stream:
                if cancelled():
                    return cancelled_response(PROVIDER, self.model, "".join(text), started, first)
                if first is None:
                    first = elapsed_ms(started)
                text.append(piece)
                on_text(piece)
            final = stream.get_final_message()
        response = parse_response(final, self.model, started)
        return Response(response.message, response.stop, response.usage, response.provider, response.model,
                        response.latency_ms, response.request_id, {**response.extra, "first_text_ms": first})
