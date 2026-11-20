"""OpenAI Chat Completions adapter, also used for OpenRouter.

OpenRouter's API is the OpenAI chat-completions format at a different base URL,
and the official `openai` SDK is the client OpenRouter documents for Python.
"""

from __future__ import annotations

import json
import os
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

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

_STOP: dict[str, StopReason] = {
    "stop": "end",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


def to_wire_messages(system: str, messages: list[Message], provider: str) -> list[dict[str, Any]]:
    wire: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for msg in messages:
        if isinstance(msg, UserMessage):
            wire.append({"role": "user", "content": msg.text})
        elif isinstance(msg, AssistantMessage):
            if msg.provider == provider and isinstance(msg.raw, dict):
                # Keeps provider extras such as OpenRouter's reasoning_details.
                wire.append(msg.raw)
                continue
            entry: dict[str, Any] = {"role": "assistant", "content": msg.text or None}
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                    }
                    for c in msg.tool_calls
                ]
            wire.append(entry)
        elif isinstance(msg, ToolResultsMessage):
            for r in msg.results:
                content = f"ERROR: {r.content}" if r.is_error else r.content
                wire.append({"role": "tool", "tool_call_id": r.call_id, "content": content})
        else:  # pragma: no cover
            raise TypeError(f"unknown message type {type(msg).__name__}")
    return wire


def build_request(
    *,
    provider: str,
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
        "messages": to_wire_messages(system, messages, provider),
    }
    if provider == "openai":
        request["max_completion_tokens"] = max_tokens
    else:
        request["max_tokens"] = max_tokens
    if tools:
        request["tools"] = [
            {
                "type": "function",
                "function": {"name": t.name, "description": t.description, "parameters": t.input_schema},
            }
            for t in tools
        ]
    if json_schema is not None:
        request["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "output", "schema": json_schema, "strict": True},
        }
    if effort:
        if provider == "openai":
            request["reasoning_effort"] = effort
        else:
            request["extra_body"] = {"reasoning": {"effort": effort}}
    if provider == "openrouter":
        extra = request.setdefault("extra_body", {})
        extra["usage"] = {"include": True}
    return request


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    value = getattr(obj, name, None)
    if value is None:
        extra = getattr(obj, "model_extra", None) or {}
        value = extra.get(name, default)
    return default if value is None else value


def parse_response(raw: Any, provider: str, model: str, started: float) -> Response:
    choice = raw.choices[0]
    message = choice.message
    calls: list[ToolCall] = []
    for tc in message.tool_calls or []:
        try:
            args = json.loads(tc.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {"_unparsed": tc.function.arguments}
        calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))

    u = raw.usage
    prompt = _field(u, "prompt_tokens", 0)
    completion = _field(u, "completion_tokens", 0)
    cached = _field(_field(u, "prompt_tokens_details"), "cached_tokens", 0)
    reasoning = _field(_field(u, "completion_tokens_details"), "reasoning_tokens", 0)
    reported_cost = _field(u, "cost") if provider == "openrouter" else None
    usage = Usage(
        input_tokens=max(prompt - cached, 0),
        output_tokens=completion,
        cache_read_tokens=cached,
        reasoning_tokens=reasoning,
        cost_usd=float(reported_cost) if reported_cost is not None else None,
        cost_source="provider_reported" if reported_cost is not None else "unknown",
    )

    raw_message = message.model_dump(exclude_none=True) if hasattr(message, "model_dump") else dict(message)
    raw_message["role"] = "assistant"
    refusal = _field(message, "refusal")
    stop = "refusal" if refusal else _STOP.get(choice.finish_reason or "", "other")
    if calls and stop == "end":
        stop = "tool_use"
    return Response(
        message=AssistantMessage(
            text=message.content or "", tool_calls=tuple(calls), raw=raw_message, provider=provider
        ),
        stop=stop,
        usage=usage,
        provider=provider,
        model=getattr(raw, "model", None) or model,
        latency_ms=elapsed_ms(started),
        request_id=getattr(raw, "id", None),
        extra={"finish_reason": choice.finish_reason, "refusal": refusal},
    )


class OpenAILLM(LLM):
    """OpenAI by default; pass provider="openrouter" for OpenRouter."""

    def __init__(
        self,
        model: str,
        *,
        provider: str = "openai",
        max_retries: int = 4,
        timeout: float = 600.0,
        price_table: str | None = None,
        client: Any = None,
    ) -> None:
        if provider not in ("openai", "openrouter"):
            raise ValueError(f"OpenAILLM serves openai or openrouter, not {provider!r}")
        self.provider = provider
        super().__init__(model, price_table=price_table)
        if client is None:
            import openai

            if provider == "openrouter":
                key = os.environ.get("OPENROUTER_API_KEY")
                if not key:
                    raise RuntimeError("Set OPENROUTER_API_KEY to use OpenRouter.")
                client = openai.OpenAI(
                    api_key=key, base_url=OPENROUTER_BASE_URL, max_retries=max_retries, timeout=timeout
                )
            else:
                client = openai.OpenAI(max_retries=max_retries, timeout=timeout)
        self._client = client

    def _complete(self, *, system, messages, tools, max_tokens, json_schema, effort, started) -> Response:
        request = build_request(
            provider=self.provider,
            model=self.model,
            system=system,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            json_schema=json_schema,
            effort=effort,
        )
        raw = self._client.chat.completions.create(**request)
        return parse_response(raw, self.provider, self.model, started)

    def _stream(self, *, system, messages, tools, max_tokens, effort, on_text, cancelled, started) -> Response:
        from openai.types.chat import ChatCompletion

        request = build_request(provider=self.provider, model=self.model, system=system, messages=messages, tools=tools,
                                max_tokens=max_tokens, json_schema=None, effort=effort)
        request["stream"] = True
        request["stream_options"] = {"include_usage": True}
        text: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        first = None
        finish = None
        usage: dict[str, Any] = {}
        ident, served = None, self.model
        stream = self._client.chat.completions.create(**request)
        try:
            for chunk in stream:
                if cancelled():
                    return cancelled_response(self.provider, self.model, "".join(text), started, first)
                ident, served = chunk.id or ident, chunk.model or served
                if chunk.usage is not None:
                    usage = chunk.usage.model_dump(exclude_none=True)
                for choice in chunk.choices or []:
                    delta = choice.delta
                    if delta.content:
                        if first is None:
                            first = elapsed_ms(started)
                        text.append(delta.content)
                        on_text(delta.content)
                    for tc in delta.tool_calls or []:
                        slot = calls.setdefault(tc.index, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                        slot["id"] = tc.id or slot["id"]
                        if tc.function is not None:
                            slot["function"]["name"] += tc.function.name or ""
                            slot["function"]["arguments"] += tc.function.arguments or ""
                    finish = choice.finish_reason or finish
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()
        message: dict[str, Any] = {"role": "assistant", "content": "".join(text) or None}
        if calls:
            message["tool_calls"] = [calls[i] for i in sorted(calls)]
        whole = ChatCompletion.model_validate({
            "id": ident or "stream", "object": "chat.completion", "created": 0, "model": served,
            "choices": [{"index": 0, "message": message, "finish_reason": finish or "stop"}],
            "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        })
        response = parse_response(whole, self.provider, self.model, started)
        return Response(response.message, response.stop, response.usage, response.provider, response.model,
                        response.latency_ms, response.request_id, {**response.extra, "first_text_ms": first})
