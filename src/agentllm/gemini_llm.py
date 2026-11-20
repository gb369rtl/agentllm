"""Google Gemini adapter (official `google-genai` SDK)."""

from __future__ import annotations

import uuid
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

PROVIDER = "gemini"

_STOP: dict[str, StopReason] = {
    "STOP": "end",
    "MAX_TOKENS": "max_tokens",
    "SAFETY": "refusal",
    "PROHIBITED_CONTENT": "refusal",
    "BLOCKLIST": "refusal",
    "SPII": "refusal",
    "RECITATION": "refusal",
}


def to_contents(messages: list[Message], types: Any) -> list[Any]:
    contents: list[Any] = []
    for msg in messages:
        if isinstance(msg, UserMessage):
            contents.append(types.Content(role="user", parts=[types.Part(text=msg.text)]))
        elif isinstance(msg, AssistantMessage):
            if msg.provider == PROVIDER and msg.raw is not None:
                # The model's own Content, so thought signatures are kept.
                contents.append(msg.raw)
                continue
            parts = []
            if msg.text:
                parts.append(types.Part(text=msg.text))
            for call in msg.tool_calls:
                parts.append(
                    types.Part(function_call=types.FunctionCall(id=call.id, name=call.name, args=call.arguments))
                )
            contents.append(types.Content(role="model", parts=parts))
        elif isinstance(msg, ToolResultsMessage):
            parts = [
                types.Part(
                    function_response=types.FunctionResponse(
                        id=r.call_id,
                        name=r.name,
                        response={"error": r.content} if r.is_error else {"output": r.content},
                    )
                )
                for r in msg.results
            ]
            contents.append(types.Content(role="user", parts=parts))
        else:  # pragma: no cover
            raise TypeError(f"unknown message type {type(msg).__name__}")
    return contents


# The shared effort names, mapped to Gemini's thinking levels.
_THINKING_LEVEL = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH", "xhigh": "XHIGH", "max": "XHIGH"}


def build_config(
    *,
    system: str,
    tools: list[ToolSpec],
    max_tokens: int,
    json_schema: dict[str, Any] | None,
    effort: str | None,
    types: Any,
) -> Any:
    kwargs: dict[str, Any] = {
        "system_instruction": system,
        "max_output_tokens": max_tokens,
        # The caller runs the tool loop, so the SDK must not call functions itself.
        "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
    }
    if tools:
        kwargs["tools"] = [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name=t.name, description=t.description, parameters_json_schema=t.input_schema
                    )
                    for t in tools
                ]
            )
        ]
    if json_schema is not None:
        kwargs["response_mime_type"] = "application/json"
        kwargs["response_json_schema"] = json_schema
    if effort:
        level = _THINKING_LEVEL.get(effort, effort.upper())
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=level)
    return types.GenerateContentConfig(**kwargs)


def parse_response(raw: Any, model: str, started: float) -> Response:
    candidates = getattr(raw, "candidates", None) or []
    text_parts: list[str] = []
    calls: list[ToolCall] = []
    content = None
    finish = None
    if candidates:
        cand = candidates[0]
        content = cand.content
        finish = getattr(cand, "finish_reason", None)
        for part in (content.parts if content is not None and content.parts else []):
            if getattr(part, "thought", False):
                continue
            if getattr(part, "function_call", None) is not None:
                fc = part.function_call
                calls.append(
                    ToolCall(id=fc.id or f"call_{uuid.uuid4().hex[:12]}", name=fc.name, arguments=dict(fc.args or {}))
                )
            elif getattr(part, "text", None):
                text_parts.append(part.text)

    um = getattr(raw, "usage_metadata", None)
    prompt = (getattr(um, "prompt_token_count", 0) or 0) if um else 0
    prompt += (getattr(um, "tool_use_prompt_token_count", 0) or 0) if um else 0
    cached = (getattr(um, "cached_content_token_count", 0) or 0) if um else 0
    answer = (getattr(um, "candidates_token_count", 0) or 0) if um else 0
    thoughts = (getattr(um, "thoughts_token_count", 0) or 0) if um else 0
    usage = Usage(
        input_tokens=max(prompt - cached, 0),
        output_tokens=answer + thoughts,
        cache_read_tokens=cached,
        reasoning_tokens=thoughts,
    )

    finish_name = getattr(finish, "name", None) or (str(finish) if finish is not None else "")
    if not candidates:
        stop: StopReason = "refusal"
    elif calls:
        stop = "tool_use"
    else:
        stop = _STOP.get(finish_name, "other")
    return Response(
        message=AssistantMessage(text="".join(text_parts), tool_calls=tuple(calls), raw=content, provider=PROVIDER),
        stop=stop,
        usage=usage,
        provider=PROVIDER,
        model=getattr(raw, "model_version", None) or model,
        latency_ms=elapsed_ms(started),
        request_id=getattr(raw, "response_id", None),
        extra={"finish_reason": finish_name},
    )


class GeminiLLM(LLM):
    provider = PROVIDER

    def __init__(self, model: str, *, price_table: str | None = None, client: Any = None) -> None:
        super().__init__(model, price_table=price_table)
        from google.genai import types

        self._types = types
        if client is None:
            from google import genai

            client = genai.Client()  # reads GEMINI_API_KEY or GOOGLE_API_KEY
        self._client = client

    def _complete(self, *, system, messages, tools, max_tokens, json_schema, effort, started) -> Response:
        config = build_config(
            system=system,
            tools=tools,
            max_tokens=max_tokens,
            json_schema=json_schema,
            effort=effort,
            types=self._types,
        )
        raw = self._client.models.generate_content(
            model=self.model, contents=to_contents(messages, self._types), config=config
        )
        return parse_response(raw, self.model, started)

    def _stream(self, *, system, messages, tools, max_tokens, effort, on_text, cancelled, started) -> Response:
        types = self._types
        config = build_config(system=system, tools=tools, max_tokens=max_tokens, json_schema=None, effort=effort, types=types)
        parts: list[Any] = []
        text: list[str] = []
        first = None
        last = None
        finish = None
        for chunk in self._client.models.generate_content_stream(model=self.model, contents=to_contents(messages, types), config=config):
            if cancelled():
                return cancelled_response(PROVIDER, self.model, "".join(text), started, first)
            last = chunk
            for cand in (chunk.candidates or [])[:1]:
                finish = getattr(cand, "finish_reason", None) or finish
                for part in (cand.content.parts if cand.content is not None and cand.content.parts else []):
                    parts.append(part)  # kept whole, so thought signatures survive the replay
                    if getattr(part, "text", None) and not getattr(part, "thought", False):
                        if first is None:
                            first = elapsed_ms(started)
                        text.append(part.text)
                        on_text(part.text)
        merged = types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=parts), finish_reason=finish)] if parts or finish else [],
            usage_metadata=getattr(last, "usage_metadata", None),
            model_version=getattr(last, "model_version", None),
            response_id=getattr(last, "response_id", None),
        )
        response = parse_response(merged, self.model, started)
        return Response(response.message, response.stop, response.usage, response.provider, response.model,
                        response.latency_ms, response.request_id, {**response.extra, "first_text_ms": first})
