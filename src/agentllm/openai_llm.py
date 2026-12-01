"""OpenAI Chat Completions adapter, also used for OpenRouter and for local or compatible endpoints.

OpenRouter's API is the OpenAI chat-completions format at a different base URL,
and the official `openai` SDK is the client OpenRouter documents for Python.

"local" is a server the user runs that offers /v1/chat/completions (Ollama, LM Studio,
llama.cpp's server, vLLM); "compat" is the same for a gateway such as LiteLLM. Their base
URL and key come from the variables in ENDPOINTS. Such servers differ from OpenAI in small
ways (tool calls without ids, other finish reasons, no usage in a stream), which the parsing
below tolerates, and their errors become an LLMError that tells the user what to do.
"""

from __future__ import annotations

import functools
import json
import os
import uuid
from dataclasses import dataclass
from typing import Any

from .base import LLM, cancelled_response, elapsed_ms
from .datatypes import (
    AssistantMessage,
    LLMError,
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

# Endpoints the user points us at: provider -> (base URL variable, key variable, default base URL).
ENDPOINTS: dict[str, tuple[str, str, str | None]] = {
    "local": ("LOCAL_LLM_BASE_URL", "LOCAL_LLM_API_KEY", "http://localhost:11434/v1"),  # Ollama's address
    "compat": ("COMPAT_LLM_BASE_URL", "COMPAT_LLM_API_KEY", None),
}
# Sent when no key is set: many local servers want a key but accept any non-empty string.
PLACEHOLDER_KEY = "not-needed"

_STOP: dict[str, StopReason] = {
    "stop": "end",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
    # Names some local servers and gateways use instead.
    "eos": "end",
    "eos_token": "end",
    "end_turn": "end",
    "stop_sequence": "end",
    "tool_call": "tool_use",
    "max_tokens": "max_tokens",
}


def endpoint(provider: str) -> tuple[str, str]:
    """The base URL and key for "local" or "compat", read from the environment only."""
    url_var, key_var, default = ENDPOINTS[provider]
    url = (os.environ.get(url_var) or default or "").strip().rstrip("/")
    if not url:
        raise RuntimeError(f"Set {url_var} to the endpoint's base URL (it usually ends in /v1) to use {provider}: models.")
    return url, os.environ.get(key_var) or PLACEHOLDER_KEY


def _where(provider: str) -> str:
    return "local model server" if provider == "local" else "OpenAI-compatible endpoint"


def explain(err: Exception, provider: str, base_url: str, model: str | None) -> str | None:
    """One plain sentence for a failed call to a local or compat endpoint, or None if `err` is not one we know."""
    import openai

    where = _where(provider)
    url_var, key_var, _ = ENDPOINTS[provider]
    if isinstance(err, openai.APITimeoutError):
        return f"The {where} at {base_url} did not answer in time. A large model can be slow to load; try again or pass a longer timeout."
    if isinstance(err, openai.APIConnectionError):
        if provider == "local":
            return f"No local model server at {base_url}. Start one (with Ollama: `ollama serve`) or set {url_var} to where yours listens."
        return f"No OpenAI-compatible endpoint answers at {base_url}. Check {url_var}."
    if not isinstance(err, openai.APIStatusError):
        return None
    body = err.body
    if isinstance(body, dict):
        body = body.get("message") or body.get("error") or body.get("detail") or body
    detail = str(body).strip() if body else f"HTTP {err.status_code}"
    if err.status_code == 404:
        pull = f" With Ollama, run `ollama pull {model}`." if provider == "local" else ""
        return (f"The {where} at {base_url} has no model {model!r} ({detail}).{pull} "
                f"If the model is there, check {url_var}: the base URL usually ends in /v1.")
    if err.status_code in (401, 403):
        return f"The {where} at {base_url} refused the key ({err.status_code}: {detail}). Set {key_var} to the key it expects."
    return f"The {where} at {base_url} answered {err.status_code}: {detail}"


@dataclass(frozen=True)
class EndpointCheck:
    """What check_endpoint() found. `message` is one plain sentence to show the user either way."""

    ok: bool
    base_url: str
    message: str
    models: tuple[str, ...] = ()


def check_endpoint(provider: str = "local", *, model: str | None = None, timeout: float = 3.0) -> EndpointCheck:
    """Ask a local or compat endpoint for its models (GET {base}/models): one try, a short timeout.

    Cheap enough to run before a session, so a product can tell the user plainly that there is
    "No local model server at <url>". Pass `model` to check that the server also has that model.
    """
    import openai

    try:
        base_url, key = endpoint(provider)
    except RuntimeError as err:
        return EndpointCheck(False, "", str(err))
    where = _where(provider)

    def not_api(why: str) -> EndpointCheck:
        return EndpointCheck(False, base_url, f"Something answers at {base_url}, but not as an OpenAI-compatible API "
                                              f"(GET /models {why}). The base URL usually ends in /v1.")

    try:
        with openai.OpenAI(api_key=key, base_url=base_url, max_retries=0, timeout=timeout) as client:
            reply = client.models.with_raw_response.list().http_response
    except openai.NotFoundError:
        return not_api("gave 404")
    except openai.APIError as err:
        return EndpointCheck(False, base_url, explain(err, provider, base_url, model) or str(err))
    try:  # read by hand: a web page here would make the SDK's own parsing fail obscurely
        listed = reply.json().get("data")
    except (ValueError, AttributeError):
        listed = None
    if not isinstance(listed, list):
        return not_api("returned no model list")
    models = tuple(str(m["id"]) for m in listed if isinstance(m, dict) and m.get("id"))
    # Ollama lists a model pulled as "llama3.2" under "llama3.2:latest".
    if model and model not in models and f"{model}:latest" not in models:
        pull = f" With Ollama, run `ollama pull {model}`." if provider == "local" else ""
        names = ", ".join(models) if models else "none"
        return EndpointCheck(False, base_url, f"The {where} at {base_url} has no model {model!r} (it lists: {names}).{pull}", models)
    return EndpointCheck(True, base_url, f"A {where} answers at {base_url} with {len(models)} model(s).", models)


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
        if provider in ("openai", "compat"):
            request["reasoning_effort"] = effort
        elif provider == "openrouter":
            request["extra_body"] = {"reasoning": {"effort": effort}}
        # Not sent to a local server: there effort names are model-defined and a model without
        # thinking may refuse the request, so the server's own setting applies.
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


def new_call_id() -> str:
    """An id for a tool call that came without one: 9 letters and digits, the form Mistral's templates require."""
    return uuid.uuid4().hex[:9]


def _tool_call(wire: dict[str, Any]) -> ToolCall:
    """Read one tool call, mending what some local servers leave out.

    The mended call is written back into `wire`, the turn that is replayed next time, so the
    server sees the same id that the tool result answers.
    """
    if not wire.get("id"):  # missing or empty
        wire["id"] = new_call_id()
    wire.setdefault("type", "function")
    fn = wire["function"] = wire.get("function") or {}
    text = fn.get("arguments")
    if isinstance(text, dict):  # an object instead of a JSON string
        args, fn["arguments"] = text, json.dumps(text)
    else:
        try:
            args = json.loads(text or "{}")
        except json.JSONDecodeError:
            args = None
        if not isinstance(args, dict):
            args = {"_unparsed": text}
    return ToolCall(id=wire["id"], name=fn.get("name") or "", arguments=args)


def parse_response(raw: Any, provider: str, model: str, started: float) -> Response:
    """One assistant turn from a chat completion. Tool calls are read only from `tool_calls`:
    a weak model that writes a call as JSON in its text gets that text back, as text."""
    choice = raw.choices[0]
    message = choice.message
    if hasattr(message, "model_dump"):
        raw_message = message.model_dump(exclude_none=True, warnings=False)
    else:
        raw_message = dict(message)
    raw_message["role"] = "assistant"
    calls = [_tool_call(wire) for wire in raw_message.get("tool_calls") or []]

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

    refusal = _field(message, "refusal")
    stop = "refusal" if refusal else _STOP.get(choice.finish_reason or "", "other")
    if calls and stop in ("end", "other"):  # some servers say "stop", or nothing, after a tool call
        stop = "tool_use"
    elif stop == "tool_use" and not calls:  # announced a tool call but sent none
        stop = "other"
    extra = {"finish_reason": choice.finish_reason, "refusal": refusal}
    if u is None:
        extra["note"] = "the server reported no token usage, so the token counts are 0"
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
        extra=extra,
    )


def _plain_errors(call):
    """For a local or compat endpoint, turn the SDK's connection and HTTP errors into an LLMError
    that says what to do (see explain()). OpenAI and OpenRouter keep the SDK's own errors."""

    @functools.wraps(call)
    def wrapper(self: OpenAILLM, **kwargs: Any) -> Response:
        if self.provider not in ENDPOINTS:
            return call(self, **kwargs)
        import openai

        try:
            return call(self, **kwargs)
        except openai.APIError as err:
            message = explain(err, self.provider, self.base_url, self.model)
            if message is None:
                raise
            raise LLMError(message) from err

    return wrapper


class OpenAILLM(LLM):
    """OpenAI by default; provider="openrouter" for OpenRouter, "local" or "compat" for an endpoint
    set in the environment (see ENDPOINTS)."""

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
        if provider not in ("openai", "openrouter", *ENDPOINTS):
            raise ValueError(f"OpenAILLM serves openai, openrouter, local or compat, not {provider!r}")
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
            elif provider in ENDPOINTS:
                # Key and URL are passed explicitly, so OPENAI_API_KEY is never sent to this server.
                url, key = endpoint(provider)
                client = openai.OpenAI(api_key=key, base_url=url, max_retries=max_retries, timeout=timeout)
            else:
                client = openai.OpenAI(max_retries=max_retries, timeout=timeout)
        self._client = client
        self.base_url = str(getattr(client, "base_url", "")).rstrip("/")

    @_plain_errors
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

    @_plain_errors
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
                if chunk.usage is not None:  # only when the server honours stream_options
                    usage = chunk.usage.model_dump(exclude_none=True)
                for choice in chunk.choices or []:
                    finish = choice.finish_reason or finish
                    delta = choice.delta
                    if delta is None:  # some servers end with a choice that has no delta
                        continue
                    if delta.content:
                        if first is None:
                            first = elapsed_ms(started)
                        text.append(delta.content)
                        on_text(delta.content)
                    for tc in delta.tool_calls or []:
                        slot = calls.setdefault(tc.index, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                        slot["id"] = tc.id or slot["id"]
                        if tc.function is not None:
                            args = tc.function.arguments or ""  # some servers send an object, not a string
                            slot["function"]["name"] += tc.function.name or ""
                            slot["function"]["arguments"] += args if isinstance(args, str) else json.dumps(args)
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()
        message: dict[str, Any] = {"role": "assistant", "content": "".join(text) or None}
        if calls:
            message["tool_calls"] = [calls[i] for i in sorted(calls)]
        # Built without validation, as the SDK builds a reply: a local server's finish reason or a
        # tool call without an id would fail it, and parse_response mends both.
        whole = ChatCompletion.construct(**{
            "id": ident or "stream", "object": "chat.completion", "created": 0, "model": served,
            "choices": [{"index": 0, "message": message, "finish_reason": finish or "stop"}],
            "usage": usage or None,
        })
        response = parse_response(whole, self.provider, self.model, started)
        return Response(response.message, response.stop, response.usage, response.provider, response.model,
                        response.latency_ms, response.request_id, {**response.extra, "first_text_ms": first})
