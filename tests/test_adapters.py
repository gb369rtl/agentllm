"""Adapter tests against the real SDK clients with a fake HTTP transport.

No keys and no network: each test captures the JSON body the SDK sends and
returns a canned provider response, so both directions of every conversion are
checked against the SDK's own serialisation.
"""

from __future__ import annotations

import json

import anthropic
import httpx2
import openai
import pytest
from google.genai import types as gtypes

from agentllm import AssistantMessage, ToolResult, ToolResultsMessage, ToolSpec, UserMessage
from agentllm.anthropic_llm import AnthropicLLM
from agentllm.gemini_llm import build_config, parse_response as gemini_parse, to_contents
from agentllm.openai_llm import OpenAILLM

LOOKUP = ToolSpec(
    name="lookup_order",
    description="Order status by number",
    input_schema={
        "type": "object",
        "properties": {"order_id": {"type": "integer"}},
        "required": ["order_id"],
        "additionalProperties": False,
    },
    read_only=True,
)


class Capture:
    def __init__(self, replies: list[dict]):
        self.replies = list(replies)
        self.bodies: list[dict] = []
        self.paths: list[str] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.bodies.append(json.loads(request.content or b"{}"))
        self.paths.append(request.url.path)
        return httpx2.Response(200, json=self.replies.pop(0), headers={"request-id": "req_test"})


def anthropic_message(content: list[dict], stop: str, model: str = "claude-opus-5-5") -> dict:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 120,
            "output_tokens": 30,
            "cache_read_input_tokens": 1000,
            "cache_creation_input_tokens": 200,
        },
    }


def test_anthropic_tool_round_trip():
    cap = Capture(
        [
            anthropic_message(
                [
                    {"type": "thinking", "thinking": "", "signature": "sig-abc"},
                    {"type": "text", "text": "Let me check."},
                    {"type": "tool_use", "id": "toolu_1", "name": "lookup_order", "input": {"order_id": 4471}},
                ],
                "tool_use",
            ),
            anthropic_message([{"type": "text", "text": "It shipped."}], "end_turn"),
        ]
    )
    client = anthropic.Anthropic(
        api_key="test", http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(cap))
    )
    llm = AnthropicLLM("claude-opus-5-5", client=client)

    first = llm.complete(system="Be brief.", messages=[UserMessage("Where is 4471?")], tools=[LOOKUP], effort="high")
    assert first.stop == "tool_use"
    assert first.tool_calls[0].name == "lookup_order"
    assert first.tool_calls[0].arguments == {"order_id": 4471}
    # 120 x $4 + 30 x $20 + 1000 x $0.20 + 200 x $5, per million
    assert first.usage.cost_usd == pytest.approx((120 * 4 + 30 * 20 + 1000 * 0.2 + 200 * 5) / 1e6)

    body = cap.bodies[0]
    assert "/v1/messages" in cap.paths[0]
    assert body["model"] == "claude-opus-5-5"
    assert body["fallbacks"] == "default"  # refusal fallback on by default for Opus 5.5
    assert body["output_config"] == {"effort": "high"}
    assert body["tools"][0]["input_schema"]["required"] == ["order_id"]
    assert "temperature" not in body and "thinking" not in body

    history = [
        UserMessage("Where is 4471?"),
        first.message,
        ToolResultsMessage((ToolResult("toolu_1", "lookup_order", '{"status": "shipped"}'),)),
    ]
    second = llm.complete(system="Be brief.", messages=history, tools=[LOOKUP])
    assert second.text == "It shipped." and second.stop == "end"

    sent = cap.bodies[1]["messages"]
    # The thinking block goes back unchanged, signature included.
    assert sent[1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig-abc"}
    assert sent[2]["content"][0]["type"] == "tool_result"
    assert sent[2]["content"][0]["tool_use_id"] == "toolu_1"


def test_anthropic_json_schema_and_refusal():
    cap = Capture(
        [
            {
                **anthropic_message([], "refusal"),
                "stop_details": {"type": "refusal", "category": "cyber", "explanation": "declined"},
            }
        ]
    )
    client = anthropic.Anthropic(
        api_key="test", http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(cap))
    )
    llm = AnthropicLLM("claude-haiku-5-5", client=client)
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
    resp = llm.complete(system="s", messages=[UserMessage("q")], json_schema=schema)
    assert resp.stop == "refusal"
    assert resp.extra["stop_details"]["category"] == "cyber"
    assert cap.bodies[0]["output_config"]["format"]["schema"] == schema
    assert "fallbacks" not in cap.bodies[0]  # Haiku 5.5 has no server-side fallback
    # Haiku 5.5 cache prices are not in the table, so a call that used the
    # cache has an unknown cost rather than a guessed one.
    assert resp.usage.cost_usd == pytest.approx((120 * 0.10 + 30 * 0.50 + 1000 * 0.01 + 200 * 0.125) / 1e6)


def openai_completion(message: dict, finish: str, usage: dict | None = None) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": usage
        or {
            "prompt_tokens": 500,
            "completion_tokens": 40,
            "total_tokens": 540,
            "prompt_tokens_details": {"cached_tokens": 300},
            "completion_tokens_details": {"reasoning_tokens": 10},
        },
    }


@pytest.mark.parametrize("provider", ["openai", "openrouter"])
def test_openai_compatible_round_trip(provider, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    usage = None
    if provider == "openrouter":
        usage = {"prompt_tokens": 500, "completion_tokens": 40, "total_tokens": 540, "cost": 0.0123}
    cap = Capture(
        [
            openai_completion(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_9",
                            "type": "function",
                            "function": {"name": "lookup_order", "arguments": '{"order_id": 4471}'},
                        }
                    ],
                },
                "tool_calls",
                usage,
            ),
            openai_completion({"role": "assistant", "content": "It shipped."}, "stop", usage),
        ]
    )
    client = openai.OpenAI(
        api_key="test",
        base_url="https://example.test/v1",
        http_client=openai.DefaultHttpxClient(transport=httpx2.MockTransport(cap)),
    )
    llm = OpenAILLM("test-model", provider=provider, client=client)
    first = llm.complete(system="Be brief.", messages=[UserMessage("Where is 4471?")], tools=[LOOKUP], effort="low")
    assert first.stop == "tool_use"
    assert first.tool_calls[0].arguments == {"order_id": 4471}

    body = cap.bodies[0]
    assert body["messages"][0] == {"role": "system", "content": "Be brief."}
    assert body["tools"][0]["function"]["name"] == "lookup_order"
    if provider == "openai":
        assert body["max_completion_tokens"] == 16000 and body["reasoning_effort"] == "low"
        assert first.usage.input_tokens == 200 and first.usage.cache_read_tokens == 300
        assert first.usage.cost_usd is None  # no OpenAI prices in the table yet
    else:
        assert body["max_tokens"] == 16000
        assert body["reasoning"] == {"effort": "low"} and body["usage"] == {"include": True}
        assert first.usage.cost_usd == pytest.approx(0.0123)
        assert first.usage.cost_source == "provider_reported"

    history = [
        UserMessage("Where is 4471?"),
        first.message,
        ToolResultsMessage((ToolResult("call_9", "lookup_order", "shipped"),)),
    ]
    second = llm.complete(system="Be brief.", messages=history, tools=[LOOKUP])
    assert second.text == "It shipped."
    sent = cap.bodies[1]["messages"]
    assert sent[2]["tool_calls"][0]["id"] == "call_9"
    assert sent[3] == {"role": "tool", "tool_call_id": "call_9", "content": "shipped"}


def test_gemini_conversion_and_parse():
    config = build_config(
        system="Be brief.", tools=[LOOKUP], max_tokens=1000, json_schema=None, effort="low", types=gtypes
    )
    assert config.automatic_function_calling.disable is True
    assert config.tools[0].function_declarations[0].parameters_json_schema["required"] == ["order_id"]
    assert config.thinking_config.thinking_level.value == "LOW"

    raw = gtypes.GenerateContentResponse.model_validate(
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"text": "thinking...", "thought": True},
                            {
                                "function_call": {"id": "fc1", "name": "lookup_order", "args": {"order_id": 4471}},
                                "thought_signature": "c2ln",
                            },
                        ],
                    },
                    "finish_reason": "STOP",
                }
            ],
            "usage_metadata": {
                "prompt_token_count": 400,
                "cached_content_token_count": 100,
                "candidates_token_count": 20,
                "thoughts_token_count": 50,
            },
            "model_version": "gemini-test",
        }
    )
    resp = gemini_parse(raw, "gemini-test", 0.0)
    assert resp.stop == "tool_use"
    assert resp.text == ""  # thought parts are not answer text
    assert resp.tool_calls[0].id == "fc1"
    assert resp.usage.input_tokens == 300 and resp.usage.output_tokens == 70

    contents = to_contents(
        [
            UserMessage("Where is 4471?"),
            resp.message,
            ToolResultsMessage((ToolResult("fc1", "lookup_order", "shipped"),)),
        ],
        gtypes,
    )
    # The model's own Content is replayed, so the thought signature survives.
    assert contents[1].parts[1].thought_signature == b"sig"
    fr = contents[2].parts[0].function_response
    assert fr.id == "fc1" and fr.response == {"output": "shipped"}


def test_cross_provider_history_is_rebuilt():
    """A turn produced by one provider is rebuilt, not replayed, for another."""
    from agentllm import ToolCall
    from agentllm.anthropic_llm import to_wire_messages

    foreign = AssistantMessage("hi", (ToolCall("c1", "lookup_order", {"order_id": 1}),), raw={"x": 1}, provider="openai")
    wire = to_wire_messages([UserMessage("q"), foreign])
    assert wire[1]["content"] == [
        {"type": "text", "text": "hi"},
        {"type": "tool_use", "id": "c1", "name": "lookup_order", "input": {"order_id": 1}},
    ]
