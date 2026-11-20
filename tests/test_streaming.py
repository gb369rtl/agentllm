"""stream(): text arrives piece by piece, tool calls and usage survive, and a stream can be cancelled.

Anthropic and OpenAI run through their real SDKs over a fake HTTP transport that
answers with server-sent events, so the SDK calls themselves are checked.
"""

from __future__ import annotations

import json

import anthropic
import httpx2 as httpx  # the provider SDKs moved to httpx2
import openai
from google.genai import types as gtypes

from agentllm import ScriptedLLM, Turn, UserMessage
from agentllm.anthropic_llm import AnthropicLLM
from agentllm.gemini_llm import GeminiLLM
from agentllm.openai_llm import OpenAILLM


def sse(events: list[tuple[str | None, dict | str]]) -> bytes:
    out = []
    for name, data in events:
        if name:
            out.append(f"event: {name}")
        out.append(f"data: {data if isinstance(data, str) else json.dumps(data)}")
        out.append("")
    return ("\n".join(out) + "\n").encode()


def anthropic_events(text_pieces, tool=None, model="claude-haiku-5-5"):
    ev = [("message_start", {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": model,
                                                                   "content": [], "stop_reason": None, "stop_sequence": None,
                                                                   "usage": {"input_tokens": 12, "output_tokens": 1}}}),
          ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})]
    ev += [("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": t}}) for t in text_pieces]
    ev.append(("content_block_stop", {"type": "content_block_stop", "index": 0}))
    stop = "end_turn"
    if tool:
        stop = "tool_use"
        ev += [("content_block_start", {"type": "content_block_start", "index": 1,
                                        "content_block": {"type": "tool_use", "id": "toolu_1", "name": tool[0], "input": {}}}),
               ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": json.dumps(tool[1])}}),
               ("content_block_stop", {"type": "content_block_stop", "index": 1})]
    ev += [("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 9}}),
           ("message_stop", {"type": "message_stop"})]
    return sse(ev)


def anthropic_client(body: bytes, seen: list):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    return anthropic.Anthropic(api_key="test-key", http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_anthropic_streams_text_and_keeps_the_tool_call():
    seen: list = []
    llm = AnthropicLLM("claude-haiku-5-5", client=anthropic_client(anthropic_events(["Let me ", "check."], ("lookup_order", {"order_id": 4471})), seen))
    pieces: list[str] = []
    r = llm.stream(system="s", messages=[UserMessage("where is 4471?")], on_text=pieces.append)
    assert pieces == ["Let me ", "check."] and r.message.text == "Let me check."
    assert r.message.tool_calls[0].name == "lookup_order" and r.message.tool_calls[0].arguments == {"order_id": 4471}
    assert r.stop == "tool_use" and r.usage.input_tokens == 12 and r.extra["first_text_ms"] is not None
    assert json.loads(seen[0].content)["stream"] is True


def test_anthropic_fallback_models_stream_through_the_beta_endpoint():
    seen: list = []
    llm = AnthropicLLM("claude-opus-5-5", client=anthropic_client(anthropic_events(["Hi."], model="claude-opus-5-5"), seen))
    r = llm.stream(system="s", messages=[UserMessage("hi")], on_text=lambda t: None)
    body = json.loads(seen[0].content)
    assert r.message.text == "Hi." and body["fallbacks"] == "default"
    assert "server-side-fallback" in seen[0].headers.get("anthropic-beta", "")


def test_a_cancelled_anthropic_stream_keeps_what_arrived():
    seen: list = []
    llm = AnthropicLLM("claude-haiku-5-5", client=anthropic_client(anthropic_events(["One. ", "Two. ", "Three."]), seen))
    pieces: list[str] = []
    r = llm.stream(system="s", messages=[UserMessage("count")], on_text=pieces.append, cancelled=lambda: len(pieces) >= 2)
    assert r.stop == "cancelled" and r.message.text == "One. Two. " and not r.message.tool_calls


def openai_body(provider_cost: float | None = None) -> bytes:
    def chunk(delta, finish=None, usage=None, choices=True):
        return {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0, "model": "gpt-x",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}] if choices else [], "usage": usage}

    usage = {"prompt_tokens": 20, "completion_tokens": 7, "total_tokens": 27, "prompt_tokens_details": {"cached_tokens": 5}}
    if provider_cost is not None:
        usage["cost"] = provider_cost
    events = [(None, chunk({"role": "assistant", "content": "Checking"})), (None, chunk({"content": " now."})),
              (None, chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "lookup_order", "arguments": "{\"order"}}]})),
              (None, chunk({"tool_calls": [{"index": 0, "function": {"arguments": "_id\": 4471}"}}]}, finish="tool_calls")),
              (None, chunk({}, usage=usage, choices=False)), (None, "[DONE]")]
    return sse(events)


def openai_client(body: bytes, seen: list, base_url=None):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    return openai.OpenAI(api_key="test-key", base_url=base_url, http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_openai_streams_text_tool_calls_and_usage():
    seen: list = []
    llm = OpenAILLM("gpt-x", client=openai_client(openai_body(), seen))
    pieces: list[str] = []
    r = llm.stream(system="s", messages=[UserMessage("where is 4471?")], on_text=pieces.append)
    assert pieces == ["Checking", " now."] and r.message.tool_calls[0].arguments == {"order_id": 4471}
    assert (r.usage.input_tokens, r.usage.cache_read_tokens, r.usage.output_tokens) == (15, 5, 7) and r.stop == "tool_use"
    body = json.loads(seen[0].content)
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}


def test_openrouter_stream_keeps_the_reported_cost():
    seen: list = []
    llm = OpenAILLM("some/model", provider="openrouter", client=openai_client(openai_body(0.0021), seen, "https://openrouter.ai/api/v1"))
    r = llm.stream(system="s", messages=[UserMessage("hi")], on_text=lambda t: None)
    assert r.usage.cost_usd == 0.0021 and r.usage.cost_source == "provider_reported"


class FakeGemini:
    def __init__(self, chunks):
        self.chunks = chunks
        self.models = self

    def generate_content_stream(self, model, contents, config):
        yield from self.chunks


def test_gemini_streams_and_keeps_every_part():
    chunks = [
        gtypes.GenerateContentResponse(candidates=[gtypes.Candidate(content=gtypes.Content(role="model", parts=[gtypes.Part(text="Looking ")]))]),
        gtypes.GenerateContentResponse(candidates=[gtypes.Candidate(content=gtypes.Content(role="model", parts=[
            gtypes.Part(text="it up."), gtypes.Part(function_call=gtypes.FunctionCall(name="lookup_order", args={"order_id": 4471}))]),
            finish_reason="STOP")],
            usage_metadata=gtypes.GenerateContentResponseUsageMetadata(prompt_token_count=30, candidates_token_count=6), model_version="gemini-x"),
    ]
    llm = GeminiLLM("gemini-x", client=FakeGemini(chunks))
    pieces: list[str] = []
    r = llm.stream(system="s", messages=[UserMessage("where is 4471?")], on_text=pieces.append)
    assert pieces == ["Looking ", "it up."] and r.message.tool_calls[0].name == "lookup_order"
    assert len(r.message.raw.parts) == 3 and r.usage.input_tokens == 30


def test_scripted_streams_word_by_word_and_can_be_cancelled():
    llm = ScriptedLLM([Turn("Your order is on its way. It arrives Friday.")])
    pieces: list[str] = []
    r = llm.stream(system="s", messages=[UserMessage("hi")], on_text=pieces.append, cancelled=lambda: len(pieces) >= 5)
    assert "".join(pieces) == "Your order is on its " and r.stop == "cancelled"
    whole = ScriptedLLM([Turn("Done.")]).stream(system="s", messages=[UserMessage("hi")], on_text=lambda t: None)
    assert whole.message.text == "Done." and whole.stop == "end" and whole.extra["first_text_ms"] is not None
