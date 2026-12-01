"""local: and compat: against a fake OpenAI-compatible server on 127.0.0.1.

The server is http.server in a thread. It answers GET /v1/models and POST /v1/chat/completions
from canned replies, with the quirks local servers show: tool calls without ids, other finish
reasons, no usage in a stream, Ollama's 404 for a model that is not pulled. The real openai SDK
talks to it over a socket, so nothing is stubbed between agentllm and HTTP. No key, no network.
"""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import openai
import pytest

from agentllm import (
    LLMError,
    ToolResult,
    ToolResultsMessage,
    ToolSpec,
    Usage,
    UserMessage,
    check_endpoint,
    has_credentials,
    make_llm,
    parse_spec,
    priced,
)

LOOKUP = ToolSpec("lookup_order", "Order status by number",
                  {"type": "object", "properties": {"order_id": {"type": "integer"}}, "required": ["order_id"]})
MODELS = ("qwen3:8b", "llama3.2:latest")


class Handler(BaseHTTPRequestHandler):
    server: FakeServer

    def log_message(self, *args) -> None:
        pass

    def send(self, status: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self.server.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, None))
        if self.path.startswith("/web/"):  # a web app that answers every path with a page
            return self.send(200, b"<html>a web page</html>", "text/html")
        if self.path != "/v1/models":
            return self.send(404, b"404 page not found", "text/plain")
        models = [{"id": m, "object": "model", "created": 0, "owned_by": "library"} for m in MODELS]
        self.send(200, json.dumps({"object": "list", "data": models}).encode())

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
        if self.path != "/v1/chat/completions":
            return self.send(404, b"404 page not found", "text/plain")
        if body["model"] not in MODELS:  # what Ollama answers for a model that is not pulled
            error = {"message": f'model "{body["model"]}" not found, try pulling it first', "type": "api_error", "param": None, "code": None}
            return self.send(404, json.dumps({"error": error}).encode())
        self.send(*self.server.replies.pop(0))


class FakeServer(ThreadingHTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.replies: list[tuple[int, bytes, str]] = []
        self.requests: list[tuple[str, dict, dict | None]] = []  # path, headers, JSON body

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"


@pytest.fixture
def server(monkeypatch):
    srv = FakeServer()
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", srv.url)
    monkeypatch.delenv("LOCAL_LLM_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-the-users-openai-key")  # must never reach a local server
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield srv
    srv.shutdown()
    srv.server_close()


def completion(message: dict, finish: str | None = "stop", usage: dict | None = None) -> tuple[int, bytes, str]:
    body = {"id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "qwen3:8b",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage}
    return 200, json.dumps(body).encode(), "application/json"


def chunk(delta: dict | None, finish: str | None = None, usage: dict | None = None) -> dict:
    choices = [] if delta is None and finish is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
    return {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0, "model": "qwen3:8b", "choices": choices, "usage": usage}


def sse(chunks: list[dict]) -> tuple[int, bytes, str]:
    events = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return 200, events.encode(), "text/event-stream"


def local(model: str = "qwen3:8b", **kwargs):
    return make_llm(f"local:{model}", max_retries=0, **kwargs)


def test_local_needs_no_key_and_defaults_to_ollama(monkeypatch):
    for var in ("LOCAL_LLM_BASE_URL", "LOCAL_LLM_API_KEY", "COMPAT_LLM_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    assert parse_spec("local:qwen3:8b") == ("local", "qwen3:8b")
    assert has_credentials("local") and not has_credentials("compat")
    llm = make_llm("local:llama3.2")
    assert llm.spec == "local:llama3.2" and llm.base_url == "http://localhost:11434/v1"
    with pytest.raises(RuntimeError, match="Set COMPAT_LLM_BASE_URL"):
        make_llm("compat:some-model")
    assert check_endpoint("compat").message.startswith("Set COMPAT_LLM_BASE_URL")
    monkeypatch.setenv("COMPAT_LLM_BASE_URL", "https://gateway.example/v1")
    assert has_credentials("compat")


def test_a_local_answer_costs_nothing_and_no_real_key_is_sent(server, monkeypatch):
    server.replies.append(completion({"role": "assistant", "content": "Hello."}, usage={"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}))
    r = local().complete(system="Be brief.", messages=[UserMessage("hi")], effort="high")
    assert (r.text, r.stop, r.provider, r.model) == ("Hello.", "end", "local", "qwen3:8b")
    assert (r.usage.input_tokens, r.usage.output_tokens) == (12, 3)
    assert (r.usage.cost_usd, r.usage.cost_source, r.usage.billing) == (0.0, "local", "local")
    path, headers, body = server.requests[-1]
    assert path == "/v1/chat/completions" and body["max_tokens"] == 16000 and body["messages"][0]["content"] == "Be brief."
    assert "reasoning_effort" not in body and "reasoning" not in body  # effort is left to the local server
    assert headers["authorization"] == "Bearer not-needed"

    monkeypatch.setenv("LOCAL_LLM_API_KEY", "lm-studio")
    server.replies.append(completion({"role": "assistant", "content": "Hi."}))
    assert local().complete(system="s", messages=[UserMessage("hi")]).text == "Hi."
    assert server.requests[-1][1]["authorization"] == "Bearer lm-studio"


def test_tool_calls_without_ids_get_ids_that_survive_the_round_trip(server):
    server.replies += [
        completion({"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "lookup_order", "arguments": {"order_id": 4471}}},  # no id, no type, an object
            {"id": "", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id": 12}'}},
        ]}, finish="stop"),  # "stop", not "tool_calls", as some servers say
        completion({"role": "assistant", "content": "Both shipped."}),
    ]
    llm = local()
    first = llm.complete(system="s", messages=[UserMessage("Where are 4471 and 12?")], tools=[LOOKUP])
    assert first.stop == "tool_use"
    assert [c.arguments for c in first.tool_calls] == [{"order_id": 4471}, {"order_id": 12}]
    ids = [c.id for c in first.tool_calls]
    assert all(len(i) == 9 and i.isalnum() for i in ids) and ids[0] != ids[1]

    results = ToolResultsMessage(tuple(ToolResult(c.id, c.name, "shipped") for c in first.tool_calls))
    second = llm.complete(system="s", messages=[UserMessage("Where are 4471 and 12?"), first.message, results], tools=[LOOKUP])
    assert (second.text, second.stop) == ("Both shipped.", "end")
    sent = server.requests[-1][2]["messages"]
    assert [c["id"] for c in sent[2]["tool_calls"]] == ids and [m["tool_call_id"] for m in sent[3:]] == ids
    assert sent[2]["tool_calls"][0] == {"id": ids[0], "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id": 4471}'}}
    assert server.requests[-2][2]["tools"][0]["function"]["name"] == "lookup_order"


def test_a_tool_call_written_as_text_is_reported_as_text(server):
    text = '{"name": "lookup_order", "arguments": {"order_id": 4471}}'
    server.replies.append(completion({"role": "assistant", "content": text}))
    r = local().complete(system="s", messages=[UserMessage("Where is 4471?")], tools=[LOOKUP])
    assert (r.text, r.tool_calls, r.stop) == (text, (), "end")


@pytest.mark.parametrize("finish, stop", [("eos", "end"), ("length", "max_tokens"), ("max_tokens", "max_tokens"),
                                          (None, "other"), ("tool_calls", "other"), ("abort", "other")])
def test_finish_reason_variants(server, finish, stop):
    server.replies.append(completion({"role": "assistant", "content": "x"}, finish=finish))
    r = local().complete(system="s", messages=[UserMessage("hi")])
    assert r.stop == stop and r.extra["finish_reason"] == finish


def test_a_stream_with_usage(server):
    usage = {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}
    server.replies.append(sse([chunk({"role": "assistant", "content": "Hel"}), chunk({"content": "lo."}), chunk({}, finish="stop"), chunk(None, usage=usage)]))
    pieces: list[str] = []
    r = local().stream(system="s", messages=[UserMessage("hi")], on_text=pieces.append)
    assert pieces == ["Hel", "lo."] and (r.text, r.stop) == ("Hello.", "end") and r.extra["first_text_ms"] is not None
    assert (r.usage.input_tokens, r.usage.output_tokens, r.usage.cost_usd, r.usage.billing) == (9, 2, 0.0, "local")
    assert "note" not in r.extra
    body = server.requests[-1][2]
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}


def test_a_stream_without_usage_and_a_tool_call_without_an_id(server):
    server.replies.append(sse([
        chunk({"role": "assistant", "tool_calls": [{"index": 0, "function": {"name": "lookup_order", "arguments": '{"order_id": '}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": "4471}"}}]}),
        {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0, "model": "qwen3:8b",
         "choices": [{"index": 0, "finish_reason": "tool_call"}]},  # a last choice with no delta, and a finish reason OpenAI never sends
    ]))
    r = local().stream(system="s", messages=[UserMessage("Where is 4471?")], on_text=lambda t: None, tools=[LOOKUP])
    assert r.stop == "tool_use" and r.tool_calls[0].arguments == {"order_id": 4471}
    assert r.tool_calls[0].id and r.message.raw["tool_calls"][0]["id"] == r.tool_calls[0].id
    assert (r.usage.input_tokens, r.usage.output_tokens) == (0, 0) and "no token usage" in r.extra["note"]
    assert (r.usage.cost_usd, r.usage.billing) == (0.0, "local")


def test_a_cancelled_local_stream_is_still_free(server):
    server.replies.append(sse([chunk({"content": "One. "}), chunk({"content": "Two. "}), chunk({"content": "Three."}, finish="stop")]))
    pieces: list[str] = []
    r = local().stream(system="s", messages=[UserMessage("count")], on_text=pieces.append, cancelled=lambda: len(pieces) >= 2)
    assert (r.stop, r.text, r.tool_calls) == ("cancelled", "One. Two. ", ())
    assert (r.usage.cost_usd, r.usage.billing) == (0.0, "local")


def test_a_model_that_is_not_there_is_a_plain_error(server):
    llm = local("qwen3:14b")
    with pytest.raises(LLMError) as caught:
        llm.complete(system="s", messages=[UserMessage("hi")])
    assert str(caught.value) == (
        f"The local model server at {server.url} has no model 'qwen3:14b' (model \"qwen3:14b\" not found, try pulling it first). "
        "With Ollama, run `ollama pull qwen3:14b`. If the model is there, check LOCAL_LLM_BASE_URL: the base URL usually ends in /v1."
    )
    assert isinstance(caught.value.__cause__, openai.NotFoundError)
    with pytest.raises(LLMError, match="has no model 'qwen3:14b'"):
        llm.stream(system="s", messages=[UserMessage("hi")], on_text=lambda t: None)

    check = check_endpoint(model="qwen3:14b")
    assert not check.ok and check.models == MODELS
    assert check.message == f"The local model server at {server.url} has no model 'qwen3:14b' (it lists: qwen3:8b, llama3.2:latest). With Ollama, run `ollama pull qwen3:14b`."
    assert check_endpoint(model="llama3.2").ok  # Ollama's ":latest" is implied


def test_other_server_errors_carry_the_servers_own_words(server):
    server.replies.append((400, json.dumps({"error": "registry.ollama.ai/library/gemma2:2b does not support tools"}).encode(), "application/json"))
    with pytest.raises(LLMError) as caught:
        local().complete(system="s", messages=[UserMessage("hi")], tools=[LOOKUP])
    assert str(caught.value) == f"The local model server at {server.url} answered 400: registry.ollama.ai/library/gemma2:2b does not support tools"


def test_no_server_is_a_plain_error(monkeypatch):
    with socket.socket() as s:  # a port nothing listens on
        s.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{s.getsockname()[1]}/v1"
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    with pytest.raises(LLMError) as caught:
        local().complete(system="s", messages=[UserMessage("hi")])
    assert str(caught.value) == f"No local model server at {url}. Start one (with Ollama: `ollama serve`) or set LOCAL_LLM_BASE_URL to where yours listens."
    assert isinstance(caught.value.__cause__, openai.APIConnectionError)
    check = check_endpoint()
    assert not check.ok and check.message == str(caught.value)


def test_check_endpoint_lists_the_models(server, monkeypatch):
    check = check_endpoint()
    assert check.ok and check.models == MODELS and check.base_url == server.url
    assert check.message == f"A local model server answers at {server.url} with 2 model(s)."
    assert server.requests[-1][0] == "/v1/models" and server.requests[-1][1]["authorization"] == "Bearer not-needed"
    root = server.url.removesuffix("/v1")
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", root)  # a common mistake
    assert check_endpoint().message == (f"Something answers at {root}, but not as an OpenAI-compatible API (GET /models gave 404). "
                                        "The base URL usually ends in /v1.")
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", f"{root}/web")
    page = check_endpoint()
    assert not page.ok and "(GET /models returned no model list)" in page.message


def test_compat_is_priced_from_the_table_or_not_at_all(server, monkeypatch, tmp_path):
    monkeypatch.setenv("COMPAT_LLM_BASE_URL", server.url)
    monkeypatch.setenv("COMPAT_LLM_API_KEY", "gateway-key")
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}
    server.replies += [completion({"role": "assistant", "content": "a"}, usage=usage), completion({"role": "assistant", "content": "b"}, usage=usage)]
    r = make_llm("compat:qwen3:8b", max_retries=0).complete(system="s", messages=[UserMessage("hi")], effort="low")
    assert r.provider == "compat" and (r.usage.cost_usd, r.usage.cost_source, r.usage.billing) == (None, "unknown", "api")
    _, headers, body = server.requests[-1]
    assert headers["authorization"] == "Bearer gateway-key" and body["reasoning_effort"] == "low"

    table = tmp_path / "prices.json"
    table.write_text(json.dumps({"models": {"compat:qwen3:8b": {"input": 1.0, "output": 2.0}}}), encoding="utf-8")
    r = make_llm("compat:qwen3:8b", max_retries=0, price_table=str(table)).complete(system="s", messages=[UserMessage("hi")])
    assert r.usage.cost_usd == pytest.approx((1000 * 1.0 + 100 * 2.0) / 1e6) and r.usage.cost_source == "price_table"


def test_local_and_api_usage_add_up():
    free = priced(Usage(input_tokens=10, output_tokens=5), "local", "qwen3:8b")
    paid = priced(Usage(input_tokens=1_000_000), "anthropic", "claude-opus-5-5")
    assert Usage().billing == "api" and paid.billing == "api"
    assert (free + free).billing == "local" and (free + free).cost_usd == 0.0
    both = free + paid
    assert both.billing == "mixed" and both.cost_usd == pytest.approx(4.0)
