# agentllm

One small interface over four model providers, used by every project in this folder: Anthropic, OpenAI, Google Gemini and OpenRouter. It also runs models you host yourself through any OpenAI-compatible server (Ollama, LM Studio, llama.cpp, vLLM), and has a scripted model for tests that need no key and no network.

Each project keeps its own copy under `src/<project>/llm/` (vendored), so a project can be cloned and run on its own. This folder is where that copy is developed and tested.

## What it does

- Sends a system prompt, a conversation and a tool list, and returns one assistant turn: text, tool calls, a stop reason, token usage and cost.
- Keeps each provider's own form of the assistant turn and sends it back unchanged on the next call, so Claude's thinking blocks and Gemini's thought signatures are preserved.
- Works out cost from a versioned price table (`prices.json`). OpenRouter's own reported cost wins when present. A model missing from the table gets a cost of `None`, never an estimate.
- Uses only each provider's official Python SDK: `anthropic`, `openai` (also for OpenRouter, which documents it, and for local servers), and `google-genai`.

## Choosing a model

Pass a `provider:model` string, or set `LLM_MODEL`:

```
anthropic:claude-opus-5-5        # the default
openai:<model id>
gemini:<model id>
openrouter:<vendor>/<model id>
local:<model name>               # a server you run; see "Local models" below
compat:<model id>                # any other OpenAI-compatible endpoint, such as a LiteLLM gateway
```

Keys come only from environment variables: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), `OPENROUTER_API_KEY`, and the optional `LOCAL_LLM_API_KEY` and `COMPAT_LLM_API_KEY`. Nothing here reads or writes a key file.

```python
from agentllm import make_llm, ToolSpec, UserMessage

llm = make_llm("anthropic:claude-opus-5-5")
reply = llm.complete(system="Be brief.", messages=[UserMessage("Hello")])
print(reply.text, reply.usage.cost_usd)

# Streaming: each piece of text as it arrives; the same Response at the end.
reply = llm.stream(system="Be brief.", messages=[UserMessage("Hello")], on_text=print,
                   cancelled=lambda: caller_interrupted)   # polled between pieces; stops the stream early
print(reply.stop, reply.extra["first_text_ms"])           # "cancelled" if it was stopped
```

A stream that is cancelled returns the text received so far, no tool calls, and no usage (the provider never reported it). Every provider streams natively; the scripted model streams word by word, with optional `first_text_delay` and `piece_delay` to stand in for a real model's timing.

## Provider notes

- **Anthropic.** Claude Opus 5.5 has thinking always on and accepts no `temperature`, so neither is sent. Depth is set with `effort`. For Opus 5.5 and Sonnet 5.5 the server-side refusal fallback (`fallbacks: "default"`) is on by default; pass `refusal_fallback=False` to turn it off. The system prompt and history are marked for prompt caching.
- **OpenAI.** Chat Completions with function tools. `effort` maps to `reasoning_effort`.
- **OpenRouter.** The same format at `https://openrouter.ai/api/v1`, with usage accounting switched on so each response carries its exact cost.
- **Gemini.** Automatic function calling is switched off, because the caller runs the tool loop. `effort` maps to Gemini's thinking level.

## Local models (Ollama, LM Studio, vLLM)

`local:<model>` talks to any server that offers an OpenAI-compatible `/v1/chat/completions`. The model name is the server's own, and everything after the first colon belongs to it: `local:qwen3:8b`, `local:llama3.2`.

| Variable | Default | Meaning |
|---|---|---|
| `LOCAL_LLM_BASE_URL` | `http://localhost:11434/v1` (Ollama) | The server's base URL, usually ending in `/v1` |
| `LOCAL_LLM_API_KEY` | a placeholder | Only needed if you started the server with a key |

No key is needed, so `has_credentials("local")` is always True. Many servers want some key but accept any string, so a placeholder is sent when `LOCAL_LLM_API_KEY` is unset. Your `OPENAI_API_KEY` is never sent to a local server.

**Ollama** listens on `http://localhost:11434/v1`, the default:

```
ollama serve                      # unless the Ollama app already runs it
ollama pull qwen3:8b
export LLM_MODEL=local:qwen3:8b
```

**LM Studio** serves on `http://localhost:1234/v1`. Load a model, then start the server on the Developer tab or with `lms server start`. Use the model id the server lists at `/v1/models`:

```
export LOCAL_LLM_BASE_URL=http://localhost:1234/v1
export LLM_MODEL=local:<model id>
```

**vLLM** serves on `http://localhost:8000/v1`. Tool calls need `--enable-auto-tool-choice` and the `--tool-call-parser` that fits the model:

```
vllm serve Qwen/Qwen2.5-7B-Instruct --enable-auto-tool-choice --tool-call-parser hermes
export LOCAL_LLM_BASE_URL=http://localhost:8000/v1
export LLM_MODEL=local:Qwen/Qwen2.5-7B-Instruct
```

**llama.cpp**'s `llama-server` listens on `http://localhost:9931/v1` in current builds (older builds used port 8080; it prints its address when it starts).

**Check before you start.** `check_endpoint()` asks the server for its models (`GET {base}/models`, one try, a 3-second timeout) and returns a sentence you can show the user as it is:

```python
from agentllm import check_endpoint

check = check_endpoint(model="qwen3:8b")    # model is optional
if not check.ok:
    print(check.message)  # No local model server at http://localhost:11434/v1. Start one (with Ollama: `ollama serve`) or set LOCAL_LLM_BASE_URL to where yours listens.
```

A failed call raises `LLMError` with the same kind of sentence: no server at that address, no such model (with the `ollama pull` to run), the key refused, or the server's own error text. The SDK's exception stays attached as `__cause__`.

**Cost.** A local model costs nothing on the provider's side: its usage has `cost_usd == 0.0` and `billing == "local"`, even for a cancelled stream. Show that instead of a price:

```python
def cost_label(u: Usage) -> str:
    if u.billing == "local":
        return "local model, no API cost"
    if u.cost_usd is None:
        return "cost unknown"
    return f"${u.cost_usd:.4f}" + (" for the API calls; local-model calls are free" if u.billing == "mixed" else "")
```

Every other provider's usage has `billing == "api"`. Adding a local usage to an API one gives `"mixed"`, with `cost_usd` the API part. A running total seeded with `Usage(cost_usd=0.0)` counts as `"api"`, so adding local calls to it gives `"mixed"`; seed a local run's total with `Usage(cost_usd=0.0, billing="local")`.

**What to expect from a local model.**

- Weak local models often fail at tool calls: they answer in prose, invent arguments, or write the call as JSON in their reply. agentllm never turns text into a tool call, so such a reply comes back as text with stop `"end"`. Prefer a model trained for tool use, and expect more failed turns than with a hosted model.
- Ollama's default context is 4096 tokens, which an agent's system prompt and tools can fill. Start it with more, for example `OLLAMA_CONTEXT_LENGTH=32768 ollama serve`.
- A server may refuse a request whose prompt plus `max_tokens` (16,000 by default here) exceeds the model's context. Pass a smaller `max_tokens`.
- `effort` is not sent to a local server, because effort names are model-defined there and a model that cannot think may refuse the request. The server's own setting applies.
- Differences between servers are smoothed over: a tool call without an id gets one (kept the same when the turn is sent back), unfamiliar finish reasons map to the nearest stop reason or `"other"`, and a stream with no usage reports 0 tokens with `extra["note"]` saying so.

**A gateway: `compat:<model>`.** For a paid OpenAI-compatible endpoint, such as a LiteLLM proxy (`http://localhost:4000` by default), set `COMPAT_LLM_BASE_URL` (required) and `COMPAT_LLM_API_KEY`. It works like `local:` except that `effort` is sent as `reasoning_effort`, and the cost comes from `prices.json` under `compat:<model>` (or your own table, through `price_table=`). A model missing from the table gets a cost of `None`.

## Tests

```
uv run pytest
```

The adapter tests drive the real SDK clients through a fake HTTP transport, so they check the exact request each SDK sends and parse real response shapes, with no key and no network. The local-model tests run a small fake OpenAI-compatible server on 127.0.0.1 inside the test, with the quirks real local servers show.
