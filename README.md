# agentllm

One small interface over four model providers, used by every project in this folder: Anthropic, OpenAI, Google Gemini and OpenRouter. It also has a scripted model for tests that need no key and no network.

Each project keeps its own copy under `src/<project>/llm/` (vendored), so a project can be cloned and run on its own. This folder is where that copy is developed and tested.

## What it does

- Sends a system prompt, a conversation and a tool list, and returns one assistant turn: text, tool calls, a stop reason, token usage and cost.
- Keeps each provider's own form of the assistant turn and sends it back unchanged on the next call, so Claude's thinking blocks and Gemini's thought signatures are preserved.
- Works out cost from a versioned price table (`prices.json`). OpenRouter's own reported cost wins when present. A model missing from the table gets a cost of `None`, never an estimate.
- Uses only each provider's official Python SDK: `anthropic`, `openai` (also for OpenRouter, which documents it), and `google-genai`.

## Choosing a model

Pass a `provider:model` string, or set `LLM_MODEL`:

```
anthropic:claude-opus-5-5        # the default
openai:<model id>
gemini:<model id>
openrouter:<vendor>/<model id>
```

Keys come only from environment variables: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) and `OPENROUTER_API_KEY`. Nothing here reads or writes a key file.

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

## Tests

```
uv run pytest
```

The adapter tests drive the real SDK clients through a fake HTTP transport, so they check the exact request each SDK sends and parse real response shapes, with no key and no network.
