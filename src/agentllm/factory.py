"""Build an LLM from a "provider:model" string.

    anthropic:claude-opus-5-5
    openai:<model id>
    gemini:<model id>
    openrouter:<vendor>/<model id>
    local:<model name>                 (a server you run: Ollama, LM Studio, llama.cpp, vLLM)
    compat:<model id>                  (any other OpenAI-compatible endpoint, e.g. a LiteLLM gateway)
    scripted:<path to a JSON script>   (offline: no key, no network)

The default comes from the LLM_MODEL environment variable, then falls back to
Claude Opus 5.5. Keys are read from each SDK's usual environment variable:
ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY (or GOOGLE_API_KEY) and
OPENROUTER_API_KEY. local: calls LOCAL_LLM_BASE_URL (default http://localhost:11434/v1,
Ollama) with LOCAL_LLM_API_KEY if set; compat: calls COMPAT_LLM_BASE_URL with
COMPAT_LLM_API_KEY. Nothing here reads or writes a key file.
"""

from __future__ import annotations

import os
from typing import Any

from .base import LLM

DEFAULT_SPEC = "anthropic:claude-opus-5-5"
PROVIDERS = ("anthropic", "openai", "gemini", "openrouter", "local", "compat", "scripted")
KEY_VARS = {
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY",),
    # Optional for these two, so ask has_credentials() rather than checking KEY_VARS yourself.
    "local": ("LOCAL_LLM_API_KEY",),
    "compat": ("COMPAT_LLM_API_KEY",),
    "scripted": (),
}


def parse_spec(spec: str) -> tuple[str, str]:
    provider, sep, model = spec.partition(":")
    if not sep or not model:
        raise ValueError(f"expected 'provider:model', got {spec!r}")
    provider = provider.strip().lower()
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; expected one of {', '.join(PROVIDERS)}")
    return provider, model.strip()


def default_spec(env_var: str = "LLM_MODEL") -> str:
    return os.environ.get(env_var) or DEFAULT_SPEC


def has_credentials(provider: str) -> bool:
    """True when a call can be made: the key is set, or none is needed.

    local needs no key; whether a server is running is for check_endpoint() to say.
    compat needs COMPAT_LLM_BASE_URL, as there is no default gateway.
    """
    if provider in ("scripted", "local"):
        return True
    if provider == "compat":
        return bool(os.environ.get("COMPAT_LLM_BASE_URL"))
    return any(os.environ.get(v) for v in KEY_VARS[provider])


def make_llm(spec: str | None = None, **kwargs: Any) -> LLM:
    provider, model = parse_spec(spec or default_spec())
    if provider == "scripted":
        from .scripted import ScriptedLLM

        return ScriptedLLM.from_file(model, **kwargs)
    if provider == "anthropic":
        from .anthropic_llm import AnthropicLLM

        return AnthropicLLM(model, **kwargs)
    if provider in ("openai", "openrouter", "local", "compat"):
        from .openai_llm import OpenAILLM

        return OpenAILLM(model, provider=provider, **kwargs)
    from .gemini_llm import GeminiLLM

    return GeminiLLM(model, **kwargs)
