"""Build an LLM from a "provider:model" string.

    anthropic:claude-opus-5-5
    openai:<model id>
    gemini:<model id>
    openrouter:<vendor>/<model id>
    scripted:<path to a JSON script>   (offline: no key, no network)

The default comes from the LLM_MODEL environment variable, then falls back to
Claude Opus 5.5. Keys are read from each SDK's usual environment variable:
ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY (or GOOGLE_API_KEY) and
OPENROUTER_API_KEY. Nothing here reads or writes a key file.
"""

from __future__ import annotations

import os
from typing import Any

from .base import LLM

DEFAULT_SPEC = "anthropic:claude-opus-5-5"
PROVIDERS = ("anthropic", "openai", "gemini", "openrouter", "scripted")
KEY_VARS = {
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY",),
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
    return provider == "scripted" or any(os.environ.get(v) for v in KEY_VARS[provider])


def make_llm(spec: str | None = None, **kwargs: Any) -> LLM:
    provider, model = parse_spec(spec or default_spec())
    if provider == "scripted":
        from .scripted import ScriptedLLM

        return ScriptedLLM.from_file(model, **kwargs)
    if provider == "anthropic":
        from .anthropic_llm import AnthropicLLM

        return AnthropicLLM(model, **kwargs)
    if provider in ("openai", "openrouter"):
        from .openai_llm import OpenAILLM

        return OpenAILLM(model, provider=provider, **kwargs)
    from .gemini_llm import GeminiLLM

    return GeminiLLM(model, **kwargs)
