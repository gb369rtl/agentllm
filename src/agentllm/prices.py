"""Cost from a versioned price table.

Cost is worked out from token counts and the table in prices.json. When a
provider reports the exact cost of a call itself (OpenRouter does), that figure
wins. When any needed price is missing, the cost is None, never an estimate.
A local model (the "local" provider) costs nothing: cost_usd 0.0, billing "local".
"""

from __future__ import annotations

import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from .datatypes import Usage

PER_MILLION = 1_000_000


@lru_cache(maxsize=None)
def _load(path: str | None) -> dict[str, dict[str, Any]]:
    if path:
        text = Path(path).read_text(encoding="utf-8")
    else:
        # Found next to this module, so the package still works when copied
        # into another project under a different name.
        text = Path(__file__).with_name("prices.json").read_text(encoding="utf-8")
    return json.loads(text)["models"]


def price_for(provider: str, model: str, table_path: str | None = None) -> dict[str, Any] | None:
    return _load(table_path).get(f"{provider}:{model}")


def priced(usage: Usage, provider: str, model: str, table_path: str | None = None) -> Usage:
    """Return `usage` with cost_usd filled from the table, or left None if unknown."""
    if provider == "local":
        # A model the user runs themselves has no provider bill, even for a cancelled stream.
        return replace(usage, cost_usd=0.0, cost_source="local", billing="local")
    if usage.cost_usd is not None:
        return usage
    entry = price_for(provider, model, table_path)
    if entry is None:
        return _with_cost(usage, None, "unknown")

    input_price, output_price = entry["input"], entry["output"]
    cache_read, cache_write = entry.get("cache_read"), entry.get("cache_write")
    threshold = entry.get("long_context_threshold")
    prompt_size = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
    if threshold is not None and prompt_size > threshold:
        input_price, output_price = entry["long_input"], entry["long_output"]
        cache_read = entry.get("long_cache_read", cache_read)
        cache_write = entry.get("long_cache_write", cache_write)

    parts = [
        (usage.input_tokens, input_price),
        (usage.output_tokens, output_price),
        (usage.cache_read_tokens, cache_read),
        (usage.cache_write_tokens, cache_write),
    ]
    total = 0.0
    for tokens, price in parts:
        if tokens == 0:
            continue
        if price is None:
            return _with_cost(usage, None, "unknown")
        total += tokens * price / PER_MILLION
    return _with_cost(usage, total, "price_table")


def _with_cost(usage: Usage, cost: float | None, source: str) -> Usage:
    return replace(usage, cost_usd=cost, cost_source=source)
