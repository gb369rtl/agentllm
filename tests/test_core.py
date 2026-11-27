from __future__ import annotations

import pytest

from agentllm import ScriptedLLM, ScriptExhausted, ToolSpec, Turn, Usage, UserMessage, make_llm, parse_spec, priced


def test_parse_spec():
    assert parse_spec("anthropic:claude-opus-5-5") == ("anthropic", "claude-opus-5-5")
    assert parse_spec("openrouter:anthropic/claude-opus-5.5") == ("openrouter", "anthropic/claude-opus-5.5")
    with pytest.raises(ValueError):
        parse_spec("claude-opus-5-5")
    with pytest.raises(ValueError):
        parse_spec("mistral:large")
    assert parse_spec("scripted:C:/x/demo.json") == ("scripted", "C:/x/demo.json")


def test_default_spec_comes_from_env(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "anthropic:claude-haiku-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert make_llm().spec == "anthropic:claude-haiku-5-5"


def test_openrouter_requires_its_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        make_llm("openrouter:some/model")


def test_price_table_and_long_context_tier():
    u = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert priced(u, "anthropic", "claude-opus-5-5").cost_usd == pytest.approx(24.0)
    # Haiku 5.5 charges a higher rate once the prompt passes 100K tokens.
    small = priced(Usage(input_tokens=50_000, output_tokens=1000), "anthropic", "claude-haiku-5-5")
    large = priced(Usage(input_tokens=150_000, output_tokens=1000), "anthropic", "claude-haiku-5-5")
    assert small.cost_usd == pytest.approx(50_000 * 0.10 / 1e6 + 1000 * 0.50 / 1e6)
    assert large.cost_usd == pytest.approx(150_000 * 0.50 / 1e6 + 1000 * 2.50 / 1e6)


def test_unknown_model_cost_is_none_not_a_guess():
    u = priced(Usage(input_tokens=10, output_tokens=10), "openai", "some-model")
    assert u.cost_usd is None and u.cost_source == "unknown"
    assert (u + Usage(cost_usd=1.0)).cost_usd is None


def test_scripted_llm_records_requests_and_runs_out():
    tool = ToolSpec("t", "a tool", {"type": "object", "properties": {}})
    llm = ScriptedLLM([Turn(tool_calls=[("t", {"a": 1})]), Turn(text="done")])
    r1 = llm.complete(system="s", messages=[UserMessage("go")], tools=[tool])
    assert r1.stop == "tool_use" and r1.tool_calls[0].arguments == {"a": 1}
    r2 = llm.complete(system="s", messages=[UserMessage("go")])
    assert r2.stop == "end" and r2.text == "done" and r2.usage.cost_usd == 0.0
    assert len(llm.requests) == 2 and llm.requests[0].tools == (tool,)
    with pytest.raises(ScriptExhausted):
        llm.complete(system="s", messages=[UserMessage("go")])


def test_scripted_llm_from_a_file(tmp_path):
    script = tmp_path / "demo.json"
    script.write_text('[{"tool_calls": [["t", {"a": 1}]]}, {"text": "done"}]', encoding="utf-8")
    llm = make_llm(f"scripted:{script}")
    assert llm.complete(system="s", messages=[UserMessage("go")]).tool_calls[0].arguments == {"a": 1}
    assert llm.complete(system="s", messages=[UserMessage("go")]).text == "done"


def test_scripted_llm_can_be_a_function():
    llm = ScriptedLLM(lambda req: Turn(text=f"echo {req.messages[-1].text}"))
    assert llm.complete(system="s", messages=[UserMessage("hi")]).text == "echo hi"


def test_haiku_5_5_cache_tokens_are_priced_at_both_rate_cards():
    """Cache reads are 0.1x and 5-minute cache writes 1.25x the input rate, on each of Haiku 5.5's two rate cards."""
    short = priced(Usage(input_tokens=1_000, output_tokens=1_000, cache_read_tokens=10_000, cache_write_tokens=2_000), "anthropic", "claude-haiku-5-5")
    assert short.cost_usd == pytest.approx((1_000 * 0.10 + 1_000 * 0.50 + 10_000 * 0.01 + 2_000 * 0.125) / 1e6)
    long = priced(Usage(input_tokens=1_000, output_tokens=1_000, cache_read_tokens=150_000), "anthropic", "claude-haiku-5-5")
    assert long.cost_usd == pytest.approx((1_000 * 0.50 + 1_000 * 2.50 + 150_000 * 0.05) / 1e6)
