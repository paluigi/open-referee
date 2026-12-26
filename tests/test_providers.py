import pytest

from open_referee.providers.adapters import FakeProvider, OpenAICompatibleProvider, extract_json
from open_referee.providers.base import ChatMessage, LLMError, ModelSpec
from open_referee.providers.usage import BudgetExceeded, UsageLedger


def spec(**kw):
    base: dict = dict(provider_name="fake", provider_type="openai_compatible", model="m")
    base.update(kw)
    return ModelSpec(**base)


async def test_fake_provider_queue():
    p = FakeProvider(spec(), ['{"a": 1}', "plain"])
    r1 = await p.complete([ChatMessage(role="user", content="x")], json_mode=True)
    r2 = await p.complete([ChatMessage(role="user", content="y")])
    assert r1.text == '{"a": 1}'
    assert r2.text == "plain"
    with pytest.raises(LLMError):
        await p.complete([ChatMessage(role="user", content="z")])


async def test_ledger_records_and_costs():
    led = UsageLedger(
        cap_usd=10.0, pricing={"fake/m": {"input_per_mtok": 3.0, "output_per_mtok": 15.0}}
    )
    s = spec()
    from open_referee.providers.base import LLMResponse, Usage

    await led.record(
        s, "strong", LLMResponse(text="x", usage=Usage(input_tokens=1_000_000, output_tokens=0))
    )
    await led.record(
        s, "small", LLMResponse(text="y", usage=Usage(input_tokens=0, output_tokens=1_000_000))
    )
    assert led.total_cost() == pytest.approx(18.0)
    assert led.by_role()["strong"]["input_tokens"] == 1_000_000


async def test_budget_cap_enforced():
    led = UsageLedger(
        cap_usd=1.0, pricing={"fake/m": {"input_per_mtok": 100.0, "output_per_mtok": 100.0}}
    )
    s = spec()
    with pytest.raises(BudgetExceeded):
        await led.check_budget(s, est_input_tokens=100_000, est_output_tokens=100_000)
    await led.check_budget(s, 0, 0)


async def test_ledger_accumulates_across_checks():
    led = UsageLedger(
        cap_usd=2.0, pricing={"fake/m": {"input_per_mtok": 10.0, "output_per_mtok": 0.0}}
    )
    s = spec()
    await led.record(
        s,
        "small",
        __import__("open_referee.providers.base", fromlist=["LLMResponse"]).LLMResponse(
            text="",
            usage=__import__("open_referee.providers.base", fromlist=["Usage"]).Usage(
                input_tokens=150_000, output_tokens=0
            ),
        ),
    )
    with pytest.raises(BudgetExceeded):
        await led.check_budget(s, 100_000, 0)


def test_extract_json_variants():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": {"b": 2}} hope that helps') == {"a": {"b": 2}}
    assert extract_json("[1, 2]") == [1, 2]
    import json

    with pytest.raises(json.JSONDecodeError):
        extract_json("no json here")


def test_openai_provider_requires_base_url():
    with pytest.raises(LLMError):
        OpenAICompatibleProvider(spec(base_url=None))


async def test_complete_json_repair_failure_raises_llmerror(test_config):
    """A model that never produces JSON must fail as LLMError (stages catch
    it and degrade) — never as a raw JSONDecodeError that kills the run."""
    from open_referee.config import ModelRole
    from open_referee.pipeline.orchestrator import RolePool
    from open_referee.providers import LLMError

    pool = RolePool.build(test_config, {ModelRole.STRONG})
    strong = pool.providers[ModelRole.STRONG]
    strong.queue("not json at all, just prose")
    strong.queue("still not json, sorry")
    try:
        with pytest.raises(LLMError):
            await pool.complete_json(ModelRole.STRONG, "system", "user")
    finally:
        await pool.close()


async def test_role_pool_preserves_reasoning_effort(test_config):
    from open_referee.config import ModelRole
    from open_referee.pipeline.orchestrator import RolePool
    from open_referee.providers.factory import provider_for_role

    test_config.llm.roles[ModelRole.STRONG].reasoning_effort = "high"
    _, f_spec = provider_for_role(test_config, ModelRole.STRONG)
    assert f_spec.reasoning_effort == "high"

    pool = RolePool.build(test_config, {ModelRole.STRONG})
    assert pool.specs[ModelRole.STRONG].reasoning_effort == "high"
    strong = pool.providers[ModelRole.STRONG]
    strong.queue('{"ok": true}')
    try:
        out = await pool.complete_json(
            ModelRole.STRONG, "s", "u", call_type="whole_paper_verify", max_tokens=8192
        )
        assert out == {"ok": True}
        assert strong.call_opts[-1]["max_tokens"] == 8192
        assert strong.call_opts[-1]["reasoning_effort"] == "high"
        # Adaptive thinking scales light calls down while respecting the role's ceiling
        strong.queue('{"items": []}')
        await pool.complete_json(ModelRole.STRONG, "s", "u", call_type="copyedit")
        assert strong.call_opts[-1]["reasoning_effort"] == "low"
    finally:
        await pool.close()


async def test_adapters_respect_per_call_budgets_reasoning_and_gemini_thoughts():
    import json

    import httpx
    import respx

    from open_referee.providers.adapters import (
        AnthropicProvider,
        GeminiProvider,
        OllamaProvider,
    )

    msg = [ChatMessage(role="user", content="hello")]

    with respx.mock:
        # 1. Ollama uses per-call max_tokens in options.num_predict
        ollama_route = respx.post("http://localhost:11434/api/chat").mock(
            return_value=httpx.Response(
                200,
                json={"message": {"content": '{"ok": 1}'}, "prompt_eval_count": 5, "eval_count": 3},
            )
        )
        op = OllamaProvider(
            spec(provider_type="ollama", base_url="http://localhost:11434", max_tokens=1024)
        )
        try:
            await op.complete(msg, json_mode=True, max_tokens=8192)
            sent = json.loads(ollama_route.calls.last.request.content)
            assert sent["options"]["num_predict"] == 8192
        finally:
            await op.close()

        # 2. Anthropic: per-call max_tokens, thinking enabled, no '{' prefill, filter thinking
        anth_route = respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "thinking", "thinking": "step by step..."},
                        {"type": "text", "text": '{"ok": 2}'},
                    ],
                    "usage": {"input_tokens": 10, "output_tokens": 20},
                },
            )
        )
        ap = AnthropicProvider(
            spec(provider_type="anthropic", api_key="k", max_tokens=1024, temperature=0.2)
        )
        try:
            resp = await ap.complete(msg, json_mode=True, max_tokens=12288, reasoning_effort="high")
            sent = json.loads(anth_route.calls.last.request.content)
            assert sent["max_tokens"] == 12288
            assert sent["temperature"] == 1.0
            assert sent["thinking"] == {"type": "enabled", "budget_tokens": 10240}
            assert sent["messages"][-1]["role"] == "user"  # no assistant '{' prefill
            assert resp.text == '{"ok": 2}'
        finally:
            await ap.close()

        # 3. Gemini uses per-call maxOutputTokens, sets thinkingConfig, skips thought parts
        gem_route = respx.post(
            "https://generativelanguage.googleapis.com/v1beta/models/m:generateContent?key=k"
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"thought": True, "text": "internal reasoning {broken"},
                                    {"text": '{"ok": 3}'},
                                ]
                            }
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 20},
                },
            )
        )
        gp = GeminiProvider(spec(provider_type="gemini", api_key="k", max_tokens=1024))
        try:
            resp = await gp.complete(
                msg, json_mode=True, max_tokens=6144, reasoning_effort="medium"
            )
            sent = json.loads(gem_route.calls.last.request.content)
            assert sent["generationConfig"]["maxOutputTokens"] == 6144
            assert sent["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 4096}
            assert resp.text == '{"ok": 3}'
        finally:
            await gp.close()
