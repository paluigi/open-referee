"""Tests for Phase 3: deferred appendix proof linking & prompt-cached full-paper context."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from open_referee.config import Config
from open_referee.ingestion.artifacts import extract_theorems, resolve_cross_referenced_envs
from open_referee.ingestion.readers import document_from_markdown
from open_referee.pipeline.claims import _definitions_for
from open_referee.pipeline.orchestrator import FULL_PAPER_CONTEXT_MAX_CHARS, ReviewPipeline
from open_referee.providers.adapters import (
    AnthropicProvider,
    GeminiProvider,
    OpenAICompatibleProvider,
)
from open_referee.providers.base import ChatMessage, ModelSpec


def test_deferred_appendix_proof_linking_and_definitions_pack():
    md = """# Paper

## 2. Main Results

Assumption A. The matrix M is symmetric positive definite.

Lemma 1. Every eigenvalue of M is strictly positive.

Theorem 1. Under Assumption A, the iteration converges to x*.

## Appendix A. Deferred Proofs

Proof of Theorem 1. By Lemma 1, all eigenvalues of M are positive, so the
step shrinks the error. Q.E.D.
"""
    doc = document_from_markdown(md, source_format="md")
    doc.theorems = extract_theorems(doc)

    thm1 = next(t for t in doc.theorems if t.label == "Theorem 1")
    assert thm1.proof is not None
    assert "By Lemma 1" in thm1.proof

    # Cross-referenced envs resolve Lemma 1 and Assumption A
    xref = resolve_cross_referenced_envs(
        doc, "Theorem 1 relies on Assumption A and Lemma 1.", exclude_label="Theorem 1"
    )
    assert "Assumption A" in xref
    assert "Lemma 1" in xref

    # _definitions_for attaches the linked deferred proof when claim components omit it
    claim = {
        "id": "cl01",
        "type": "theorem_proof",
        "anchor": "Theorem 1. Under Assumption A, the iteration converges to x*.",
        "components": {
            "statement": "Theorem 1. Under Assumption A, the iteration converges to x*."
        },
    }
    pack = _definitions_for(doc, claim)
    assert "Linked proof of Theorem 1" in pack
    assert "By Lemma 1" in pack
    assert "Assumption A" in pack


def test_full_paper_prefix_modes(test_config):
    short_doc = document_from_markdown("# Title\n\nShort body text.", source_format="md")
    long_doc = document_from_markdown(
        "# Title\n\n" + ("x" * (FULL_PAPER_CONTEXT_MAX_CHARS + 500)), source_format="md"
    )

    # Default "auto": active on standard/deep for <= 80k chars, off for fast or > 80k chars
    assert test_config.review.full_paper_context == "auto"
    assert ReviewPipeline(test_config, depth="standard").full_paper_prefix(short_doc) is not None
    assert ReviewPipeline(test_config, depth="deep").full_paper_prefix(short_doc) is not None
    assert ReviewPipeline(test_config, depth="fast").full_paper_prefix(short_doc) is None
    assert ReviewPipeline(test_config, depth="standard").full_paper_prefix(long_doc) is None

    # "never": always disabled
    cfg_never = Config.model_validate(test_config.model_dump())
    cfg_never.review.full_paper_context = "never"
    assert ReviewPipeline(cfg_never, depth="deep").full_paper_prefix(short_doc) is None

    # "always": enabled even on fast or long papers
    cfg_always = Config.model_validate(test_config.model_dump())
    cfg_always.review.full_paper_context = "always"
    assert ReviewPipeline(cfg_always, depth="fast").full_paper_prefix(long_doc) is not None


@pytest.mark.asyncio
async def test_prompt_caching_headers_and_cached_token_tracking():
    msgs = [
        ChatMessage(role="system", content="FULL PAPER TEXT", cache_prefix=True),
        ChatMessage(role="system", content="You are a verifier."),
        ChatMessage(role="user", content="Verify claim 1."),
    ]
    with respx.mock:
        # Anthropic: emits cache_control ephemeral on cache_prefix & tracks cached tokens
        anth = respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": '{"comments": []}'}],
                    "usage": {
                        "input_tokens": 200,
                        "output_tokens": 10,
                        "cache_read_input_tokens": 15000,
                    },
                },
            )
        )
        ap = AnthropicProvider(
            ModelSpec(provider_name="a", provider_type="anthropic", model="claude", api_key="k")
        )
        try:
            resp = await ap.complete(msgs, json_mode=True)
            sent = json.loads(anth.calls.last.request.content)
            assert isinstance(sent["system"], list)
            assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
            assert "cache_control" not in sent["system"][1]
            assert resp.usage.cached_input_tokens == 15000
        finally:
            await ap.close()

        # OpenAI-compatible: tracks prompt_tokens_details.cached_tokens
        respx.post("https://api.example/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"ok": 1}'}}],
                    "usage": {
                        "prompt_tokens": 15200,
                        "completion_tokens": 10,
                        "prompt_tokens_details": {"cached_tokens": 14000},
                    },
                },
            )
        )
        op = OpenAICompatibleProvider(
            ModelSpec(
                provider_name="o",
                provider_type="openai_compatible",
                model="m",
                base_url="https://api.example/v1",
            )
        )
        try:
            resp = await op.complete(msgs, json_mode=True)
            assert resp.usage.cached_input_tokens == 14000
        finally:
            await op.close()

        # Gemini: tracks cachedContentTokenCount
        respx.post(
            "https://generativelanguage.googleapis.com/v1beta/models/g:generateContent?key=k"
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": '{"ok": 2}'}]}}],
                    "usageMetadata": {
                        "promptTokenCount": 15200,
                        "candidatesTokenCount": 10,
                        "cachedContentTokenCount": 13000,
                    },
                },
            )
        )
        gp = GeminiProvider(
            ModelSpec(provider_name="g", provider_type="gemini", model="g", api_key="k")
        )
        try:
            resp = await gp.complete(msgs, json_mode=True)
            assert resp.usage.cached_input_tokens == 13000
        finally:
            await gp.close()
