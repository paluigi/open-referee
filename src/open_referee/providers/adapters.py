"""Provider adapters.

All adapters share retry/backoff and convert backend-specific payloads into
:class:`LLMResponse`. Images on messages are only honored by vision-capable
calls; text-only backends raise if images are present.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from collections.abc import Sequence
from typing import Any

import httpx

from open_referee.providers.base import (
    ChatMessage,
    ChatProvider,
    LLMError,
    LLMResponse,
    ModelSpec,
    Usage,
)

logger = logging.getLogger(__name__)


class HTTPChatProvider(ChatProvider):
    """Base with shared retry/backoff logic."""

    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self._client = httpx.AsyncClient(timeout=spec.timeout_s)

    async def close(self) -> None:
        await self._client.aclose()

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_mode: bool = False,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        delay = 1.0
        last_err: Exception | None = None
        for attempt in range(self.spec.max_retries + 1):
            try:
                return await self._complete_once(
                    messages,
                    json_mode=json_mode,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                )
            except (httpx.HTTPError, LLMError) as e:
                last_err = e
                if attempt < self.spec.max_retries:
                    logger.warning(
                        "%s/%s attempt %d failed (%s: %s); retrying in %.0fs",
                        self.spec.provider_name,
                        self.spec.model,
                        attempt + 1,
                        type(e).__name__,
                        str(e)[:120],
                        delay,
                    )
                    await asyncio.sleep(delay)
                    delay *= 2
        raise LLMError(
            f"{self.spec.provider_name}/{self.spec.model} failed after retries: {last_err}"
        )

    async def _complete_once(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_mode: bool,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:  # pragma: no cover - interface
        raise NotImplementedError


_THINKING_BUDGETS: dict[str, int] = {
    "none": 0,
    "off": 0,
    "minimal": 0,
    "low": 1024,
    "medium": 4096,
    "high": 10240,
    "xhigh": 16384,
}


def _effective_max_tokens(spec: ModelSpec, max_tokens: int | None) -> int:
    return max_tokens or spec.call_max_tokens or spec.max_tokens


def _effective_effort(spec: ModelSpec, reasoning_effort: str | None) -> str | None:
    eff = reasoning_effort if reasoning_effort is not None else spec.reasoning_effort
    if eff and eff.strip().lower() == "auto":
        return None
    return eff


def _check_no_images(messages: Sequence[ChatMessage]) -> None:
    if any(m.images for m in messages):
        raise LLMError("This provider does not support image inputs")


def _usage(inp: Any, out: Any, cached: Any = 0) -> Usage:
    return Usage(
        input_tokens=int(inp or 0),
        output_tokens=int(out or 0),
        cached_input_tokens=int(cached or 0),
    )


class OpenAICompatibleProvider(HTTPChatProvider):
    """openai_compatible and vllm backends (and most aggregators)."""

    def __init__(self, spec: ModelSpec):
        super().__init__(spec)
        if not spec.base_url:
            raise LLMError(f"Provider '{spec.provider_name}' needs a base_url")
        self._url = spec.base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {spec.api_key}"} if spec.api_key else {}

    async def _complete_once(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_mode: bool,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        def content_of(m: ChatMessage) -> Any:
            if m.images:
                parts: list[dict[str, Any]] = [{"type": "text", "text": m.content}]
                for img in m.images:
                    parts.append({"type": "image_url", "image_url": {"url": img}})
                return parts
            return m.content

        eff_max = _effective_max_tokens(self.spec, max_tokens)
        eff_effort = _effective_effort(self.spec, reasoning_effort)
        payload: dict[str, Any] = {
            "model": self.spec.model,
            "messages": [{"role": m.role, "content": content_of(m)} for m in messages],
            "temperature": self.spec.temperature,
            "max_tokens": eff_max,
        }
        if eff_effort:
            payload["reasoning_effort"] = eff_effort
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        r = await self._client.post(self._url, json=payload, headers=self._headers)
        r.raise_for_status()
        data = r.json()
        try:
            text = data["choices"][0]["message"]["content"] or ""
            usage = data.get("usage", {})
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            return LLMResponse(
                text=text,
                usage=_usage(usage.get("prompt_tokens"), usage.get("completion_tokens"), cached),
                raw=data,
            )
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"Malformed response from {self.spec.provider_name}: {e}") from e


class OllamaProvider(HTTPChatProvider):
    """Native Ollama /api/chat (no API key needed)."""

    def __init__(self, spec: ModelSpec):
        super().__init__(spec)
        if not spec.base_url:
            spec.base_url = "http://localhost:11434"
            self.spec = spec
        self._url = spec.base_url.rstrip("/") + "/api/chat"

    async def _complete_once(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_mode: bool,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        eff_max = _effective_max_tokens(self.spec, max_tokens)
        payload: dict[str, Any] = {
            "model": self.spec.model,
            "messages": [
                {
                    "role": m.role,
                    "content": m.content,
                    **({"images": [i.split(",")[-1] for i in m.images]} if m.images else {}),
                }
                for m in messages
            ],
            "stream": False,
            "format": "json" if json_mode else None,
            "options": {"temperature": self.spec.temperature, "num_predict": eff_max},
        }
        payload = {k: v for k, v in payload.items() if v is not None}
        r = await self._client.post(self._url, json=payload)
        r.raise_for_status()
        data = r.json()
        return LLMResponse(
            text=data.get("message", {}).get("content", ""),
            usage=_usage(data.get("prompt_eval_count"), data.get("eval_count")),
            raw=data,
        )


class AnthropicProvider(HTTPChatProvider):
    URL = "https://api.anthropic.com/v1/messages"

    async def _complete_once(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_mode: bool,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        sys_msgs = [m for m in messages if m.role == "system"]
        has_cache_prefix = any(m.cache_prefix for m in sys_msgs)
        system: str | list[dict[str, Any]] = (
            [
                {
                    "type": "text",
                    "text": m.content,
                    **({"cache_control": {"type": "ephemeral"}} if m.cache_prefix else {}),
                }
                for m in sys_msgs
            ]
            if has_cache_prefix
            else "\n\n".join(m.content for m in sys_msgs)
        )
        turns: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "system":
                continue
            if m.images:
                blocks: list[dict[str, Any]] = []
                for img in m.images:
                    header, b64 = _split_data_url(img)
                    blocks.append(
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": header, "data": b64},
                        }
                    )
                blocks.append({"type": "text", "text": m.content})
                turns.append({"role": m.role, "content": blocks})
            else:
                turns.append({"role": m.role, "content": m.content})
        eff_max = _effective_max_tokens(self.spec, max_tokens)
        eff_effort = _effective_effort(self.spec, reasoning_effort)
        thinking_budget = 0
        if eff_effort:
            target = _THINKING_BUDGETS.get(eff_effort.lower(), 0)
            if target >= 1024 and eff_max > 1024:
                thinking_budget = min(target, eff_max - 1024)
        payload: dict[str, Any] = {
            "model": self.spec.model,
            "max_tokens": eff_max,
            "temperature": 1.0 if thinking_budget >= 1024 else self.spec.temperature,
            "messages": turns,
        }
        if thinking_budget >= 1024:
            payload["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
        if system:
            payload["system"] = system
        prefill = json_mode and thinking_budget < 1024
        if prefill:
            # Anthropic has no json mode; instruct + prefill assistant brace
            # (disallowed when extended thinking is enabled).
            payload["messages"] = turns + [{"role": "assistant", "content": "{"}]
        headers = {
            "x-api-key": self.spec.api_key or "",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        r = await self._client.post(self.URL, json=payload, headers=headers)
        r.raise_for_status()
        data = r.json()
        text = "".join(
            b.get("text", "") for b in data.get("content", []) if b.get("type", "text") == "text"
        )
        if prefill and text and not text.lstrip().startswith("{"):
            text = "{" + text
        usage = data.get("usage", {})
        return LLMResponse(
            text=text,
            usage=_usage(
                usage.get("input_tokens"),
                usage.get("output_tokens"),
                usage.get("cache_read_input_tokens"),
            ),
            raw=data,
        )


class GeminiProvider(HTTPChatProvider):
    def _url(self, method: str) -> str:
        return (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.spec.model}:{method}?key={self.spec.api_key}"
        )

    async def _complete_once(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_mode: bool,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        contents: list[dict[str, Any]] = []
        system_parts: list[str] = []
        for m in messages:
            if m.role == "system":
                system_parts.append(m.content)
                continue
            parts: list[dict[str, Any]] = []
            for img in m.images:
                header, b64 = _split_data_url(img)
                parts.append({"inline_data": {"mime_type": header, "data": b64}})
            parts.append({"text": m.content})
            contents.append({"role": "model" if m.role == "assistant" else "user", "parts": parts})
        eff_max = _effective_max_tokens(self.spec, max_tokens)
        eff_effort = _effective_effort(self.spec, reasoning_effort)
        gen_cfg: dict[str, Any] = {
            "temperature": self.spec.temperature,
            "maxOutputTokens": eff_max,
        }
        if eff_effort and eff_effort.lower() in _THINKING_BUDGETS:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": _THINKING_BUDGETS[eff_effort.lower()]}
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if json_mode:
            payload["generationConfig"]["responseMimeType"] = "application/json"
        r = await self._client.post(self._url("generateContent"), json=payload)
        r.raise_for_status()
        data = r.json()
        try:
            cand = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in cand if not p.get("thought"))
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"Malformed Gemini response: {e}") from e
        usage = data.get("usageMetadata", {})
        return LLMResponse(
            text=text,
            usage=_usage(
                usage.get("promptTokenCount"),
                usage.get("candidatesTokenCount"),
                usage.get("cachedContentTokenCount"),
            ),
            raw=data,
        )


class FakeProvider(HTTPChatProvider):
    """Scripted provider for tests: pops queued responses in order."""

    def __init__(self, spec: ModelSpec, responses: list[str] | None = None):
        super().__init__(spec)
        self.responses = list(responses or [])
        self.calls: list[list[ChatMessage]] = []
        self.call_opts: list[dict[str, Any]] = []

    def queue(self, *texts: str) -> None:
        self.responses.extend(texts)

    async def _complete_once(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_mode: bool,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        self.call_opts.append(
            {
                "json_mode": json_mode,
                "max_tokens": max_tokens,
                "reasoning_effort": reasoning_effort,
            }
        )
        if not self.responses:
            raise LLMError("FakeProvider queue empty")
        text = self.responses.pop(0)
        return LLMResponse(
            text=text,
            usage=_usage(sum(len(m.content) // 4 for m in messages), len(text) // 4),
            raw={},
        )


def _split_data_url(data_url: str) -> tuple[str, str]:
    """Return (mime_type, base64_payload) from a data: URL (or raw base64)."""
    m = re.match(r"data:([^;]+);base64,(.*)", data_url, flags=re.S)
    if m:
        return m.group(1), m.group(2)
    return "image/png", data_url


def encode_image_bytes(data: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64," + base64.b64encode(data).decode()


def extract_json(text: str) -> Any:
    """Best-effort JSON extraction from an LLM reply (fenced, prefixed, trailing)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # first balanced object/array
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        if start == -1:
            continue
        depth = 0
        for i in range(start, len(text)):
            if text[i] == opener:
                depth += 1
            elif text[i] == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
    raise json.JSONDecodeError("no valid JSON found", text, 0)
