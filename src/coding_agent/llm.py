"""Unified OpenAI-compatible LLM client with exact token and prefix-cache telemetry."""

from __future__ import annotations

import json
import time
from typing import Any, Protocol

from openai import OpenAI
from pydantic import BaseModel, Field


class LLMUsage(BaseModel):
    """Per-call token accounting, including provider prefix-cache hits when reported."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0
    latency_ms: float = 0.0


class ToolCall(BaseModel):
    """Normalized function/tool call emitted by the model."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str = ""
    parse_error: str | None = None


class LLMResponse(BaseModel):
    """Normalized response returned by an LLM call."""

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str | None = None
    usage: LLMUsage = Field(default_factory=LLMUsage)


class LLMClient(Protocol):
    """Minimal protocol implemented by real API clients and deterministic test fakes."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse: ...


def _extract_usage(raw_usage: Any, latency_ms: float) -> LLMUsage:
    if raw_usage is None:
        return LLMUsage(latency_ms=latency_ms)

    prompt_tokens = int(getattr(raw_usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(raw_usage, "completion_tokens", 0) or 0)
    total_tokens = int(getattr(raw_usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))

    # DeepSeek exposes prompt_cache_hit_tokens / prompt_cache_miss_tokens directly;
    # OpenAI exposes prompt_tokens_details.cached_tokens.
    cache_hit = int(getattr(raw_usage, "prompt_cache_hit_tokens", 0) or 0)
    if cache_hit == 0:
        details = getattr(raw_usage, "prompt_tokens_details", None)
        if details is not None:
            cache_hit = int(getattr(details, "cached_tokens", 0) or 0)

    cache_miss = int(getattr(raw_usage, "prompt_cache_miss_tokens", 0) or 0)
    if cache_miss == 0 and prompt_tokens > 0:
        cache_miss = max(prompt_tokens - cache_hit, 0)

    return LLMUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        prompt_cache_hit_tokens=cache_hit,
        prompt_cache_miss_tokens=cache_miss,
        latency_ms=round(latency_ms, 2),
    )


def _parse_tool_calls(raw_tool_calls: Any) -> list[ToolCall]:
    parsed: list[ToolCall] = []
    if not raw_tool_calls:
        return parsed
    for tc in raw_tool_calls:
        fn = getattr(tc, "function", None)
        name = str(getattr(fn, "name", "") or "")
        raw_args = str(getattr(fn, "arguments", "") or "")
        tc_id = str(getattr(tc, "id", "") or f"call_{len(parsed)}")
        try:
            args_obj = json.loads(raw_args) if raw_args.strip() else {}
            if not isinstance(args_obj, dict):
                parsed.append(
                    ToolCall(
                        id=tc_id,
                        name=name,
                        arguments={},
                        raw_arguments=raw_args,
                        parse_error="Tool arguments must be a JSON object.",
                    )
                )
            else:
                parsed.append(
                    ToolCall(id=tc_id, name=name, arguments=args_obj, raw_arguments=raw_args)
                )
        except json.JSONDecodeError as exc:
            parsed.append(
                ToolCall(
                    id=tc_id,
                    name=name,
                    arguments={},
                    raw_arguments=raw_args,
                    parse_error=f"Invalid JSON arguments: {exc}",
                )
            )
    return parsed


class OpenAICompatibleLLM:
    """OpenAI SDK client compatible with DeepSeek, OpenAI, vLLM, and SGLang servers."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 90.0,
    ) -> None:
        if not api_key:
            raise ValueError(
                "API key is required. Set DEEPSEEK_API_KEY (or OPENAI_API_KEY) in .env."
            )
        self.model = model
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        choice = resp.choices[0]
        msg = choice.message
        return LLMResponse(
            content=msg.content or "",
            tool_calls=_parse_tool_calls(getattr(msg, "tool_calls", None)),
            finish_reason=choice.finish_reason,
            usage=_extract_usage(getattr(resp, "usage", None), latency_ms),
        )
