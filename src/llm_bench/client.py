"""Streaming client for OpenAI-compatible /chat/completions endpoints."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Optional

import httpx


@dataclass
class RequestResult:
    ok: bool
    error: Optional[str] = None
    ttft_s: Optional[float] = None          # time to first content chunk
    total_s: Optional[float] = None         # request start -> stream end
    decode_s: Optional[float] = None        # first chunk -> last chunk
    completion_tokens: int = 0
    prompt_tokens: Optional[int] = None
    tokens_source: str = "chunks"           # "usage" (server-reported) or "chunks" (counted SSE deltas)
    text: str = field(default="", repr=False)

    @property
    def decode_tps(self) -> Optional[float]:
        """Decode speed: tokens after the first one / time between first and last chunk."""
        if self.decode_s and self.decode_s > 0 and self.completion_tokens > 1:
            return (self.completion_tokens - 1) / self.decode_s
        return None

    @property
    def overall_tps(self) -> Optional[float]:
        if self.total_s and self.total_s > 0 and self.completion_tokens > 0:
            return self.completion_tokens / self.total_s
        return None


def _chat_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def stream_chat(
    client: httpx.Client,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 128,
    temperature: float = 0.0,
    api_key: Optional[str] = None,
    timeout: float = 300.0,
    include_usage: bool = True,
) -> RequestResult:
    """Send one streaming chat request and time it."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    if include_usage:
        payload["stream_options"] = {"include_usage": True}

    start = time.perf_counter()
    first = last = None
    chunks = 0
    usage_completion = usage_prompt = None
    parts = []
    try:
        with client.stream("POST", _chat_url(base_url), json=payload, headers=headers, timeout=timeout) as resp:
            if resp.status_code != 200:
                body = resp.read().decode("utf-8", "replace")[:200]
                return RequestResult(ok=False, error=f"HTTP {resp.status_code}: {body}")
            for line in resp.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                usage = obj.get("usage")
                if usage:
                    usage_completion = usage.get("completion_tokens", usage_completion)
                    usage_prompt = usage.get("prompt_tokens", usage_prompt)
                for choice in obj.get("choices") or []:
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or delta.get("reasoning_content") or ""
                    if text:
                        now = time.perf_counter()
                        if first is None:
                            first = now
                        last = now
                        chunks += 1
                        parts.append(text)
    except (httpx.HTTPError, OSError) as exc:
        return RequestResult(ok=False, error=f"{type(exc).__name__}: {exc}")

    end = time.perf_counter()
    if first is None:
        return RequestResult(ok=False, error="no content received", total_s=end - start)
    if usage_completion:
        tokens, source = int(usage_completion), "usage"
    else:
        tokens, source = chunks, "chunks"
    return RequestResult(
        ok=True,
        ttft_s=first - start,
        total_s=end - start,
        decode_s=(last - first) if last is not None else 0.0,
        completion_tokens=tokens,
        prompt_tokens=usage_prompt,
        tokens_source=source,
        text="".join(parts),
    )
