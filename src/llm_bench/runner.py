"""Run a benchmark: warmup, then N requests at each concurrency level."""

from __future__ import annotations

import datetime as _dt
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional

import httpx

from . import __version__
from .client import RequestResult, stream_chat
from .gpu import MemorySampler
from .stats import summarize

DEFAULT_PROMPT = (
    "Write a detailed explanation of how a transformer language model generates text, "
    "covering tokenization, attention, the KV cache and sampling."
)

_FILLER = (
    "The quick brown fox jumps over the lazy dog while the model reads a long document "
    "about GPUs, memory bandwidth, quantization and batching. "
)


def build_prompt(base: str = DEFAULT_PROMPT, input_words: Optional[int] = None) -> str:
    """Optionally pad the prompt with filler text to roughly `input_words` words (prefill test)."""
    if not input_words:
        return base
    filler_words = _FILLER.split()
    needed = max(0, input_words - len(base.split()))
    reps = needed // len(filler_words) + 1
    padding = " ".join(([_FILLER.strip()] * reps))
    padding = " ".join(padding.split()[:needed])
    return f"{padding}\n\nIgnoring the text above, answer: {base}" if needed else base


def run_benchmark(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 128,
    concurrency_levels: Optional[List[int]] = None,
    requests_per_level: int = 8,
    warmup: int = 1,
    api_key: Optional[str] = None,
    label: Optional[str] = None,
    timeout: float = 300.0,
    gpu: bool = True,
    include_usage: bool = True,
    progress: Optional[Callable[[str], None]] = None,
    sampler_factory=MemorySampler,
) -> Dict:
    levels = concurrency_levels or [1]
    log = progress or (lambda _m: None)
    limits = httpx.Limits(max_connections=max(levels) + 2, max_keepalive_connections=max(levels) + 2)
    rows = []
    gpu_info = None
    with httpx.Client(limits=limits) as client:
        def one() -> RequestResult:
            return stream_chat(client, base_url, model, prompt, max_tokens=max_tokens,
                               api_key=api_key, timeout=timeout, include_usage=include_usage)

        for i in range(warmup):
            log(f"warmup {i + 1}/{warmup}")
            r = one()
            if not r.ok:
                raise RuntimeError(f"warmup request failed: {r.error}")

        sampler = sampler_factory() if gpu else None
        if sampler:
            sampler.start()
        for level in levels:
            n = max(requests_per_level, level)
            log(f"concurrency={level}: {n} requests")
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=level) as pool:
                results = list(pool.map(lambda _i: one(), range(n)))
            wall = time.perf_counter() - t0
            rows.append(summarize(results, wall, level))
        if sampler:
            gpu_info = sampler.stop()

    return {
        "tool": "llm-bench",
        "version": __version__,
        "label": label or model,
        "timestamp": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": platform.node(),
        "config": {
            "base_url": base_url,
            "model": model,
            "max_tokens": max_tokens,
            "prompt_words": len(prompt.split()),
            "requests_per_level": requests_per_level,
            "warmup": warmup,
        },
        "gpu": gpu_info,
        "results": rows,
    }
