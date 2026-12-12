"""Aggregation helpers."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional


def percentile(values: Iterable[float], pct: float) -> Optional[float]:
    """Linear-interpolated percentile (pct in 0..100). None for empty input.

    Raises ValueError for pct outside 0..100 (or NaN) instead of silently
    indexing past the end of the data or extrapolating.
    """
    if not (0.0 <= pct <= 100.0):
        raise ValueError(f"percentile pct must be within 0..100, got {pct!r}")
    data = sorted(values)
    if not data:
        return None
    if len(data) == 1:
        return data[0]
    k = (len(data) - 1) * pct / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return data[int(k)]
    return data[lo] + (data[hi] - data[lo]) * (k - lo)


def mean(values: Iterable[float]) -> Optional[float]:
    data = list(values)
    return sum(data) / len(data) if data else None


def summarize(results: List, wall_s: float, concurrency: int) -> Dict:
    """Summarise a list of RequestResult for one concurrency level."""
    ok = [r for r in results if r.ok]
    ttfts = [r.ttft_s for r in ok if r.ttft_s is not None]
    totals = [r.total_s for r in ok if r.total_s is not None]
    tps = [r.decode_tps for r in ok if r.decode_tps is not None]
    total_tokens = sum(r.completion_tokens for r in ok)
    sources = sorted({r.tokens_source for r in ok})
    return {
        "concurrency": concurrency,
        "requests": len(results),
        "succeeded": len(ok),
        "failed": len(results) - len(ok),
        "errors": sorted({r.error for r in results if not r.ok and r.error})[:3],
        "wall_s": round(wall_s, 4),
        "ttft_mean_s": _r(mean(ttfts)),
        "ttft_p50_s": _r(percentile(ttfts, 50)),
        "ttft_p95_s": _r(percentile(ttfts, 95)),
        "latency_mean_s": _r(mean(totals)),
        "latency_p95_s": _r(percentile(totals, 95)),
        "decode_tps_mean": _r(mean(tps), 2),          # per-request decode speed
        "aggregate_tps": _r(total_tokens / wall_s, 2) if wall_s > 0 and total_tokens else None,
        "total_completion_tokens": total_tokens,
        "tokens_source": "+".join(sources) if sources else None,
    }


def _r(value: Optional[float], nd: int = 4) -> Optional[float]:
    return None if value is None else round(value, nd)
