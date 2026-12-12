import math

import pytest

from llm_bench.stats import mean, percentile, summarize
from llm_bench.client import RequestResult


def test_percentile_basic():
    assert percentile([], 50) is None
    assert percentile([5], 95) == 5
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert abs(percentile(list(range(101)), 95) - 95) < 1e-9


def test_percentile_bounds():
    assert percentile([1, 2, 3], 0) == 1
    assert percentile([1, 2, 3], 100) == 3
    for bad in (-1, 100.5, 150, math.nan):
        with pytest.raises(ValueError):
            percentile([1, 2, 3], bad)


def test_mean():
    assert mean([]) is None
    assert mean([1, 3]) == 2


def test_decode_tps_math():
    r = RequestResult(ok=True, ttft_s=0.5, total_s=2.5, decode_s=2.0, completion_tokens=21)
    assert r.decode_tps == 10.0       # (21-1)/2.0
    assert r.overall_tps == 21 / 2.5


def test_summarize_with_failure():
    ok = RequestResult(ok=True, ttft_s=0.1, total_s=1.1, decode_s=1.0, completion_tokens=11, tokens_source="usage")
    bad = RequestResult(ok=False, error="boom")
    s = summarize([ok, bad], wall_s=2.0, concurrency=2)
    assert s["succeeded"] == 1 and s["failed"] == 1
    assert s["aggregate_tps"] == 5.5
    assert s["errors"] == ["boom"]
    assert s["tokens_source"] == "usage"
