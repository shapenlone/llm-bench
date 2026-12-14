import json

import pytest

from llm_bench.cli import main
from llm_bench.report import render_compare, render_run, to_csv
from llm_bench.runner import build_prompt, run_benchmark
from mock_server import MockServer


def test_build_prompt_padding():
    assert build_prompt("hi") == "hi"
    padded = build_prompt("hi there", input_words=200)
    assert 190 <= len(padded.split()) <= 215


def test_run_benchmark_against_mock():
    with MockServer(tokens=10, delay=0.01) as srv:
        run = run_benchmark(srv.base_url, "m", "hello", max_tokens=10, concurrency_levels=[1, 3],
                            requests_per_level=3, warmup=1, gpu=False)
    assert [r["concurrency"] for r in run["results"]] == [1, 3]
    for row in run["results"]:
        assert row["failed"] == 0 and row["succeeded"] == 3
        assert row["total_completion_tokens"] == 30
        assert row["tokens_source"] == "usage"
        assert row["ttft_mean_s"] >= 0.01
        assert row["decode_tps_mean"] > 0
    # 3 concurrent requests should finish faster than 3x the serial wall time
    assert run["results"][1]["wall_s"] < run["results"][0]["wall_s"]
    assert len(srv.requests) == 1 + 3 + 3


def test_chunk_counting_fallback():
    with MockServer(tokens=8, report_usage=False) as srv:
        run = run_benchmark(srv.base_url, "m", "hello", max_tokens=8, requests_per_level=2, warmup=0, gpu=False)
    row = run["results"][0]
    assert row["tokens_source"] == "chunks" and row["total_completion_tokens"] == 16
    assert "approximate" in render_run(run)


def test_http_error_is_reported():
    with MockServer(fail_status=500) as srv:
        with pytest.raises(RuntimeError):
            run_benchmark(srv.base_url, "m", "x", warmup=1, gpu=False)
        run = run_benchmark(srv.base_url, "m", "x", warmup=0, requests_per_level=2, gpu=False)
    row = run["results"][0]
    assert row["failed"] == 2 and row["succeeded"] == 0
    assert "HTTP 500" in row["errors"][0]


def test_api_key_header():
    with MockServer() as srv:
        run_benchmark(srv.base_url, "m", "x", requests_per_level=1, warmup=0, gpu=False, api_key="sk-test")
    assert srv.requests[0]["auth"] == "Bearer sk-test"


def test_cli_run_and_compare(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    csv_path = tmp_path / "a.csv"
    with MockServer(tokens=10, delay=0.005) as fast, MockServer(tokens=10, delay=0.02) as slow:
        assert main(["run", "--base-url", fast.base_url, "--max-tokens", "10", "--requests", "2", "--warmup", "0",
                     "--concurrency", "1,2", "--no-gpu", "--label", "fast", "--json", str(a), "--csv", str(csv_path)]) == 0
        assert main(["run", "--base-url", slow.base_url, "--max-tokens", "10", "--requests", "2", "--warmup", "0",
                     "--no-gpu", "--label", "slow", "--json", str(b)]) == 0
    data = json.loads(a.read_text())
    assert data["tool"] == "llm-bench" and data["label"] == "fast"
    assert csv_path.read_text().splitlines()[0].startswith("label,model,concurrency")
    capsys.readouterr()
    assert main(["compare", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "baseline: fast" in out and "slow" in out and "%" in out


def test_compare_rejects_bad_file(tmp_path, capsys):
    bad = tmp_path / "x.json"
    bad.write_text("{}")
    assert main(["compare", str(bad)]) == 2


def test_render_outputs():
    with MockServer() as srv:
        run = run_benchmark(srv.base_url, "m", "x", requests_per_level=2, warmup=0, gpu=False, label="L")
    assert "TTFT mean(s)" in render_run(run)
    assert to_csv(run).count("\n") == 2
    assert "baseline: L" in render_compare([run, run])


@pytest.mark.parametrize("flag,value", [
    ("--requests", "0"), ("--requests", "-3"), ("--max-tokens", "0"), ("--max-tokens", "abc"),
    ("--warmup", "-1"), ("--timeout", "0"), ("--timeout", "nan"), ("--input-words", "-10"),
])
def test_cli_rejects_invalid_numbers(flag, value, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["run", flag, value, "--no-gpu"])
    assert exc.value.code == 2
    assert flag in capsys.readouterr().err


def test_cli_missing_prompt_file(tmp_path, capsys):
    assert main(["run", "--prompt-file", str(tmp_path / "missing.txt"), "--no-gpu"]) == 2
    assert "cannot read prompt file" in capsys.readouterr().err


def test_cli_unwritable_output_is_reported(tmp_path, capsys):
    with MockServer(tokens=5, delay=0.001) as srv:
        code = main(["run", "--base-url", srv.base_url, "--requests", "1", "--warmup", "0", "--no-gpu",
                     "--json", str(tmp_path / "no-such-dir" / "out.json")])
    assert code == 2
    captured = capsys.readouterr()
    assert "TTFT mean(s)" in captured.out          # results are still shown
    assert "cannot write results" in captured.err
