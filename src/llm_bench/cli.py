"""Command line interface."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from . import __version__
from .report import load_run, render_compare, render_run, to_csv
from .runner import DEFAULT_PROMPT, build_prompt, run_benchmark


def _levels(text: str) -> List[int]:
    try:
        levels = [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("concurrency must be comma-separated integers, e.g. 1,2,4")
    if not levels or any(l < 1 for l in levels):
        raise argparse.ArgumentTypeError("concurrency levels must be >= 1")
    return levels


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}")
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def _non_negative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {text!r}")
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive number, got {text!r}")
    if not value > 0:  # also rejects NaN
        raise argparse.ArgumentTypeError(f"must be > 0, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llm-bench", description="Benchmark OpenAI-compatible LLM endpoints.")
    p.add_argument("--version", action="version", version=f"llm-bench {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="benchmark an endpoint")
    r.add_argument("--base-url", default="http://localhost:5001/v1",
                   help="OpenAI-compatible base URL incl. /v1 (default: KoboldCpp, http://localhost:5001/v1)")
    r.add_argument("--model", default="default", help="model name sent in the request (many local servers ignore it)")
    r.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"), help="bearer token (default: $OPENAI_API_KEY)")
    r.add_argument("--max-tokens", type=_positive_int, default=128)
    r.add_argument("--concurrency", type=_levels, default=[1], metavar="1,2,4", help="comma-separated levels")
    r.add_argument("--requests", type=_positive_int, default=8, help="requests per concurrency level (min: the level itself)")
    r.add_argument("--warmup", type=_non_negative_int, default=1)
    r.add_argument("--prompt", default=None, help="prompt text")
    r.add_argument("--prompt-file", default=None, help="read the prompt from a file")
    r.add_argument("--input-words", type=_positive_int, default=None, help="pad the prompt to ~N words to test prefill")
    r.add_argument("--timeout", type=_positive_float, default=300.0)
    r.add_argument("--label", default=None, help="name for this run, used in comparisons (e.g. 'rtx2080ti-q4')")
    r.add_argument("--no-gpu", action="store_true", help="do not sample GPU memory")
    r.add_argument("--no-usage", action="store_true",
                   help="do not send stream_options.include_usage (for servers that reject it)")
    r.add_argument("--json", dest="json_out", default=None, help="write full results to this JSON file")
    r.add_argument("--csv", dest="csv_out", default=None, help="write the table to this CSV file")

    c = sub.add_parser("compare", help="compare JSON result files (first one is the baseline)")
    c.add_argument("files", nargs="+", help="result JSON files from `llm-bench run --json`")
    return p


def cmd_run(args) -> int:
    if args.prompt_file:
        try:
            with open(args.prompt_file, "r", encoding="utf-8") as fh:
                base = fh.read().strip()
        except (OSError, UnicodeDecodeError) as exc:
            print(f"error: cannot read prompt file: {exc}", file=sys.stderr)
            return 2
    else:
        base = args.prompt or DEFAULT_PROMPT
    prompt = build_prompt(base, args.input_words)
    try:
        run = run_benchmark(
            base_url=args.base_url, model=args.model, prompt=prompt, max_tokens=args.max_tokens,
            concurrency_levels=args.concurrency, requests_per_level=args.requests, warmup=args.warmup,
            api_key=args.api_key, label=args.label, timeout=args.timeout, gpu=not args.no_gpu,
            include_usage=not args.no_usage, progress=lambda m: print(m, file=sys.stderr),
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(render_run(run))
    status = 0 if any(r["succeeded"] for r in run["results"]) else 1
    try:
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as fh:
                json.dump(run, fh, indent=2, ensure_ascii=False)
            print(f"wrote {args.json_out}", file=sys.stderr)
        if args.csv_out:
            with open(args.csv_out, "w", encoding="utf-8", newline="") as fh:
                fh.write(to_csv(run))
            print(f"wrote {args.csv_out}", file=sys.stderr)
    except OSError as exc:
        # The results are already printed above; still report the failed write.
        print(f"error: cannot write results: {exc}", file=sys.stderr)
        return 2
    return status


def cmd_compare(args) -> int:
    try:
        runs = [load_run(f) for f in args.files]
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(render_compare(runs))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return cmd_run(args) if args.command == "run" else cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
