"""Rendering (text table, CSV) and run comparison."""

from __future__ import annotations

import csv
import io
import json
from typing import Dict, List, Optional, Sequence

COLUMNS = [
    ("concurrency", "conc", "{:d}"),
    ("succeeded", "ok", "{:d}"),
    ("failed", "fail", "{:d}"),
    ("ttft_mean_s", "TTFT mean(s)", "{:.3f}"),
    ("ttft_p95_s", "TTFT p95(s)", "{:.3f}"),
    ("latency_mean_s", "latency mean(s)", "{:.3f}"),
    ("decode_tps_mean", "decode tok/s/req", "{:.1f}"),
    ("aggregate_tps", "aggregate tok/s", "{:.1f}"),
]


def _fmt(value, spec: str) -> str:
    return "-" if value is None else spec.format(value)


def render_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    line = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    def fmt_row(cells):
        return "| " + " | ".join(c.rjust(w) for c, w in zip(cells, widths)) + " |"
    out = [line, fmt_row(headers), line]
    out += [fmt_row(r) for r in rows]
    out.append(line)
    return "\n".join(out)


def render_run(run: Dict) -> str:
    cfg = run["config"]
    head = [
        f"label: {run['label']}   model: {cfg['model']}   endpoint: {cfg['base_url']}",
        f"max_tokens: {cfg['max_tokens']}   prompt: ~{cfg['prompt_words']} words   "
        f"requests/level: {cfg['requests_per_level']}   time: {run['timestamp']}",
    ]
    gpu = run.get("gpu")
    if gpu and gpu.get("peak_used_mib") is not None:
        head.append(f"GPU memory ({gpu['backend']}): peak {gpu['peak_used_mib']:.0f} MiB of {gpu['total_mib']:.0f} MiB "
                    f"(whole device, not just this process)")
    rows = [[_fmt(r.get(k), spec) for k, _h, spec in COLUMNS] for r in run["results"]]
    table = render_table([h for _k, h, _s in COLUMNS], rows)
    sources = {r.get("tokens_source") for r in run["results"] if r.get("tokens_source")}
    note = ""
    if any("chunks" in (s or "") for s in sources):
        note = "\nnote: server did not report token usage; tokens were counted as streamed chunks (approximate)."
    errors = [e for r in run["results"] for e in r.get("errors", [])]
    if errors:
        note += "\nerrors: " + "; ".join(sorted(set(errors))[:3])
    return "\n".join(head) + "\n" + table + note


def to_csv(run: Dict) -> str:
    buf = io.StringIO()
    keys = [k for k, _h, _s in COLUMNS] + [
        "requests", "wall_s", "ttft_p50_s", "latency_p95_s", "total_completion_tokens", "tokens_source"]
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["label", "model"] + keys)
    for r in run["results"]:
        w.writerow([run["label"], run["config"]["model"]] + [r.get(k, "") if r.get(k) is not None else "" for k in keys])
    return buf.getvalue()


def load_run(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("tool") != "llm-bench" or "results" not in data:
        raise ValueError(f"{path} is not an llm-bench result file")
    return data


def _delta(base: Optional[float], other: Optional[float]) -> str:
    if base is None or other is None or base == 0:
        return "-"
    return f"{(other - base) / base * 100:+.1f}%"


def render_compare(runs: List[Dict]) -> str:
    """Compare runs against the first one, per shared concurrency level."""
    base = runs[0]
    out = [f"baseline: {base['label']} ({base['config']['model']})"]
    levels = sorted({r["concurrency"] for run in runs for r in run["results"]})
    headers = ["conc", "run", "TTFT mean(s)", "vs base", "decode tok/s/req", "vs base", "aggregate tok/s", "vs base"]
    rows = []
    for lvl in levels:
        base_row = next((r for r in base["results"] if r["concurrency"] == lvl), None)
        for run in runs:
            row = next((r for r in run["results"] if r["concurrency"] == lvl), None)
            if row is None:
                continue
            is_base = run is base
            rows.append([
                str(lvl), run["label"],
                _fmt(row.get("ttft_mean_s"), "{:.3f}"),
                "base" if is_base else _delta(base_row and base_row.get("ttft_mean_s"), row.get("ttft_mean_s")),
                _fmt(row.get("decode_tps_mean"), "{:.1f}"),
                "base" if is_base else _delta(base_row and base_row.get("decode_tps_mean"), row.get("decode_tps_mean")),
                _fmt(row.get("aggregate_tps"), "{:.1f}"),
                "base" if is_base else _delta(base_row and base_row.get("aggregate_tps"), row.get("aggregate_tps")),
            ])
    out.append(render_table(headers, rows))
    out.append("TTFT: lower is better. tok/s: higher is better. Only compare runs made with the same prompt and max_tokens.")
    return "\n".join(out)
