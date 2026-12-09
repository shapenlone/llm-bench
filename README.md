# llm-bench

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A small, dependency-light command line tool that benchmarks **any OpenAI-compatible chat endpoint** — KoboldCpp, llama.cpp `llama-server`, Ollama, vLLM (including vLLM on ROCm), LM Studio, etc.

It streams a chat completion and measures:

| Metric | Meaning |
|---|---|
| **TTFT** | time to first token (request start → first streamed content chunk), mean / p50 / p95 |
| **decode tok/s** | per-request generation speed: `(tokens − 1) / (last chunk − first chunk)` |
| **latency** | total request time, mean / p95 |
| **aggregate tok/s** | total generated tokens ÷ wall time at a given concurrency level |
| **GPU memory** *(optional)* | peak used VRAM sampled with `nvidia-smi` or `rocm-smi` while the benchmark runs |

Results are printed as a table and can be saved as JSON / CSV. `llm-bench compare` diffs several saved runs (e.g. different quantizations, different GPUs).

> Only dependency: [`httpx`](https://www.python-httpx.org/). Python ≥ 3.9.

## Install

```bash
git clone https://github.com/shapenlone/llm-bench.git
cd llm-bench
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

## Usage

```bash
# KoboldCpp (default port 5001)
llm-bench run --base-url http://localhost:5001/v1 --label koboldcpp-q4 \
  --max-tokens 128 --concurrency 1,2,4 --requests 8 \
  --json koboldcpp-q4.json --csv koboldcpp-q4.csv

# llama.cpp server / Ollama / vLLM
llm-bench run --base-url http://localhost:8080/v1  --model my-model --label llamacpp
llm-bench run --base-url http://localhost:11434/v1 --model llama3.2   --label ollama
llm-bench run --base-url http://localhost:8000/v1  --model meta-llama/Llama-3.1-8B-Instruct --label vllm

# Test prompt processing (prefill) with a ~1500-word prompt
llm-bench run --base-url http://localhost:5001/v1 --input-words 1500 --max-tokens 64

# Compare saved runs; the first file is the baseline
llm-bench compare koboldcpp-q4.json llamacpp.json
```

Useful flags: `--api-key` (or `$OPENAI_API_KEY`), `--prompt` / `--prompt-file`, `--warmup N`, `--timeout S`, `--no-gpu`, `--no-usage` (for servers that reject `stream_options`).

### Example output

The following was produced against the **mock server used in the tests** (a fake endpoint emitting one token every 10 ms) just to show the output format. It is **not** a measurement of any real model or GPU:

```
label: mock-server   model: default   endpoint: http://127.0.0.1:37705/v1
max_tokens: 64   prompt: ~20 words   requests/level: 4   time: 2026-12-09T18:46:29+08:00
+------+----+------+--------------+-------------+-----------------+------------------+-----------------+
| conc | ok | fail | TTFT mean(s) | TTFT p95(s) | latency mean(s) | decode tok/s/req | aggregate tok/s |
+------+----+------+--------------+-------------+-----------------+------------------+-----------------+
|    1 |  4 |    0 |        0.012 |       0.012 |           0.653 |             98.3 |            98.0 |
|    2 |  4 |    0 |        0.012 |       0.013 |           0.654 |             98.2 |           195.6 |
|    4 |  4 |    0 |        0.013 |       0.014 |           0.654 |             98.4 |           390.2 |
+------+----+------+--------------+-------------+-----------------+------------------+-----------------+
```

## Notes on accuracy

- Token counts come from the server's `usage` field when it is reported (`stream_options.include_usage`). If not, streamed chunks are counted instead, which is *approximate* — the output says so.
- Some servers (including some llama.cpp builds) may send several tokens per chunk; the `usage` figure is more reliable.
- TTFT includes network + prompt processing + queueing. With concurrency > 1 on a server that serialises requests, TTFT will grow, which is exactly what this is meant to show.
- GPU memory is the **whole device's** used memory, not per process, and is sampled every 0.5 s, so short spikes can be missed.
- `rocm-smi` JSON key names differ between ROCm releases. The parser is tested against a fixture of the expected format, but **has not been verified on real AMD hardware yet** (see roadmap).

## Development

```bash
pip install -e ".[dev]"
pytest
```

Tests spin up a stdlib mock OpenAI-compatible streaming server, so no GPU or model is needed.

## Roadmap

- [ ] Run and publish a real comparison on AMD Instinct MI300X (vLLM on ROCm) vs. consumer NVIDIA GPUs — *planned, not done yet*
- [ ] Verify the `rocm-smi` memory parser on real ROCm hardware
- [ ] Fixed-length prompts using the target model's tokenizer
- [ ] Markdown report output
- [ ] Non-streaming mode and `/v1/completions` support

## License

[MIT](LICENSE)

---

## 中文说明

**llm-bench** 是一个轻量的命令行工具，用来给**任何兼容 OpenAI 接口的本地/远程大模型服务**做性能测试，例如 KoboldCpp、llama.cpp server、Ollama、vLLM（包括 ROCm 版）。

测量指标：

- **TTFT**（首 token 延迟）：均值 / p50 / p95
- **解码速度 tok/s**：单个请求生成阶段的速度
- **总延迟**：整个请求耗时
- **并发吞吐**：不同并发数下的总 tok/s
- **显存占用**（可选）：运行期间通过 `nvidia-smi` 或 `rocm-smi` 采样的显存峰值（是整张卡的占用，不只是某个进程）

结果可以输出为表格、JSON、CSV，并可用 `llm-bench compare` 对比多次测试（比如不同量化、不同显卡）。

### 安装与使用

```bash
git clone https://github.com/shapenlone/llm-bench.git
cd llm-bench
python -m venv .venv && source .venv/bin/activate
pip install -e .

# 测试本地 KoboldCpp（默认端口 5001），并发 1/2/4，各 8 个请求
llm-bench run --base-url http://localhost:5001/v1 --label koboldcpp-q4 \
  --max-tokens 128 --concurrency 1,2,4 --requests 8 --json koboldcpp-q4.json

# 对比两次测试结果（第一个文件为基准）
llm-bench compare koboldcpp-q4.json llamacpp.json
```

README 中的示例输出来自测试用的**模拟服务器**，只用于展示格式，**不是**真实模型或显卡的测速结果。

### 路线图

- 计划：在 AMD Instinct MI300X（vLLM + ROCm）上做真实测试，并与消费级 NVIDIA 显卡对比（**尚未完成**）
- 计划：在真实 ROCm 硬件上验证 `rocm-smi` 解析
- 其他：按模型分词器生成定长提示词、Markdown 报告、非流式模式

### 许可证

MIT
