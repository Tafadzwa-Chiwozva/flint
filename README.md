# Flint

Flint is a from-scratch LLM inference engine in Rust and CUDA.

It pages the KV cache, continuously batches requests, and serves an OpenAI-compatible API.

## Headline result

On one RTX 4090 at concurrency 32, Flint bf16 (Qwen2.5-0.5B) does 3089.92 tok/s (peak 1670 MiB) against llama.cpp f16 at 2354.64 tok/s (peak 1662 MiB), 31.2% faster, with TTFT p50 of 18.3 ms against 91.1 ms. At concurrency 1 the leaders are llama.cpp Q8_0 at 620.27 tok/s, vLLM bf16 at 527.75, and llama.cpp f16 at 498.63, with Flint bf16 at 367.87; at concurrency 8 they are vLLM at 3480.55, llama.cpp Q8_0 at 1900.33, and llama.cpp f16 at 1774.89, with Flint bf16 at 1639.91; and at concurrency 32 vLLM does 10830.02 tok/s with peak VRAM of 21790 MiB against Flint's 1670.

![Throughput by concurrency](docs/charts/throughput.png)

`scripts/bench_charts.py` drew that chart from [`bench-results/4090/summary.csv`](bench-results/4090/summary.csv). TTFT, VRAM, and every other row are in [Benchmarks](docs/benchmarks.md).

## Why

I built Flint to understand how LLM serving actually works, from the KV cache up to the CUDA kernels.

## Quickstart

Rust 1.100 is pinned in `rust-toolchain.toml`. The CUDA feature needs `nvcc`. Downloading a checkpoint needs `pkg-config` and OpenSSL headers (`libssl-dev` on Debian).

The commands below are the CPU build. The numbers above are a CUDA build: `--features cuda`, `--device cuda`, `--dtype bf16`. See [CUDA](docs/cuda.md).

```bash
cargo run --release -p flint-server -- serve \
  --model-dir models/Qwen2.5-0.5B-Instruct
```

`flint serve` without `--model-dir` downloads `Qwen/Qwen2.5-0.5B-Instruct`. `--dummy` starts a tiny random model and a byte codec so the routes can be exercised with no weights.

```bash
curl -s http://127.0.0.1:8000/health
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":32,"temperature":0,"stream":true}'
```

`generate` defaults to temperature 0. The HTTP API defaults to temperature 1, matching OpenAI, and `temperature: 0` is greedy.

```bash
cargo run --release -p flint-server -- generate \
  --model-dir models/Qwen2.5-0.5B-Instruct \
  --chat "The capital of France is" --max-tokens 32
```

Server flags, `ignore_eos`, the Hugging Face logit check, and `flint-bench` are in [Development](docs/development.md).

## What's inside

It loads a Qwen2.5 checkpoint and runs a Llama-style forward pass.

```mermaid
flowchart TB
  client[OpenAI client or flint-bench]
  subgraph server [flint-server]
    routes["/v1/chat/completions\n/v1/completions\nSSE"]
  end
  subgraph runtime [engine thread]
    queue[admission queue]
    sched[continuous-batching scheduler]
    spec[optional draft model]
    sample[greedy or rejection sampling]
  end
  subgraph memory [flint-kv]
    blocks[block manager]
    cache[paged K and V]
  end
  subgraph gpu [flint-kernels]
    gemm[bf16 GEMM and INT8 W8A32]
    attn[paged attention]
    graphs[CUDA graph replay]
  end

  client --> routes --> queue --> sched
  sched --> spec
  sched --> gemm --> attn --> cache
  graphs -.-> gemm
  gemm --> sample --> routes
  sched --> blocks
```

| Crate | Job |
| --- | --- |
| `flint-kernels` | RMSNorm, paged GQA attention, bf16 decode, and the INT8 weight-only GEMM. `--features cuda` compiles `kernels/ops.cu` to PTX and loads the driver and cuBLAS at runtime. |
| `flint-kv` | Fixed-size pages, per-sequence block tables, refcounts, and copy-on-write. |
| `flint-core` | Safetensors loader, Hugging Face tokenizer, Qwen2 forward pass, INT8 quantization, speculative acceptance, sampling. |
| `flint-schedule` | Pure iteration scheduler. It never calls the model, so the policy is tested without weights. |
| `flint-server` | Engine thread, OpenAI HTTP API, and the `flint` CLI. |
| `flint-bench` | Load generator with no dependency on the other crates. It speaks HTTP to any OpenAI-compatible server. |

## Limits

- CPU executes a scheduled batch one sequence at a time. There is no cross-sequence fused GEMM on CPU.
- Preemption recomputes. It does not swap KV to a side buffer.
- Block refcounts and copy-on-write are ready for prefix sharing. The scheduler does not use them yet.
- There is no 4-bit matmul. Prefill attention is a causal walk over the block table, not a fused flash kernel.
- The host `PagedKvCache` is still allocated beside the device cache. The GPU model does not read it.
- INT8 is faster than bf16 at concurrency 1 on the 0.5B model and slower once the batch is wide. The c=32 INT8 matmul is the known follow-up. An earlier version collapsed at INT8 concurrency 32 (195 tok/s, TTFT p50 1392 ms). That collapse is gone: the 4090 run is 1202.85 tok/s and TTFT p50 106.7 ms, against 3089.92 tok/s and 18.3 ms for bf16 ([Benchmarks](docs/benchmarks.md)).
- Speculative decoding runs only on a single-sequence step. On the 3B target with a 0.5B draft it is not a win yet: 41% acceptance and 0.97x at concurrency 1. Concurrency 8 and 32 keep the batched forward, so those rows are not a speculative result.
- The chart script refuses to plot a file that still says `_pending_`. The numbers in [Benchmarks](docs/benchmarks.md) are the measured CSV, not estimates.

## Docs

- [Paged KV cache](docs/kv-cache.md)
- [Continuous batching](docs/batching.md)
- [CUDA](docs/cuda.md)
- [INT8 weight-only quantization](docs/int8.md)
- [Speculative decoding](docs/speculative-decoding.md)
- [Benchmarks](docs/benchmarks.md)
- [Correctness](docs/correctness.md)
- [Development](docs/development.md)

License: MIT.
