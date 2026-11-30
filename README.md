# Flint

Flint is a from-scratch LLM inference engine in Rust and CUDA. It loads a Qwen2.5 checkpoint, runs a Llama-style forward pass, pages the KV cache, continuously batches requests, and serves an OpenAI-compatible API. The same benchmark client measures Flint, vLLM, and llama.cpp.

The interesting parts are the ones a serving engine has to get right: a block KV cache, a scheduler that does not call the model, bf16 CUDA kernels with CUDA-graph decode, per-channel INT8 weights, and lossless draft-model speculative decoding. Phase 4 adds a harness that runs that comparison on one RTX 4090.

## Architecture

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

The scheduler returns a feasible iteration: tokens, position, block table, and whether to sample. The engine executes it and reports progress with `mark_computed` and `push_token`. CPU and CUDA consume the same plan. Tests of admission, head-of-line blocking, chunked prefill, and preemption do not load a checkpoint.

Weights stay in the layout Hugging Face stores, `[out, in]`, so the matmul is `Y = X @ W.T`. The CPU GEMM is one kernel. Its dot product uses AVX2 FMA when the CPU has it, and parallelism is across outputs so the reduction order does not change with the thread count. That is what makes the logit comparison against PyTorch stable. Attention, RoPE, SwiGLU, the KV cache, the scheduler, and sampling are Flint code. The HTTP surface is four routes on Axum. The chat template for the no-tools path is a short string builder, not a Jinja interpreter.

## Paged KV cache

K and V are not a dense `[seq, head, dim]` tensor. They live in one allocation per tensor, addressed by physical block id:

```text
index = (((block * num_layers + layer) * num_kv_heads + head) * block_size + slot) * head_dim + d
```

Token `t` is written at `(block_table[t / block_size], t % block_size)`. Attention walks the table, so a scrambled table produces the same logits as an identity table. Grouped-query attention repeats each KV head across `num_query_heads / num_kv_heads` query heads. The scale is `1/sqrt(head_dim)`. Softmax is in f32. RoPE uses the Llama rotate-half pattern on Q and K only.

The block manager is a free list plus a refcount. `fork_table` shares a prefix. `cow_begin` / `cow_commit` and `PagedKvCache::copy_block` split a block when one sequence diverges. The scheduler does not call that prefix API yet. The allocator is already tested for it.

For Qwen2.5-0.5B (24 layers, 2 KV heads, head dim 64) one block of 16 tokens in f32 is about 384 KB. The default pool of 256 blocks is about 96 MB and holds 4096 tokens, shared across concurrent sequences. bf16 halves that. Qwen2.5-3B (36 layers, 2 KV heads, head dim 128) is about 576 KB per block in bf16.

## Continuous batching

Each iteration, in order:

1. Drop any waiting sequence that can no longer fit even in an empty cache.
2. Make sure every running sequence owns enough blocks for the tokens it already has. If the free list is short, preempt the newest other running sequence: its KV blocks are freed, `computed` is reset to 0, and it goes to the front of the waiting queue. It is not re-admitted in the same iteration. This is recompute preemption, not a swap to host memory.
3. Admit waiting requests FCFS while `max_num_seqs` allows it and the entire current token list fits. The head of the queue is not skipped.
4. Build the iteration. Decode steps run before prefills, inside `max_batched_tokens`. Prefills are cut into `prefill_chunk_size`. `sample_after` is set only when the chunk reaches the last stored token.

On CPU the engine runs those work items one sequence at a time. On CUDA the same step is one batched forward: GEMMs see every token, and attention is one decode launch plus a prefill launch per multi-token sequence.

The HTTP server submits prompts on a bounded channel. One engine thread owns the model, the scheduler, and the cache. Cancelling a stream frees that sequence's blocks. Stop strings are withheld from SSE until they cannot still grow into a match.

## CUDA

`--device cpu` is the default. `--device cuda` needs a binary built with `--features cuda`. `--dtype auto` is f32 on CPU and bf16 on CUDA. `--dtype f32` is the pedantic parity path: cuBLAS uses `CUBLAS_PEDANTIC_MATH` so TF32 does not move the comparison against the CPU oracle. `--dtype bf16` stores activations and KV as bf16 and accumulates GEMMs in f32 on tensor cores. Logits stay f32.

```text
tokens in the step are concatenated into one row batch
for each layer:
  fused residual copy + RMSNorm, then Q, K, V GEMMs
  RoPE on Q and K, write K and V through the block tables
  one paged-decode launch for single-token rows
  one causal prefill launch per multi-token sequence
  output GEMM, fused residual add + RMSNorm, SwiGLU, down GEMM, residual add
logits: final RMSNorm and the LM head, only for sequences that sample
```

A pure decode whose batch size is 1, 2, 4, 8, 16, 32, or 64 is captured as a CUDA graph after the first eager step of that size and replayed after that. Capture runs on a non-blocking stream with a preallocated cuBLAS workspace. Other shapes, and a capture the driver rejects, stay eager. The server log says `disabling CUDA graphs` when that happens. `scripts/gpu_smoke.sh` and `scripts/bench_compare.sh` treat that line as a failed run.

The kernels live in `kernels/ops.cu`, `kernels/bf16_ext.cu`, and `kernels/int8.cu`. `build.rs` compiles them to PTX with `nvcc -ptx` when the feature is on. `cudarc` loads that PTX with the driver API. Compiling the feature needs `nvcc`. Running it needs a GPU, `libcuda`, and `libcublas`. The default build and the default CI job stay CPU-only. A second CI job compiles the feature without a GPU and skips the ignored GPU tests.

## INT8 weight-only quantization

`--quant none` is the default. `--quant int8` quantizes every linear weight at load: Q, K, V, the attention output, the SwiGLU projections, and the LM head. A tied head is the embedding matrix, so that matrix is quantized and embedding lookup dequantizes the row. Norms and biases stay full precision. Activations follow `--dtype`.

Each output channel uses one f32 scale, `max(|row|) / 127`, and stores symmetric `i8` codes in `[-127, 127]`. The matmul is W8A32: `scale * sum(x * q)` accumulated in f32. On CUDA, batches of 8 rows or fewer use a fused dequant GEMV. Wider batches up to 512 rows, including captured decode widths 16, 32, and 64, use a weight-stationary GEMM that stays off cuBLAS. Wider prefills dequantize into scratch and call cuBLAS once. INT8 weights are about half the bytes of bf16, plus one scale per output channel.

```bash
cargo run --release -p flint-server --features cuda -- serve \
  --device cuda --dtype bf16 --quant int8 \
  --model-dir models/Qwen--Qwen2.5-0.5B-Instruct
```

## Speculative decoding

`--draft-model` turns on lossless draft-model speculative decoding for `flint serve` and `flint generate`. Leave it unset and the engine is the ordinary one-token loop, including CUDA-graph decode. The draft is a local directory with `config.json`, or a Hugging Face repo id. `--draft-quant` defaults to INT8 when the target is not already INT8. `--speculative-tokens` is the proposal width `K` (default 4). The draft and the target must share a vocabulary width and the same tokenizer map. A mismatch is an error at startup.

Each step the draft writes `K` candidates into its own paged cache. The target scores them in one multi-token forward and produces `K + 1` logit vectors. Greedy decoding keeps the longest prefix whose argmax equals the draft token, then emits the target argmax at the first mismatch, or the bonus argmax when all `K` match. That sequence is the same one ordinary greedy decoding would have produced. Stochastic decoding uses Leviathan / Chen rejection sampling: accept with probability `min(1, p/q)`, and on the first rejection draw from `normalize(max(0, p - q))`. Both caches are then truncated to the committed prefix.

A scheduler step with one sequence uses that loop. A step with several sequences keeps the batched forward, so continuous batching and CUDA graphs stay in place. If the lookahead blocks do not fit, that step decodes a single token. `flint generate --json` adds a `speculative` object. The OpenAI HTTP payload is unchanged.

```bash
cargo run --release -p flint-server --features cuda -- serve \
  --device cuda --dtype bf16 --quant none \
  --model-dir models/Qwen--Qwen2.5-3B-Instruct \
  --draft-model models/Qwen--Qwen2.5-0.5B-Instruct --draft-quant int8 \
  --speculative-tokens 4 \
  --max-num-seqs 32 --num-blocks 1024
```

## Build and run

Rust 1.100 is pinned in `rust-toolchain.toml`. The CUDA feature needs `nvcc`. The Hugging Face download path needs `pkg-config` and OpenSSL headers (`libssl-dev` on Debian).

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

`generate` defaults to temperature 0. The HTTP API defaults to temperature 1, matching OpenAI, and `temperature: 0` is greedy. `ignore_eos: true` on a request keeps sampling until `max_tokens`. The comparison harness sends that so every engine emits the same number of tokens. The field defaults to false.

```bash
cargo run --release -p flint-server -- generate \
  --model-dir models/Qwen2.5-0.5B-Instruct \
  --chat "The capital of France is" --max-tokens 32
```

Useful server flags: `--block-size` (16), `--num-blocks` (256), `--max-num-seqs` (8), `--max-batched-tokens` (512), `--prefill-chunk-size` (128), `--max-seq-len` (2048), `--default-max-tokens` (128), `--max-new-tokens` (1024).

On a fresh RunPod RTX 4090, `bash scripts/gpu_smoke.sh` installs the toolchain if it is missing, runs the ignored GPU-vs-CPU tests, and serves the 0.5B checkpoint in bf16 and int8 at concurrency 1, 8, and 32. It exits non-zero if CUDA graphs are disabled.

Logits versus Hugging Face, CPU torch first so the two f32 copies are not resident together:

```bash
python scripts/compare_hf.py dump \
  --model-dir models/Qwen2.5-0.5B-Instruct --out /tmp/hf_logits.json
cargo run --release -p flint-server -- logits \
  --model-dir models/Qwen2.5-0.5B-Instruct \
  --prompt "Hello, my name is" \
  --prompt "The capital of France is" \
  --prompt "Rust is a systems programming language focused on safety and speed." \
  --out /tmp/flint_logits.json
python scripts/compare_hf.py compare --hf /tmp/hf_logits.json --flint /tmp/flint_logits.json
```

Point `flint-bench` at any OpenAI server:

```bash
cargo run --release -p flint-bench -- \
  --url http://127.0.0.1:8000 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --concurrency 1 --requests 8 --warmup 1 --max-tokens 64 --temperature 0 \
  --json-out /tmp/flint.json
```

## Compare Flint, vLLM, and llama.cpp

`scripts/bench_compare.sh` is the run for a single RTX 4090 pod on the PyTorch template, as root, with CUDA 12.8+ or CUDA 13. It does not ask for manual steps.

```bash
bash scripts/bench_compare.sh
```

What it does:

1. Installs build tools, Rust 1.100, and `nvcc` if they are missing. A missing compiler or a failed `pip install` stops the script.
2. Downloads Qwen2.5-0.5B-Instruct and Qwen2.5-3B-Instruct while Flint builds. The 3B checkpoint is sharded safetensors. GGUF files come from the official Qwen repos: 0.5B Q8_0, 0.5B FP16, and 3B Q8_0.
3. Serves Flint bf16 and Flint INT8 on the 0.5B model, then the 3B bf16 target alone and with the 0.5B INT8 draft (`--speculative-tokens 4`).
4. Installs vLLM in `.venv-compare`. Driver CUDA 13 gets `vllm==0.34.0`. Driver CUDA 12.8 or 12.9 gets `vllm==0.32.0`, the last release with CUDA 12 wheels. The server is bf16, context 2048, 32 sequences, prefix caching off, and `--generation-config vllm` so the checkpoint's sampling defaults do not override temperature 0.
5. Clones llama.cpp `v1.0.0`, builds `llama-server` with `GGML_CUDA` for the GPU's compute capability, and serves the GGUF files with every layer on the GPU, flash attention on, and prompt caching off.
6. Drives every server with `target/release/flint-bench`: the prompts in `scripts/bench_prompts.txt`, `/v1/completions`, temperature 0, `ignore_eos`, and concurrency 1, 8, and 32. Warmup is one unmeasured wave at that concurrency so CUDA graphs are captured before the timer.
7. Samples `nvidia-smi` during each measured concurrency and records peak VRAM. Servers are killed between configs. A config that fails is retried once. Each server has a log under `bench-results/compare/logs/`, and the harness log is `bench-results/compare/harness.log`.
8. Writes raw JSON per engine, concurrency, and config, then `summary.md` and `summary.csv`. If matplotlib imports, it also writes the charts.

A fresh pod takes about 35 to 45 minutes. Most of that is the release build, the vLLM install, the llama.cpp CUDA build, and the downloads. A second run reuses `target/`, `models/`, `third_party/llama.cpp`, and `.venv-compare`, and is mostly the measured section. The script prints elapsed time when it exits, including when it fails.

Skip an engine, or the 3B pair, when you are iterating:

```bash
FLINT_SKIP_ENGINES=vllm,llamacpp bash scripts/bench_compare.sh
FLINT_SKIP_3B=1 bash scripts/bench_compare.sh
FLINT_LLAMA_F16_3B=1 bash scripts/bench_compare.sh   # extra ~7GB FP16 3B GGUF
```

`FLINT_SKIP_ENGINES` accepts `flint`, `vllm`, `llamacpp`, `llama`, and `llama.cpp`. Other knobs are `FLINT_PORT`, `FLINT_GPU_INDEX`, `FLINT_BENCH_MAX_TOKENS` (default 64), `FLINT_BENCH_REQUESTS_1` / `_8` / `_32` (defaults 8, 16, and 32), `FLINT_BENCH_WARMUP` (`auto` or a count), `FLINT_BENCH_ENDPOINT` (`completions` or `chat`), and `HF_TOKEN`.

Outputs, all gitignored:

| Path | Contents |
| --- | --- |
| `bench-results/compare/raw/*.json` | One `flint-bench` report per engine, config, and concurrency |
| `bench-results/compare/runs.jsonl` | Manifest: model, quant, speculative flag, peak VRAM, report path |
| `bench-results/compare/summary.md` | Combined table plus speculative speedup, derived from the JSON |
| `bench-results/compare/summary.csv` | The same rows |
| `bench-results/compare/charts/*.png` | Throughput, TTFT p50, speculative speedup |
| `bench-results/compare/logs/` | One server log and one bench log per run |
| `bench-results/compare/harness.log` | The full script log |

The chart script reads a measured CSV and exits if the file is missing or still contains placeholder markers. It does not contain benchmark numbers of its own. The RTX 4090 run committed in this repo is `bench-results/4090/summary.csv`; the charts in `docs/charts/` were drawn from that file.

```bash
python3 scripts/bench_summarize.py --self-test
python3 scripts/bench_charts.py \
  --summary bench-results/compare/summary.csv \
  --out-dir bench-results/compare/charts
```

INT8 here is Flint's per-channel weight-only format. vLLM is measured in bf16. llama.cpp Q8_0 is the closest GGUF, and it is not the same quantization. The summary says which one each row is.

## Results

### Flint on an RTX 4090, before this comparison

These are Flint-only measurements from the Phase 2 and Phase 3 GPU runs. Qwen2.5-0.5B-Instruct, greedy decoding. They are not a comparison against vLLM or llama.cpp. The INT8 concurrency-32 cell is the pre-PR #7 collapse: 195 tok/s and TTFT p50 1392 ms. The head-to-head section is the run after that fix.

| Build | c=1 tok/s | c=8 tok/s | c=32 tok/s |
| --- | ---: | ---: | ---: |
| f32 baseline | 61.85 | 226.8 | 330.1 |
| bf16 + CUDA graphs | 232.49 | 357.60 | 426.89 |
| INT8 + CUDA graphs, before the PR #7 c=32 fix | 274.12 | 431.33 | 195 |
| Speculative decoding, 0.5B draft into the same 0.5B target | 91.9% acceptance, 3.57 accepted tokens per step | | |

### Head to head

`scripts/bench_compare.sh` on one RTX 4090, commit `75ae284`. NVIDIA driver CUDA 13.2. vLLM 0.34.0, llama.cpp v1.0.0. Four prompts, `/v1/completions`, `max_tokens` 64, temperature 0, `ignore_eos`, concurrency 1, 8, and 32. The full-precision file is `bench-results/4090/summary.csv`. The `report` column in that CSV points at raw JSON on the pod; those files are not in the repo. Charts were produced by `scripts/bench_charts.py` from the CSV.

INT8 is Flint's per-channel weight-only format. vLLM is bf16. llama.cpp Q8_0 is the closest GGUF, and it is not the same quantization. Peak VRAM is the highest `nvidia-smi` sample during that concurrency.

| engine | config | conc | tok/s | TTFT p50 ms | TTFT p99 ms | ITL p50 ms | E2E p50 ms | peak VRAM MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| flint | 0.5b-bf16 | 1 | 367.87 | 3.2 | 3.6 | 2.7 | 174.5 | 1666 |
| flint | 0.5b-bf16 | 8 | 1639.91 | 7.9 | 9.9 | 4.8 | 310.7 | 1666 |
| flint | 0.5b-bf16 | 32 | 3089.92 | 18.3 | 20.4 | 10.0 | 660.3 | 1670 |
| flint | 0.5b-int8 | 1 | 415.47 | 3.3 | 3.9 | 2.4 | 154.3 | 1372 |
| flint | 0.5b-int8 | 8 | 1415.91 | 27.4 | 30.8 | 5.3 | 360.5 | 1404 |
| flint | 0.5b-int8 | 32 | 1202.85 | 106.7 | 108.4 | 25.2 | 1699.7 | 1408 |
| flint | 3b-bf16 | 1 | 111.48 | 10.8 | 11.2 | 9.0 | 574.8 | 7768 |
| flint | 3b-bf16 | 8 | 413.97 | 23.1 | 26.9 | 13.7 | 1621.0 | 7716 |
| flint | 3b-bf16 | 32 | 1895.73 | 34.7 | 36.6 | 16.5 | 1078.0 | 7722 |
| flint | 3b-bf16-spec | 1 | 108.53 | 31.0 | 31.9 | 0.0 | 583.1 | 8330 |
| flint | 3b-bf16-spec | 8 | 558.15 | 31.1 | 45.9 | 14.1 | 903.4 | 8334 |
| flint | 3b-bf16-spec | 32 | 936.19 | 68.1 | 69.7 | 33.2 | 2183.6 | 8336 |
| llamacpp | 0.5b-f16 | 1 | 498.63 | 5.5 | 10.8 | 1.9 | 127.4 | 1634 |
| llamacpp | 0.5b-f16 | 8 | 1774.89 | 22.9 | 28.2 | 4.0 | 291.4 | 1650 |
| llamacpp | 0.5b-f16 | 32 | 2354.64 | 91.1 | 96.8 | 11.6 | 866.2 | 1662 |
| llamacpp | 0.5b-q8_0 | 1 | 620.27 | 5.5 | 6.5 | 1.5 | 103.7 | 1192 |
| llamacpp | 0.5b-q8_0 | 8 | 1900.33 | 43.5 | 49.8 | 3.4 | 268.7 | 1196 |
| llamacpp | 0.5b-q8_0 | 32 | 2324.88 | 123.7 | 129.7 | 11.6 | 877.0 | 1202 |
| llamacpp | 3b-q8_0 | 1 | 200.94 | 10.4 | 11.8 | 4.8 | 318.7 | 4252 |
| llamacpp | 3b-q8_0 | 8 | 1002.42 | 38.9 | 47.0 | 7.2 | 510.9 | 4256 |
| llamacpp | 3b-q8_0 | 32 | 1714.46 | 120.1 | 125.3 | 16.6 | 1190.8 | 4262 |
| vllm | 0.5b-bf16 | 1 | 527.75 | 10.3 | 10.9 | 1.8 | 121.2 | 21788 |
| vllm | 0.5b-bf16 | 8 | 3480.55 | 21.7 | 21.9 | 2.0 | 146.1 | 21788 |
| vllm | 0.5b-bf16 | 32 | 10830.02 | 51.3 | 53.3 | 2.1 | 184.6 | 21790 |
| vllm | 3b-bf16 | 1 | 130.28 | 14.9 | 24.0 | 7.5 | 489.8 | 21690 |
| vllm | 3b-bf16 | 8 | 885.33 | 32.7 | 33.3 | 8.6 | 577.6 | 21690 |
| vllm | 3b-bf16 | 32 | 3326.60 | 83.7 | 86.2 | 8.4 | 606.8 | 21696 |

![Throughput by concurrency](docs/charts/throughput.png)

![Time to first token, p50](docs/charts/ttft.png)

![Config named 3b-bf16-spec divided by 3b-bf16](docs/charts/speculative_speedup.png)

The third chart is the summary's ratio of the `3b-bf16-spec` rows to the `3b-bf16` rows. Only concurrency 1 is a speculative comparison. Concurrency 8 and 32 still have the draft loaded, and the scheduler uses the batched forward, so those bars are not a speculative speedup.

**Takeaways**

- Flint 0.5B bf16 peaks at 1670 MiB, about 1.7 GB, and at concurrency 32 it does 3089.92 tok/s. llama.cpp on the same model does 2354.64 (f16) and 2324.88 (Q8_0). Flint 3B bf16 does 1895.73 tok/s in 7722 MiB against llama.cpp 3B Q8_0 at 1714.46 tok/s in 4262 MiB. vLLM leads once the batch is wide, 10830.02 tok/s on 0.5B and 3326.60 on 3B, and it reserves about 21.8 GB (21788–21790 MiB on 0.5B, 21690–21696 MiB on 3B).
- llama.cpp leads single-stream. Q8_0 is 620.27 tok/s on 0.5B and 200.94 on 3B. vLLM is next at 527.75 and 130.28. Flint bf16 is 367.87 and 111.48.
- PR #7 fixed the INT8 concurrency-32 collapse. That build did 195 tok/s with TTFT p50 1392 ms. This run does 1202.85 tok/s with TTFT p50 106.7 ms. INT8 still trails bf16 at a wide batch: 1202.85 against 3089.92 tok/s, and TTFT p50 106.7 ms against 18.3 ms. At concurrency 1, INT8 is ahead of Flint bf16 (415.47 vs 367.87) and uses 1372 MiB instead of 1666. Wider INT8 batches are the follow-up, called out under Limits.
- Speculative decoding on the 3B target is not a win yet. Acceptance on this run was 41%. Concurrency 1, the only step that actually speculates, is 108.53 tok/s against 111.48 without the draft, 0.97x, and TTFT p50 moves from 10.8 ms to 31.0 ms. A 0.5B draft does not predict a 3B target often enough to pay for the extra forward. The summary also prints 1.35x at concurrency 8 and 0.49x at concurrency 32. Those rows are not a speculative result: a multi-sequence step keeps the batched forward. The same-model 0.5B draft into a 0.5B target, from the earlier Flint-only run, was a different setup (91.9% acceptance, 3.57 accepted tokens per step).

### CPU reference

Measured on a 4 vCPU Intel Xeon, no GPU, release build. Qwen2.5-0.5B-Instruct, weights upcast from bf16 to f32, greedy decoding. This is a correctness and scheduling baseline.

Logits versus Hugging Face transformers 5.23, eager attention, float32. Top-1 matches on every prompt.

| Prompt | Tokens | Max abs logit | Max abs final hidden | Next token |
| --- | ---: | ---: | ---: | --- |
| Hello, my name is | 5 | 2.7e-5 | 1.7e-4 | ` Alex` |
| The capital of France is | 5 | 4.8e-5 | 1.8e-4 | ` Paris` |
| Rust is a systems programming language focused on safety and speed. | 13 | 2.4e-5 | 7.8e-5 | ` It` |

The 16-token greedy continuation of "The capital of France is" matches Hugging Face exactly. `flint-bench` against `flint serve` on that machine, completions, concurrency 1, 32 new tokens, 5-token prompts: 19.4 tok/s, TTFT p50 185 ms, inter-token p50 46.5 ms. Concurrency 4 does not raise throughput. The CPU engine still executes the scheduled batch one sequence at a time.

## Correctness

Unit tests, with no download, cover GEMM, RoPE, sampling, paged attention including a scrambled block table, the block allocator, chunked prefill against a full prefill, scheduler admission and preemption, speculative greedy equivalence, and the HTTP routes. `ignore_eos` is covered: the same forced token that stops at eos runs to `max_tokens` when the field is set.

The checkpoint comparison is `scripts/compare_hf.py`. The ignored Rust test `compare_against_hf_logits_file` reads that dump when `FLINT_MODEL_DIR` and `FLINT_HF_LOGITS` are set. CI does not download weights. Ignored GPU tests compare the kernels and a tiny model to the CPU reference:

```bash
cargo test -p flint-kernels --features cuda -- --ignored
cargo test -p flint-core --features cuda -- --ignored
```

## Limits

- CPU executes a scheduled batch one sequence at a time. There is no cross-sequence fused GEMM on CPU.
- Preemption recomputes. It does not swap KV to a side buffer.
- Block refcounts and copy-on-write are ready for prefix sharing. The scheduler does not use them yet.
- There is no 4-bit matmul. Prefill attention is a causal walk over the block table, not a fused flash kernel.
- The host `PagedKvCache` is still allocated beside the device cache. The GPU model does not read it.
- INT8 is faster than bf16 at concurrency 1 on the 0.5B model and slower once the batch is wide. The c=32 INT8 matmul is the known follow-up. The pre-PR #7 collapse (195 tok/s, TTFT p50 1392 ms) is gone; the 4090 run below is 1202.85 tok/s and TTFT p50 106.7 ms, against 3089.92 tok/s and 18.3 ms for bf16.
- Speculative decoding runs only on a single-sequence step. On the 3B target with a 0.5B draft it is not a win yet: 41% acceptance and 0.97x at concurrency 1. Concurrency 8 and 32 keep the batched forward, so those rows are not a speculative result.
- The chart script refuses to plot a file that still says `_pending_`. The numbers in the head-to-head section are the measured CSV, not estimates.

## Development

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --all-targets
shellcheck scripts/bench_compare.sh
python3 scripts/bench_summarize.py --self-test
python3 scripts/bench_charts.py --self-test
```

GitHub Actions runs fmt, clippy, and tests on push and pull request with the CUDA feature off, then shellcheck and the Python self-tests. A second job installs `nvcc` and runs `cargo test` / `cargo clippy` for `--features cuda` without a GPU, so the ignored GPU tests are compiled and skipped. Model-download tests are `#[ignore]` and read `FLINT_MODEL_DIR`.

License: MIT.
