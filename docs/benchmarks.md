# Benchmarks

The same benchmark client measures Flint, vLLM, and llama.cpp.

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

These are Flint-only measurements from earlier GPU runs. Qwen2.5-0.5B-Instruct, greedy decoding. They are not a comparison against vLLM or llama.cpp. The INT8 concurrency-32 cell is from an earlier version, which collapsed: 195 tok/s and TTFT p50 1392 ms. The head-to-head section is the run after that fix.

| Build | c=1 tok/s | c=8 tok/s | c=32 tok/s |
| --- | ---: | ---: | ---: |
| f32 baseline | 61.85 | 226.8 | 330.1 |
| bf16 + CUDA graphs | 232.49 | 357.60 | 426.89 |
| INT8 + CUDA graphs, before the concurrency-32 fix | 274.12 | 431.33 | 195 |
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

![Throughput by concurrency](charts/throughput.png)

![Time to first token, p50](charts/ttft.png)

![Config named 3b-bf16-spec divided by 3b-bf16](charts/speculative_speedup.png)

The third chart is the summary's ratio of the `3b-bf16-spec` rows to the `3b-bf16` rows. Only concurrency 1 is a speculative comparison. Concurrency 8 and 32 still have the draft loaded, and the scheduler uses the batched forward, so those bars are not a speculative speedup.

**Takeaways**

- Flint 0.5B bf16 peaks at 1670 MiB, about 1.7 GB, and at concurrency 32 it does 3089.92 tok/s. llama.cpp on the same model does 2354.64 (f16) and 2324.88 (Q8_0). Flint 3B bf16 does 1895.73 tok/s in 7722 MiB against llama.cpp 3B Q8_0 at 1714.46 tok/s in 4262 MiB. vLLM leads once the batch is wide, 10830.02 tok/s on 0.5B and 3326.60 on 3B, and it reserves about 21.8 GB (21788–21790 MiB on 0.5B, 21690–21696 MiB on 3B).
- llama.cpp leads single-stream. Q8_0 is 620.27 tok/s on 0.5B and 200.94 on 3B. vLLM is next at 527.75 and 130.28. Flint bf16 is 367.87 and 111.48.
- An earlier version collapsed at INT8 concurrency 32. That build did 195 tok/s with TTFT p50 1392 ms. This run does 1202.85 tok/s with TTFT p50 106.7 ms. INT8 still trails bf16 at a wide batch: 1202.85 against 3089.92 tok/s, and TTFT p50 106.7 ms against 18.3 ms. At concurrency 1, INT8 is ahead of Flint bf16 (415.47 vs 367.87) and uses 1372 MiB instead of 1666. Wider INT8 batches are the follow-up, called out under [Limits](../README.md#limits).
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
