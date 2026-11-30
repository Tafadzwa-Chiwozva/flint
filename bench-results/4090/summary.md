# Flint comparison

Measured by `scripts/bench_compare.sh` through `flint-bench`.
Empty cells were not measured. Nothing in this file is estimated.

## Run
- gpu: `NVIDIA GeForce RTX 4090`
- driver_cuda: `13.2`
- max_tokens: `64`
- temperature: `0`
- endpoint: `completions`
- ignore_eos: `True`
- concurrencies: `[1, 8, 32]`
- vllm_version: `0.34.0`
- llamacpp_ref: `v1.0.0`
- flint_git: `75ae284`
- prompts:
  - Hello, my name is
  - The capital of France is
  - Explain Rust ownership in two sentences.
  - Write a haiku about memory.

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

## Speculative speedup

Speedup is spec throughput divided by the same model without a draft,
at the same concurrency. A missing pair is omitted.

| model | conc | baseline tok/s | spec tok/s | speedup |
| --- | ---: | ---: | ---: | ---: |
| Qwen/Qwen2.5-3B-Instruct | 1 | 111.48 | 108.53 | 0.97x |
| Qwen/Qwen2.5-3B-Instruct | 8 | 413.97 | 558.15 | 1.35x |
| Qwen/Qwen2.5-3B-Instruct | 32 | 1895.73 | 936.19 | 0.49x |
