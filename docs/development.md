# Development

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

## Checks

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
