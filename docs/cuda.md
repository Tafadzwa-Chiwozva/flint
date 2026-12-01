# CUDA

Flint loads a Qwen2.5 checkpoint and runs a Llama-style forward pass.

Weights stay in the layout Hugging Face stores, `[out, in]`, so the matmul is `Y = X @ W.T`. The CPU GEMM is one kernel. Its dot product uses AVX2 FMA when the CPU has it, and parallelism is across outputs so the reduction order does not change with the thread count. That is what makes the logit comparison against PyTorch stable. Attention, RoPE, SwiGLU, the KV cache, the scheduler, and sampling are Flint code. The HTTP surface is four routes on Axum. The chat template for the no-tools path is a short string builder, not a Jinja interpreter.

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
