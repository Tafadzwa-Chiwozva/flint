# INT8 weight-only quantization

`--quant none` is the default. `--quant int8` quantizes every linear weight at load: Q, K, V, the attention output, the SwiGLU projections, and the LM head. A tied head is the embedding matrix, so that matrix is quantized and embedding lookup dequantizes the row. Norms and biases stay full precision. Activations follow `--dtype`.

Each output channel uses one f32 scale, `max(|row|) / 127`, and stores symmetric `i8` codes in `[-127, 127]`. The matmul is W8A32: `scale * sum(x * q)` accumulated in f32. On CUDA, batches of 8 rows or fewer use a fused dequant GEMV. Wider batches up to 512 rows, including captured decode widths 16, 32, and 64, use a weight-stationary GEMM that stays off cuBLAS. Wider prefills dequantize into scratch and call cuBLAS once. INT8 weights are about half the bytes of bf16, plus one scale per output channel.

```bash
cargo run --release -p flint-server --features cuda -- serve \
  --device cuda --dtype bf16 --quant int8 \
  --model-dir models/Qwen--Qwen2.5-0.5B-Instruct
```
