# Correctness

Unit tests, with no download, cover GEMM, RoPE, sampling, paged attention including a scrambled block table, the block allocator, chunked prefill against a full prefill, scheduler admission and preemption, speculative greedy equivalence, and the HTTP routes. `ignore_eos` is covered: the same forced token that stops at eos runs to `max_tokens` when the field is set.

The checkpoint comparison is `scripts/compare_hf.py`. The ignored Rust test `compare_against_hf_logits_file` reads that dump when `FLINT_MODEL_DIR` and `FLINT_HF_LOGITS` are set. CI does not download weights. Ignored GPU tests compare the kernels and a tiny model to the CPU reference:

```bash
cargo test -p flint-kernels --features cuda -- --ignored
cargo test -p flint-core --features cuda -- --ignored
```
