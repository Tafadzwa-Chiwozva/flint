# Paged KV cache

K and V are not a dense `[seq, head, dim]` tensor. They live in one allocation per tensor, addressed by physical block id:

```text
index = (((block * num_layers + layer) * num_kv_heads + head) * block_size + slot) * head_dim + d
```

Token `t` is written at `(block_table[t / block_size], t % block_size)`. Attention walks the table, so a scrambled table produces the same logits as an identity table. Grouped-query attention repeats each KV head across `num_query_heads / num_kv_heads` query heads. The scale is `1/sqrt(head_dim)`. Softmax is in f32. RoPE uses the Llama rotate-half pattern on Q and K only.

The block manager is a free list plus a refcount. `fork_table` shares a prefix. `cow_begin` / `cow_commit` and `PagedKvCache::copy_block` split a block when one sequence diverges. The scheduler does not call that prefix API yet. The allocator is already tested for it.

For Qwen2.5-0.5B (24 layers, 2 KV heads, head dim 64) one block of 16 tokens in f32 is about 384 KB. The default pool of 256 blocks is about 96 MB and holds 4096 tokens, shared across concurrent sequences. bf16 halves that. Qwen2.5-3B (36 layers, 2 KV heads, head dim 128) is about 576 KB per block in bf16.
