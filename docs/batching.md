# Continuous batching

The scheduler returns a feasible iteration: tokens, position, block table, and whether to sample. The engine executes it and reports progress with `mark_computed` and `push_token`. CPU and CUDA consume the same plan. Tests of admission, head-of-line blocking, chunked prefill, and preemption do not load a checkpoint.

Each iteration, in order:

1. Drop any waiting sequence that can no longer fit even in an empty cache.
2. Make sure every running sequence owns enough blocks for the tokens it already has. If the free list is short, preempt the newest other running sequence: its KV blocks are freed, `computed` is reset to 0, and it goes to the front of the waiting queue. It is not re-admitted in the same iteration. This is recompute preemption, not a swap to host memory.
3. Admit waiting requests FCFS while `max_num_seqs` allows it and the entire current token list fits. The head of the queue is not skipped.
4. Build the iteration. Decode steps run before prefills, inside `max_batched_tokens`. Prefills are cut into `prefill_chunk_size`. `sample_after` is set only when the chunk reaches the last stored token.

On CPU the engine runs those work items one sequence at a time. On CUDA the same step is one batched forward: GEMMs see every token, and attention is one decode launch plus a prefill launch per multi-token sequence.

The HTTP server submits prompts on a bounded channel. One engine thread owns the model, the scheduler, and the cache. Cancelling a stream frees that sequence's blocks. Stop strings are withheld from SSE until they cannot still grow into a match.
