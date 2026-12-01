# Speculative decoding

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
