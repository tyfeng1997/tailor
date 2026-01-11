# Mini Paged-KV Scheduler (Teaching Repo)

This is a **teaching-oriented** minimal LLM inference experiment that demonstrates:

- **Paged KV cache** with `block_size = 1` (one physical block per token position)
- **Prefix cache** (radix/trie) that reuses KV blocks for shared prompt prefixes
- A **KV-capacity-bounded scheduler** with admission control + continue-batching
- A practical **offline benchmark harness**

The core code lives in:

- [llama3_2.py](llama3_2.py): minimal Llama3-style model + scheduler loop + demo/bench CLI
- [paged_kv/](paged_kv/): block manager, metadata builder, paged-KV cache buffers
- [runner/](runner/): scheduler + runner + radix prefix cache

> If you are copying this into a new repo, rename this file to `README.md` at the new repo root.

---

## Requirements

- Linux + NVIDIA GPU
- CUDA-enabled PyTorch
- `transformers` + `safetensors` + `sgl_kernel`
- A FlashAttention KV-cache kernel:
  - This experiment expects `sgl_kernel.flash_attn.flash_attn_with_kvcache` to be available.

Model files:

- By default, [llama3_2.py](llama3_2.py) expects:
  - `~/huggingface/Llama-3.2-1B-Instruct/model.safetensors`
  - `~/huggingface/Llama-3.2-1B-Instruct/` (tokenizer dir)


---

## Quickstart (uv)

```bash
uv venv --python=3.12
source .venv/bin/activate
uv pip install -e .
```
or

```bash
uv sync
```

---

## Run: Demo (2 prompts)

Runs two prompts end-to-end and prints the generated token/text tail for sanity checking.

```bash
uv run python llama3_2.py --mode demo
```

---

## Run: Offline Benchmark (random tokens)

This stresses the scheduler under a fixed KV capacity.

Key benchmark settings:

- `stop_on_eos=False` (ignore EOS; stop only by `max_new_tokens`)
- Prefix cache disabled (random tokens have no useful prefix reuse)
- Per-request prompt length and `max_new_tokens` are randomly sampled

```bash
uv run python llama3_2.py --mode bench \
  --num_seqs 256 \
  --max_input_len 1024 \
  --max_new_tokens 1024 \
  --seed 0
```

---

## How it works (high level)

### 1) Paged KV cache with `block_size=1`

- Each token position maps to exactly one **block id**.
- `Sequence.block_ids[pos]` is the physical location used by the kernel.
- The KV cache buffers are shaped like (per layer):
  - `k_cache, v_cache: (num_blocks, 1, nheads_k, head_dim)`

### 2) Prefix cache (radix/trie)

- `RadixCache.match_prefix()` returns a list of block ids for the longest matched prefix.
- `Sequence.allocate_for_prefill()` increments reference counts for reused blocks.
- `RadixCache.insert()` increments reference counts only for **newly created** trie nodes.

The reference counting rules are implemented in [paged_kv/block_manager.py](paged_kv/block_manager.py).

Runnable validations live in [tests/](tests/):

- [tests/test_reference_counting.py](tests/test_reference_counting.py)
- [tests/test_meta_builder_prefix_cache.py](tests/test_meta_builder_prefix_cache.py)

Run them with `uv run`:

```bash
uv run python -m tests.test_reference_counting
uv run python -m tests.test_meta_builder_prefix_cache
```

### 3) Scheduler: admission control via reservation

The scheduler (see [runner/scheduler.py](runner/scheduler.py)) maintains:

- `waiting`: not admitted (no blocks allocated)
- `prefill_ready`: prompt blocks allocated; needs prefill forward
- `decode_ready`: prefill done; can decode 1 token at a time

Admission control uses a reservation to prevent out-of-blocks mid-flight:

- Admit only if:
  - `free_blocks - reserved_total >= prompt_need + max_new_tokens`

### 4) Worker loop: prefill → decode, continue-batching

The loop in [runner/loop.py](runner/loop.py) repeatedly:

1. Admits new requests (`try_admit`, non-FIFO strategy)
2. Runs **prefill** on a batch
3. Samples the next token and sets `Sequence.pending_token`
4. Runs **decode** steps (1 token per sequence), allocating one new block per token

### 5) Avoiding prefill OOM: last-token logits only

During prefill, `total_q` can be very large. Materializing `(total_q, vocab)` logits can OOM.

This experiment avoids that by computing only **per-sequence last-token logits** `(B, vocab)` via:

- `Llama3Model.forward_last_logits()`

---

## Limitations (intentional)

- `block_size=1` only (keeps the page_table semantics simple)
- No eviction policy for the prefix cache
- No chunked prefill, no speculative decoding, no TP/PP
- Sampling is intentionally simple (argmax by default)

---

## Acknowledgements & Notes

This repo is already very close to a “mini engine” prototype. Huge thanks to two excellent open-source projects:

- nano-vllm: https://github.com/GeeeekExplorer/nano-vllm
- mini-sglang: https://github.com/sgl-project/mini-sglang

I learned a lot from them—for example, how to build attention metadata (e.g., page tables, cu_seqlens, etc.), and how to plug those metadata into KV-cache kernels such as `flash_attn_with_kvcache` provided by `sgl_kernel`.

Also, to be clear: this project is not a full copy of either repo. I built it iteratively by trying to understand the concepts first, then re-implementing small, runnable examples, gradually expanding the system with the help of GPT-5.2. For instance, the current scheduler policy is intentionally a simple implementation aimed at teaching/experimentation.

In that sense, this project is basically my learning notes—compressing what I learned about paged-KV, prefix cache, and KV-capacity-bounded scheduling into a small but runnable codebase.

Performance note: with 80,000 blocks allocated, the throughput reaches **1990 tokens/s** on Llama3.2 1B (laptop RTX 4070). Screenshot: [image.jpg](image.jpg).

