from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence as SeqType, Tuple

import torch


class OutOfBlocksError(RuntimeError):
    pass


@dataclass
class Sequence:
    """A single request/sequence for incremental generation.

    This class is intentionally small and independent from minisglang.

    Concepts:
    - `token_ids`: CPU-side ids for convenience/debug.
    - `block_ids[pos]`: physical KV slot id for logical position `pos`.
      In this simplified setup, block size == 1 token.
    - `prompt_len`: initial prompt length.
    - `cached_len`: how many tokens' KV have been written to KV cache.

    Typical flow:
    1) Create with prompt token ids.
    2) Allocate blocks for prompt (`allocate_for_prefill`).
    3) Run prefill forward and store KV, then call `mark_prefill_done()`.
    4) For each decode step: sample next token, then `append_token_and_allocate()`
       before running the next forward that will store KV for that token.
    """

    token_ids: List[int]
    max_new_tokens: int
    uid: int = 0

    prompt_len: int = field(init=False)
    cached_len: int = field(default=0, init=False)

    # --- Scheduling / benchmarking helpers ---
    # Virtual reservation of future decode blocks (max_new_tokens budget).
    reserved_decode: int = field(default=0, init=False)
    # Next token to be appended/allocated on the next decode step.
    pending_token: Optional[int] = field(default=None, init=False)

    # Physical slots, on the target device (int32). Length == current sequence length.
    block_ids: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.int32))

    # Optional: track whether we're still filling prompt.
    phase: str = field(default="prefill", init=False)

    def __post_init__(self) -> None:
        self.prompt_len = len(self.token_ids)
        if self.prompt_len <= 0:
            raise ValueError("prompt token_ids must be non-empty")

    @property
    def seq_len(self) -> int:
        return len(self.token_ids)

    @property
    def max_len(self) -> int:
        return self.prompt_len + int(self.max_new_tokens)

    @property
    def remaining_decode_budget(self) -> int:
        return self.max_len - self.seq_len

    def allocate_for_prefill(self, bm: "BlockManager", match_block_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Allocate KV slots for the prompt positions [0, prompt_len).

        Returns the allocated block ids tensor (device int32, length prompt_len).
        """
        if self.block_ids.numel() != 0:
            raise RuntimeError("prefill blocks already allocated")
        match_len = 0

        matched_blocks = torch.empty(0, dtype=torch.int32, device=bm.device)

        # 1. Handle Cache Hit (Prefix Reuse)
        if match_block_ids is not None and match_block_ids.numel() > 0:
            matched_blocks = match_block_ids.to(device=bm.device, dtype=torch.int32)
            match_len = matched_blocks.numel()
            if match_len > self.prompt_len:
                 raise ValueError(f"Match length {match_len} > prompt length {self.prompt_len}")

            # CRITICAL: this Sequence is about to hold these blocks, so we must increment ref counts.
            bm.incr_ref(matched_blocks)

        # 2. Allocate new blocks for the remainder
        needed = self.prompt_len - match_len
        if needed > 0:
            # allocate() naturally sets ref_count = 1 for new blocks
            new_blocks = bm.allocate(needed) 
            self.block_ids = torch.cat([matched_blocks, new_blocks], dim=0)
        else:
            self.block_ids = matched_blocks
            new_blocks = torch.empty(0, dtype=torch.int32, device=bm.device)

        self.phase = "prefill"
        self.cached_len = match_len # Mark matched part as already cached
        return new_blocks

    def mark_prefill_done(self) -> None:
        """Call after the model has stored KV for the whole prompt."""
        if self.block_ids.numel() != self.prompt_len:
            raise RuntimeError(
                "cannot mark prefill done: block_ids not allocated for full prompt"
            )
        self.cached_len = self.prompt_len
        self.phase = "decode"

    def append_token_and_allocate(self, bm: "BlockManager", token_id: int) -> Tuple[int, torch.Tensor]:
        """Append one token id and allocate a KV slot for it."""
        if self.phase != "decode":
            raise RuntimeError(f"append_token_and_allocate only valid in decode phase, got {self.phase}")

        if self.seq_len >= self.max_len:
            raise RuntimeError("sequence reached max_len")

        self.token_ids.append(int(token_id))
        pos = self.seq_len - 1

        new_block = bm.allocate(1) # ref_count initialized to 1
        if self.block_ids.numel() == 0:
            self.block_ids = new_block
        else:
            self.block_ids = torch.cat([self.block_ids, new_block], dim=0)
        return pos, new_block

    def mark_last_token_cached(self) -> None:
        """Call after storing KV for the last appended token."""
        if self.cached_len >= self.seq_len:
            return
        if self.cached_len != self.seq_len - 1:
            raise RuntimeError(
                f"cached_len invariant violated: cached_len={self.cached_len}, seq_len={self.seq_len}"
            )
        self.cached_len += 1

    def free(self, bm: "BlockManager") -> None:
        """Return all allocated blocks to the block manager (decrement ref count)."""
        if self.block_ids.numel() > 0:
            bm.free(self.block_ids)
        self.block_ids = torch.empty(0, dtype=torch.int32, device=bm.device)

        # Reset scheduling helpers
        self.reserved_decode = 0
        self.pending_token = None


class BlockManager:
    """A simple block allocator for paged-KV cache.

    Assumptions (matching your current experiment goals):
    - Block size == 1 token.
    - One block id corresponds to one KV slot across all layers.

    This mirrors the simplest 'page_table' semantics:
    - `block_id` is the physical page index.
    """

    def __init__(self, num_blocks: int, device: torch.device | str = "cuda"):
        if num_blocks <= 0:
            raise ValueError("num_blocks must be > 0")
        self.device = torch.device(device)
        self.num_blocks = int(num_blocks)
        
        # Free list (stack)
        self._free: torch.Tensor = torch.arange(
            self.num_blocks, dtype=torch.int32, device=self.device
        )
        
        # Reference Counts: 0 means free (or in _free list), >0 means occupied
        self.ref_counts: torch.Tensor = torch.zeros(
            self.num_blocks, dtype=torch.int32, device=self.device
        )
        

    @property
    def free_count(self) -> int:
        return int(self._free.numel())

    def allocate(self, n: int) -> torch.Tensor:
        n = int(n)
        if n <= 0:
            return torch.empty(0, dtype=torch.int32, device=self.device)
        if n > self._free.numel():
            raise OutOfBlocksError(f"need {n} blocks, only {self._free.numel()} free")
        
        out = self._free[:n]
        self._free = self._free[n:]
        self.ref_counts[out] = 1
        return out

    def free(self, block_ids: torch.Tensor | Iterable[int]) -> None:
        if isinstance(block_ids, torch.Tensor):
            ids = block_ids
            if ids.numel() == 0:
                return
            if ids.dtype != torch.int32:
                ids = ids.to(dtype=torch.int32)
            if ids.device != self.device:
                ids = ids.to(device=self.device)
        else:
            ids = torch.tensor(list(block_ids), dtype=torch.int32, device=self.device)
            if ids.numel() == 0:
                return
        self.ref_counts[ids] -= 1
        just_freed_mask = (self.ref_counts[ids] == 0)
        reclaimable = ids[just_freed_mask]
        
        if reclaimable.numel() > 0:
            self._free = torch.cat([self._free, reclaimable], dim=0)
    
    def incr_ref(self, block_ids: torch.Tensor) -> None:
        """Manually increment reference count (e.g. for Cache Hit or Fork)."""
        if block_ids.numel() == 0:
            return
        
        ids = block_ids
        if ids.device != self.device:
            ids = ids.to(device=self.device)
            
        self.ref_counts[ids] += 1

class PagedKVCache:
    """A minimal KV cache buffer matching your experimental shape.

    Shape (block_size fixed at 1):
      [2, num_layers, num_blocks, 1, num_heads, head_dim]

    You can later reinterpret views to match FlashAttention/FlashInfer expectations.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        num_blocks: int,
        num_heads: int,
        head_dim: int,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.device = torch.device(device)
        self.dtype = dtype
        self.num_layers = int(num_layers)
        self.num_blocks = int(num_blocks)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)

        if self.num_layers <= 0 or self.num_blocks <= 0 or self.num_heads <= 0 or self.head_dim <= 0:
            raise ValueError("all dimensions must be > 0")

        self.buffer = torch.empty(
            (2, self.num_layers, self.num_blocks, 1, self.num_heads, self.head_dim),
            device=self.device,
            dtype=self.dtype,
        )

    def k(self, layer_id: int) -> torch.Tensor:
        return self.buffer[0, layer_id]

    def v(self, layer_id: int) -> torch.Tensor:
        return self.buffer[1, layer_id]


def build_page_table_from_sequence(seq: Sequence) -> torch.Tensor:
    """Build a simple (1, seqlen) page_table for a single sequence.

    With block_size=1, page_table[pos] == block_id for that token position.
    """
    if seq.block_ids.numel() != seq.seq_len:
        raise RuntimeError(
            f"block_ids length ({seq.block_ids.numel()}) != seq_len ({seq.seq_len})"
        )
    return seq.block_ids.view(1, -1).to(dtype=torch.int32)