from __future__ import annotations

from typing import List, Optional

import torch

from paged_kv.block_manager import BlockManager, Sequence


class Scheduler:
    """A minimal scheduler for KV-cache-bounded decoding.

    Queues:
    - waiting: not admitted yet (no prompt allocation)
    - prefill_ready: prompt blocks allocated, need prefill forward
    - decode_ready: prefill done, can do 1-token decode steps
    - finished: done, waiting for free()

    Admission control uses a virtual reservation of future decode blocks:
      free_blocks - reserved_total >= prompt_need + max_new_tokens

    This allows skipping FIFO (strategy B): scan waiting and admit any feasible request.

        Teaching notes:
        - Blocks are the scarce resource (block_size=1 => 1 block per token).
        - We reserve each admitted request's future decode budget up-front to avoid
            running out of blocks mid-flight.
        - The worker loop uses `Sequence.pending_token` so decode batching does not
            depend on the batch ordering of the previous step.
    """

    def __init__(self, block_manager: BlockManager):
        self.block_manager = block_manager

        self.waiting: List[Sequence] = []
        self.prefill_ready: List[Sequence] = []
        self.decode_ready: List[Sequence] = []
        self.finished: List[Sequence] = []

        # Sum of seq.reserved_decode for seqs currently admitted (prefill_ready + decode_ready)
        self.reserved_total: int = 0

    def enqueue(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def enqueue_many(self, seqs: List[Sequence]) -> None:
        self.waiting.extend(seqs)

    def has_work(self) -> bool:
        return bool(self.waiting or self.prefill_ready or self.decode_ready or self.finished)

    def _can_admit(self, *, need_prompt: int, need_decode_reserve: int) -> bool:
        free_blocks = self.block_manager.free_count
        return (free_blocks - self.reserved_total) >= (int(need_prompt) + int(need_decode_reserve))

    def try_admit(self, *, prefix_cache=None, max_admit: Optional[int] = None) -> int:
        """Try to admit as many waiting requests as possible.

        Strategy B: scan the waiting queue and admit any feasible request (not FIFO).
        """

        admitted = 0
        if max_admit is None:
            max_admit = 1 << 60

        while admitted < max_admit and self.waiting:
            found_idx = None
            found_match_blocks: Optional[torch.Tensor] = None
            found_need_prompt = 0

            # Scan to find any admissible request.
            for i, s in enumerate(self.waiting):
                match_blocks = None
                match_len = 0
                if prefix_cache is not None:
                    match_blocks = prefix_cache.match_prefix(s.token_ids)
                    match_len = int(match_blocks.numel())
                need_prompt = int(s.prompt_len - match_len)
                need_decode_reserve = int(s.max_new_tokens)

                if self._can_admit(need_prompt=need_prompt, need_decode_reserve=need_decode_reserve):
                    found_idx = i
                    found_match_blocks = match_blocks
                    found_need_prompt = need_prompt
                    break

            if found_idx is None:
                break

            s = self.waiting.pop(found_idx)

            # Allocate prompt blocks now.
            if found_match_blocks is None:
                found_match_blocks = torch.empty(0, dtype=torch.int32, device=self.block_manager.device)
            s.allocate_for_prefill(self.block_manager, match_block_ids=found_match_blocks)

            # Reserve future decode blocks.
            s.reserved_decode = int(s.max_new_tokens)
            self.reserved_total += int(s.reserved_decode)

            # If prompt is fully cached (rare exact-hit), meta_builder.prefill would have q_len==0.
            # Keep it in prefill_ready; the worker loop can decide how to handle this edge case.
            self.prefill_ready.append(s)
            admitted += 1

        return admitted

    def pop_prefill_batch(self, n: int) -> List[Sequence]:
        n = int(n)
        if n <= 0 or not self.prefill_ready:
            return []
        batch = self.prefill_ready[:n]
        self.prefill_ready = self.prefill_ready[n:]
        return batch

    def pop_decode_batch(self, n: int) -> List[Sequence]:
        n = int(n)
        if n <= 0 or not self.decode_ready:
            return []
        batch = self.decode_ready[:n]
        self.decode_ready = self.decode_ready[n:]
        return batch

    def mark_prefill_done(self, seq: Sequence) -> None:
        seq.mark_prefill_done()
        if seq.reserved_decode <= 0:
            self.finished.append(seq)
        else:
            self.decode_ready.append(seq)

    def mark_finished(self, seq: Sequence) -> None:
        self.finished.append(seq)

    def release_finished(self) -> None:
        """Free all finished seq blocks and release any remaining decode reservation."""
        for seq in self.finished:
            if seq.reserved_decode > 0:
                self.reserved_total -= int(seq.reserved_decode)
                seq.reserved_decode = 0
            seq.free(self.block_manager)
        self.finished.clear()
