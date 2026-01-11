from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Literal, Sequence as TypingSequence

import torch

try:
    # When imported as a package module: `python -m experiments.paged_kv.meta_builder`
    from .block_manager import Sequence
except ImportError:  # pragma: no cover
    # When executed as a script: `python experiments/paged_kv/meta_builder.py`
    from block_manager import Sequence  # type: ignore


Mode = Literal["prefill", "decode"]


@dataclass(frozen=True)
class PagedAttentionMetadata:
    """Metadata needed to drive a paged-KV attention kernel, including flatten RoPE positions, input_ids, and out_loc.

    Shapes:
    - `page_table`: (B, max_seqlen_k)
    - `cache_seqlens`: (B,)
    - `cu_seqlens_q`: (B + 1,)
    - `cu_seqlens_k_new`: (B + 1,)
    - `positions`: (total_q,)
    - `input_ids_flat`: (total_q,)
    - `out_loc`: (total_q,)
    - `max_seqlen_q`, `max_seqlen_k`: int
    """
    page_table: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k_new: torch.Tensor
    positions: torch.Tensor
    input_ids_flat: torch.Tensor
    out_loc: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int


class PagedAttentionMetaBuilder:
    """Build paged-attention metadata from a list of `Sequence`.

    Supported modes are intentionally minimal to match your experiment constraints:
    - `prefill`: prefill where all sequences have `cached_len == 0`.
    - `decode`: decode step where each sequence contributes exactly 1 query token.

    This builder is *independent* from minisglang scheduling. It only needs `Sequence`.
    """

    def __init__(self, *, pad_block_id: int = 0):
        self.pad_block_id = int(pad_block_id)

    def build(self, seqs: TypingSequence[Sequence], *, mode: Mode) -> PagedAttentionMetadata:
        if len(seqs) == 0:
            raise ValueError("seqs must be non-empty")

        device = self._infer_device(seqs)

        self._validate_sequences(seqs, mode=mode)

        seqlens_k: List[int] = [s.seq_len for s in seqs]
        max_seqlen_k = max(seqlens_k)

        if mode == "decode":
            # Decode: 1 token query
            seqlens_q = [1 for _ in seqs]
        elif mode == "prefill":
            # Prefill: Query length = Total Length - Already Cached Length
            # Example: Prompt=5, Hit=3 -> Q_len=2
            seqlens_q = [s.seq_len - s.cached_len for s in seqs]
        else:
            raise AssertionError(f"unhandled mode: {mode}")
        
        
        max_seqlen_q = max(seqlens_q)
        if max_seqlen_q <= 0:
             raise ValueError("max_seqlen_q must be > 0. Did you request prefill for fully cached sequences?")
         
         
         

        cache_seqlens = torch.tensor(seqlens_k, device=device, dtype=torch.int32)
        
        # cu_seqlens_k_new: Cumulative sum of TOTAL lengths (0, L1, L1+L2...)
        cu_seqlens_k_new = torch.tensor([0] + seqlens_k, device=device, dtype=torch.int32).cumsum(dim=0)
        
        # cu_seqlens_q: Cumulative sum of QUERY lengths (0, q1, q1+q2...)
        # Note: In prefix cache, q_i < k_i
        cu_seqlens_q = torch.tensor([0] + seqlens_q, device=device, dtype=torch.int32).cumsum(dim=0)
        
        
        page_table = torch.full(
            (len(seqs), max_seqlen_k),
            fill_value=self.pad_block_id,
            device=device,
            dtype=torch.int32,
        )
        for i, s in enumerate(seqs):
            page_table[i, : s.seq_len] = s.block_ids.to(dtype=torch.int32, device=device)


        # flatten positions, input_ids, out_loc
        positions_list = []
        input_ids_list = []
        out_loc_list = []
        
        
        if mode == "prefill":
            for s in seqs:
                # Positions: [cached_len, cached_len+1, ..., seq_len-1]
                positions_list.append(torch.arange(s.cached_len, s.seq_len, device=device, dtype=torch.int32))
                # Inputs: Only the part that hasn't been processed
                input_ids_list.append(torch.tensor(s.token_ids[s.cached_len:], device=device, dtype=torch.int32))
                # Out Loc: Physical blocks for the new tokens
                out_loc_list.append(s.block_ids[s.cached_len:].to(dtype=torch.int32, device=device))
        
        elif mode == "decode":
            for s in seqs:
                positions_list.append(torch.tensor([s.seq_len - 1], device=device, dtype=torch.int32))
                input_ids_list.append(torch.tensor([s.token_ids[-1]], device=device, dtype=torch.int32))
                out_loc_list.append(s.block_ids[-1].view(1).to(dtype=torch.int32, device=device))
                
        positions = torch.cat(positions_list, dim=0)
        input_ids_flat = torch.cat(input_ids_list, dim=0)
        out_loc = torch.cat(out_loc_list, dim=0)

        return PagedAttentionMetadata(
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k_new=cu_seqlens_k_new,
            positions=positions,
            input_ids_flat=input_ids_flat,
            out_loc=out_loc,
            max_seqlen_q=int(max_seqlen_q),
            max_seqlen_k=int(max_seqlen_k),
        )

    @staticmethod
    def _infer_device(seqs: Iterable[Sequence]) -> torch.device:
        devices = {s.block_ids.device for s in seqs}
        if len(devices) != 1:
            raise ValueError(f"all seqs must be on the same device, got {devices}")
        return next(iter(devices))

    @staticmethod
    def _validate_sequences(seqs: TypingSequence[Sequence], *, mode: Mode) -> None:
        for s in seqs:
            if s.block_ids.numel() != s.seq_len:
                raise ValueError(
                    f"Sequence(uid={s.uid}) invalid: block_ids length ({s.block_ids.numel()}) != seq_len ({s.seq_len})"
                )

        if mode == "prefill":
            # For prefill, cached_len must be < seq_len (we need at least 1 token to compute)
            # If cached_len == seq_len, it should technically be handled, but usually prefill implies computing *something*.
            pass 

        if mode == "decode":
            bad = [s.uid for s in seqs if s.cached_len != s.seq_len - 1]
            if bad:
                raise ValueError(
                    f"decode requires cached_len == seq_len - 1, bad uids={bad}"
                )



def print_metadata(meta: PagedAttentionMetadata, *, color: bool = True, title: str = None) -> None:
    """Pretty-print all meta fields with optional ANSI color."""
    import sys
    import numpy as np
    # ANSI color helpers
    def c(text, code):
        if not color:
            return text
        return f"\033[{code}m{text}\033[0m"
    bold = lambda t: c(t, "1")
    blue = lambda t: c(t, "34")
    green = lambda t: c(t, "32")
    yellow = lambda t: c(t, "33")
    magenta = lambda t: c(t, "35")
    cyan = lambda t: c(t, "36")
    red = lambda t: c(t, "31")
    # Print title
    if title:
        print(bold(f"==== {title} ===="))
    # Print shapes
    print(bold("meta fields:"))
    print(f"  {blue('page_table')}: {list(meta.page_table.shape)}\n{meta.page_table.cpu().numpy()}")
    print(f"  {green('cache_seqlens')}: {list(meta.cache_seqlens.shape)} {meta.cache_seqlens.cpu().tolist()}")
    print(f"  {yellow('cu_seqlens_q')}: {list(meta.cu_seqlens_q.shape)} {meta.cu_seqlens_q.cpu().tolist()}")
    print(f"  {magenta('cu_seqlens_k_new')}: {list(meta.cu_seqlens_k_new.shape)} {meta.cu_seqlens_k_new.cpu().tolist()}")
    print(f"  {cyan('positions')}: {list(meta.positions.shape)} {meta.positions.cpu().tolist()}")
    print(f"  {cyan('input_ids_flat')}: {list(meta.input_ids_flat.shape)} {meta.input_ids_flat.cpu().tolist()}")
    print(f"  {red('out_loc')}: {list(meta.out_loc.shape)} {meta.out_loc.cpu().tolist()}")
    print(f"  {cyan('max_seqlen_q')}: {meta.max_seqlen_q}")
    print(f"  {cyan('max_seqlen_k')}: {meta.max_seqlen_k}")


if __name__ == "__main__":
    from block_manager import BlockManager
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bm = BlockManager(num_blocks=100, device=device)
    builder = PagedAttentionMetaBuilder()

    # 1. Request A: "Hello world" (Ids: 10, 11)
    seq_a = Sequence(token_ids=[10, 11], max_new_tokens=5, uid=1)
    # Normal prefill
    seq_a.allocate_for_prefill(bm) 
    print(f"Seq A Blocks: {seq_a.block_ids}")
    
    # Simulate: Seq A finishes prefill
    seq_a.mark_prefill_done()

    # 2. Request B: "Hello world again" (Ids: 10, 11, 12)
    # It reuses the "Hello world" prefix blocks
    seq_b = Sequence(token_ids=[10, 11, 12], max_new_tokens=5, uid=2)
    
    prefix_blocks = seq_a.block_ids  # Reuse A's blocks
    
    # Allocate with reuse
    new_blocks = seq_b.allocate_for_prefill(bm, match_block_ids=prefix_blocks)
    print(f"Seq B Blocks: {seq_b.block_ids} (New: {new_blocks})")
    
    # At this point: seq_b.cached_len should be 2 (prefix length)
    assert seq_b.cached_len == 2
    assert seq_b.phase == "prefill"
    meta = builder.build([seq_b], mode="prefill")
    
    print_metadata(meta, title="Prefix Cache Metadata")
    
    
    # Key properties to verify:
    # Q only computes the new suffix "again" (token 12) -> length 1
    assert meta.max_seqlen_q == 1 
    assert meta.cu_seqlens_q[-1] == 1
    
    # K includes the full "Hello world again" -> length 3
    assert meta.max_seqlen_k == 3
    assert meta.cu_seqlens_k_new[-1] == 3
    
    # Positions should be [2] because 0,1 are cached
    assert meta.positions[0] == 2
    
    # Input ids only include the new token [12]
    assert meta.input_ids_flat[0] == 12

    print("Prefix cache metadata validation passed!")
    