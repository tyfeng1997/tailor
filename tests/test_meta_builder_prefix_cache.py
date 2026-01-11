from __future__ import annotations

import torch

from paged_kv.block_manager import BlockManager, Sequence
from paged_kv.meta_builder import PagedAttentionMetaBuilder, print_metadata


def test_prefix_cache_metadata() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bm = BlockManager(num_blocks=100, device=device)
    builder = PagedAttentionMetaBuilder()

    # Request A: "Hello world" (Ids: 10, 11)
    seq_a = Sequence(token_ids=[10, 11], max_new_tokens=5, uid=1)
    seq_a.allocate_for_prefill(bm)
    seq_a.mark_prefill_done()

    # Request B: "Hello world again" (Ids: 10, 11, 12)
    seq_b = Sequence(token_ids=[10, 11, 12], max_new_tokens=5, uid=2)

    prefix_blocks = seq_a.block_ids
    new_blocks = seq_b.allocate_for_prefill(bm, match_block_ids=prefix_blocks)

    assert seq_b.cached_len == 2
    assert seq_b.phase == "prefill"
    assert new_blocks.numel() == 1

    meta = builder.build([seq_b], mode="prefill")

    # Optional debug print (kept off by default in CI-like runs)
    print_metadata(meta, title="Prefix Cache Metadata", color=False)

    # Q only computes the new suffix "again" (token 12)
    assert meta.max_seqlen_q == 1
    assert int(meta.cu_seqlens_q[-1]) == 1

    # K includes the full sequence length 3
    assert meta.max_seqlen_k == 3
    assert int(meta.cu_seqlens_k_new[-1]) == 3

    # Positions should be [2] because 0,1 are cached
    assert int(meta.positions[0]) == 2

    # Input ids only include the new token [12]
    assert int(meta.input_ids_flat[0]) == 12


if __name__ == "__main__":
    test_prefix_cache_metadata()
    print("Prefix cache metadata validation passed!")
