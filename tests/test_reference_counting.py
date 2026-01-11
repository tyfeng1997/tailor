from __future__ import annotations

import torch

from paged_kv.block_manager import BlockManager, Sequence


def test_reference_counting() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Testing on {device}...")

    # 1) Init BlockManager
    total_blocks = 10
    bm = BlockManager(num_blocks=total_blocks, device=device)
    print(f"[Init] Free blocks: {bm.free_count} (Expected {total_blocks})")
    assert bm.free_count == total_blocks

    # 2) Allocate Seq A (Prompt length = 3)
    seq_a = Sequence(token_ids=[1, 2, 3], max_new_tokens=5, uid=1)
    seq_a.allocate_for_prefill(bm)

    blocks_a = seq_a.block_ids
    print(f"[Alloc A] Seq A blocks: {blocks_a.tolist()}")
    print(f"[Alloc A] Free blocks: {bm.free_count} (Expected {total_blocks - 3})")

    # Ref count for A blocks: 1
    refs = bm.ref_counts[blocks_a]
    print(f"[Alloc A] Ref counts for A's blocks: {refs.tolist()} (Expected all 1)")
    assert torch.all(refs == 1)

    # 3) Simulate Cache Registration (Radix tree holds these blocks)
    print("[Cache] Registering blocks to cache...")
    bm.incr_ref(blocks_a)

    refs = bm.ref_counts[blocks_a]
    print(f"[Cache] Ref counts after cache register: {refs.tolist()} (Expected all 2)")
    assert torch.all(refs == 2)

    # 4) Allocate Seq B with Reuse (Cache Hit)
    seq_b = Sequence(token_ids=[1, 2, 3, 4], max_new_tokens=5, uid=2)
    matched_prefix = blocks_a

    # allocate_for_prefill should incr_ref on matched_prefix internally
    new_blocks_b = seq_b.allocate_for_prefill(bm, match_block_ids=matched_prefix)

    print(f"[Alloc B] Seq B blocks: {seq_b.block_ids.tolist()}")
    print(f"[Alloc B] New blocks for B: {new_blocks_b.tolist()}")

    refs_prefix = bm.ref_counts[matched_prefix]
    print(f"[Alloc B] Ref counts for shared prefix: {refs_prefix.tolist()} (Expected all 3)")
    assert torch.all(refs_prefix == 3)

    refs_new = bm.ref_counts[new_blocks_b]
    print(f"[Alloc B] Ref counts for B's new blocks: {refs_new.tolist()} (Expected all 1)")
    assert torch.all(refs_new == 1)

    # 5) Free Seq A
    print("[Free A] Freeing Seq A...")
    seq_a.free(bm)

    print(f"[Free A] Free blocks: {bm.free_count} (Expected {total_blocks - 4})")
    assert bm.free_count == total_blocks - 4

    refs_prefix = bm.ref_counts[matched_prefix]
    print(
        f"[Free A] Ref counts for shared prefix: {refs_prefix.tolist()} (Expected all 2: Cache + Seq B)"
    )
    assert torch.all(refs_prefix == 2)

    # 6) Free Seq B
    print("[Free B] Freeing Seq B...")
    seq_b.free(bm)

    print(f"[Free B] Free blocks: {bm.free_count} (Expected {total_blocks - 3})")
    assert bm.free_count == total_blocks - 3

    refs_prefix = bm.ref_counts[matched_prefix]
    print(f"[Free B] Ref counts for shared prefix: {refs_prefix.tolist()} (Expected all 1: Cache only)")
    assert torch.all(refs_prefix == 1)

    # 7) Simulate Cache Eviction
    print("[Evict] Evicting blocks from cache...")
    bm.free(matched_prefix)

    print(f"[Evict] Final free blocks: {bm.free_count} (Expected {total_blocks})")
    assert bm.free_count == total_blocks

    refs_prefix = bm.ref_counts[matched_prefix]
    print(f"[Evict] Final ref counts: {refs_prefix.tolist()} (Expected all 0)")
    assert torch.all(refs_prefix == 0)

    print("\nSUCCESS: Reference Counting Logic Verified!")


if __name__ == "__main__":
    test_reference_counting()
