from typing import Iterable, List, Optional ,Dict
from .block_manager import BlockManager, Sequence, PagedKVCache
from .scheduler import Scheduler
from .meta_builder import PagedAttentionMetaBuilder
import torch
class RadixTreeNode:
    def __init__(self, block_id: int):
        self.block_id = block_id
        # key: token_id, value: RadixTreeNode
        self.children: Dict[int, RadixTreeNode] = {}

class RadixCache:
    """
    A Trie-based cache for block_size=1 paged attention.
    Each node represents 1 token and holds the reference to 1 physical block.
    """
    def __init__(self, block_manager: BlockManager):
        self.bm = block_manager
        # Root node doesn't hold a block, just entry point
        self.root = RadixTreeNode(block_id=-1) 

    def match_prefix(self, token_ids: List[int]) -> torch.Tensor:
        """
        Traverse the tree to find the longest common prefix.
        Returns:
            Tensor of block_ids (int32) corresponding to the matched prefix.
        """
        node = self.root
        matched_blocks = []
        
        for tid in token_ids:
            if tid in node.children:
                node = node.children[tid]
                matched_blocks.append(node.block_id)
            else:
                break
        
        # We do NOT incr_ref here. The caller (Sequence.allocate_for_prefill)
        # is responsible for incrementing ref counts for the blocks it decides to reuse.
        return torch.tensor(matched_blocks, dtype=torch.int32, device=self.bm.device)

    def insert(self, token_ids: List[int], block_ids: torch.Tensor):
        """
        Insert a sequence trace into the tree.
        Only increments ref_count for NEW nodes created.
        """
        if len(token_ids) != block_ids.numel():
            # block_ids might include the prefix blocks, which is fine.
            # We assume block_ids maps 1-to-1 to token_ids.
            raise ValueError(f"Length mismatch: tokens={len(token_ids)}, blocks={block_ids.numel()}")
        
        node = self.root
        
        # Ensure blocks are on CPU for iteration, or iterate tensor carefully
        # Keeping them on device is fine for indexing if we are careful
        cpu_blocks = block_ids.cpu().numpy()
        
        for i, tid in enumerate(token_ids):
            if tid in node.children:
                # Path exists, move down.
                # We do NOT incr_ref because the Tree already holds a ref for this node.
                node = node.children[tid]
                
                # Sanity check: The existing node should point to the same block_id
                # In a complex system, we might handle eviction/replacement here,
                # but for now assume consistency.
                if node.block_id != cpu_blocks[i]:
                    # This could happen if a block was freed and reused for a different token
                    # but our ref counting should prevent premature freeing.
                    # Or simple collision logic. For this mini-engine, let's just warn or overwrite.
                    pass
            else:
                # New path branch. Create node.
                bid = int(cpu_blocks[i])
                new_node = RadixTreeNode(block_id=bid)
                node.children[tid] = new_node
                node = new_node
                
                # CRITICAL: The Tree is now a new owner of this physical block.
                # We must increment the reference count.
                # We need to act on the tensor on device for the BM
                blk_tensor = block_ids[i].view(1) # maintain device
                self.bm.incr_ref(blk_tensor)



class ModelRunner:
    """Simple runner exposing a compact API for experiments.

    Usage example:
      runner = ModelRunner.from_pretrained(config, model_path, tokenizer_path)
      seq = runner.add_prompt_text("Hello world", max_new_tokens=50)
      runner.run(run_scheduler_loop, num_decode_steps=50)
    """

    def __init__(
        self,
        bm: BlockManager,
        model,
        meta_builder: PagedAttentionMetaBuilder,
        tokenizer,
        scheduler: Optional[Scheduler] = None,
        kv_caches: Optional[List] = None,
    ):
        self.bm = bm
        self.model = model
        self.meta_builder = meta_builder
        self.tokenizer = tokenizer
        self.scheduler = scheduler or Scheduler(bm)
        self.kv_caches = kv_caches
        self._next_uid = 0
        
        # Initialize Prefix Cache
        self.prefix_cache = RadixCache(bm)


    @classmethod
    def from_pretrained(
        cls,
        config,
        model_path: str,
        tokenizer_path: str,
        device: str = "cuda" if False else "cpu",
        num_blocks: Optional[int] = None,
        model_cls=None,
        load_weights_fn=None,
    ):
        import os
        import torch
        from transformers import AutoTokenizer
        from safetensors.torch import load_file
        
        flash_kernel = None
        try:
            from sgl_kernel.flash_attn import flash_attn_with_kvcache
            flash_kernel = flash_attn_with_kvcache
        except Exception:
            flash_kernel = None

        device = "cuda" if (torch.cuda.is_available() and device in ("cuda", True)) else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

        # Build KV caches per layer
        n_layers = config["n_layers"]
        nheads_k = config["n_kv_groups"]
        head_dim = config["emb_dim"] // config["n_heads"]
        kv_caches = []
        if num_blocks is None:
            num_blocks = 8192
        
        for l in range(n_layers):
            kv = PagedKVCache(
                num_layers=1,
                num_blocks=num_blocks,
                num_heads=nheads_k,
                head_dim=head_dim,
                device=device,
                dtype=config.get("dtype", torch.float16),
            )
            kv_caches.append((kv.k(0), kv.v(0)))

        if model_cls is None:
            try:
                from experiments.llama3_2 import Llama3Model
                model_cls = Llama3Model
            except Exception:
                raise RuntimeError("model_cls required")

        model = model_cls(config, flash_attn_kernel=flash_kernel, kv_caches=kv_caches)
        weights = load_file(model_path)
        if load_weights_fn is not None:
            load_weights_fn(model, config, weights)
        else:
            try:
                from experiments.llama3_2 import load_weights_into_llama
                load_weights_into_llama(model, config, weights)
            except Exception:
                raise RuntimeError("load_weights_fn required")
                
        model.to(device)
        model.eval()

        bm = BlockManager(num_blocks=num_blocks, device=device)
        meta_builder = PagedAttentionMetaBuilder()
        scheduler = Scheduler(bm)
        
        return cls(bm=bm, model=model, meta_builder=meta_builder, tokenizer=tokenizer, scheduler=scheduler, kv_caches=kv_caches)

    def add_sequences(self, seqs: Iterable[Sequence]):
        for s in seqs:
            self.scheduler.enqueue(s)

    def add_prompt_requests(self, requests: Iterable[tuple[str, int]]) -> List[Sequence]:
        """Enqueue many prompts for benchmarks.

        Each request is (text, max_new_tokens).
        """
        seqs: List[Sequence] = []
        for text, max_new_tokens in requests:
            seqs.append(self.add_prompt_text(text, max_new_tokens=max_new_tokens))
        return seqs

    def add_prompt_text(self, text: str, max_new_tokens: int = 50) -> Sequence:
        token_ids = self.tokenizer.encode(text)
        uid = self._next_uid
        self._next_uid += 1
        seq = Sequence(token_ids=token_ids, max_new_tokens=max_new_tokens, uid=uid)

        # Enqueue only; allocation happens in the scheduler worker loop (admission control).
        self.scheduler.enqueue(seq)
        return seq

    def run(
        self,
        run_loop_fn,
        num_decode_steps: Optional[int] = None,
        temperature=0.7,
        top_k=50,
        top_p=0.8,
        *,
        use_prefix_cache: bool = True,
        **kwargs,
    ):
        """Run the scheduler worker loop.

        - If num_decode_steps is None: run until all queues drain (offline completion).
        - If num_decode_steps is an int: bound work via max_outer_iters=num_decode_steps.
        """
        run_loop_fn(
            bm=self.bm,
            scheduler=self.scheduler,
            model=self.model,
            meta_builder=self.meta_builder,
            tokenizer=self.tokenizer,
            # Pass the cache instance to the loop so it can insert new blocks
            prefix_cache=self.prefix_cache if use_prefix_cache else None,
            num_decode_steps=num_decode_steps,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            max_outer_iters=num_decode_steps,
            **kwargs,
        )
