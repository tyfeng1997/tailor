"""Teaching-oriented, standalone experiment: paged KV cache + minimal scheduler loop.

This file wires a small Llama3-style model to a *paged* KV cache where `block_size == 1`
(i.e. one physical block id per token position), and runs a continuous scheduler loop
that supports many queued requests under a fixed KV-cache capacity.
"""

def write_kv_cache(k_cache, v_cache, k, v, meta):
    """
    Write RoPE-applied K/V into the paged KV cache.

    Shapes:
    - k_cache, v_cache: (num_blocks, 1, nheads_k, head_dim)
    - k, v: (total_q, nheads_k, head_dim)
    - meta.out_loc: (total_q,), physical block id for each query token

    Rule:
    - k_cache[out_loc, 0] = k
    - v_cache[out_loc, 0] = v
    """
    # We assume `out_loc` is unique: one token per block (block_size=1).
    assert k.shape == v.shape
    assert k.shape[0] == meta.out_loc.shape[0]
    # Align dtype with the KV cache buffer.
    k = k.to(k_cache.dtype)
    v = v.to(v_cache.dtype)
    # Store into the cache.
    k_cache[meta.out_loc, 0, :, :] = k
    v_cache[meta.out_loc, 0, :, :] = v
import torch
import torch.nn as nn


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc1 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], dtype=cfg["dtype"], bias=False)
        self.fc2 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], dtype=cfg["dtype"], bias=False)
        self.fc3 = nn.Linear(cfg["hidden_dim"], cfg["emb_dim"], dtype=cfg["dtype"], bias=False)

    def forward(self, x):
        x_fc1 = self.fc1(x)
        x_fc2 = self.fc2(x)
        x = nn.functional.silu(x_fc1) * x_fc2
        return self.fc3(x)



def compute_rope_params(head_dim, theta_base=10_000, context_length=4096, freq_config=None, dtype=torch.float32):
    assert head_dim % 2 == 0, "Embedding dimension must be even"

    # Compute the inverse frequencies
    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2, dtype=dtype)[: (head_dim // 2)].float() / head_dim))

    # Frequency adjustments
    if freq_config is not None:
        low_freq_wavelen = freq_config["original_context_length"] / freq_config["low_freq_factor"]
        high_freq_wavelen = freq_config["original_context_length"] / freq_config["high_freq_factor"]

        wavelen = 2 * torch.pi / inv_freq

        inv_freq_llama = torch.where(
            wavelen > low_freq_wavelen, inv_freq / freq_config["factor"], inv_freq
        )

        smooth_factor = (freq_config["original_context_length"] / wavelen - freq_config["low_freq_factor"]) / (
            freq_config["high_freq_factor"] - freq_config["low_freq_factor"]
        )

        smoothed_inv_freq = (
            (1 - smooth_factor) * (inv_freq / freq_config["factor"]) + smooth_factor * inv_freq
        )

        is_medium_freq = (wavelen <= low_freq_wavelen) & (wavelen >= high_freq_wavelen)
        inv_freq_llama = torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)
        inv_freq = inv_freq_llama

    # Generate position indices
    positions = torch.arange(context_length, dtype=dtype)

    # Compute the angles
    angles = positions.unsqueeze(1) * inv_freq.unsqueeze(0)  # Shape: (context_length, head_dim // 2)

    # Expand angles to match the head_dim
    angles = torch.cat([angles, angles], dim=1)  # Shape: (context_length, head_dim)

    # Precompute sine and cosine
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    return cos, sin




class GroupedQueryAttention(nn.Module):
    def __init__(
            self, d_in, d_out, num_heads,
            num_kv_groups,
            dtype=None
        ):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        assert num_heads % num_kv_groups == 0, "num_heads must be divisible by num_kv_groups"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_key = nn.Linear(d_in, num_kv_groups * self.head_dim, bias=False, dtype=dtype)
        self.W_value = nn.Linear(d_in, num_kv_groups * self.head_dim, bias=False, dtype=dtype)
        self.num_kv_groups = num_kv_groups
        self.group_size = num_heads // num_kv_groups

        self.W_query = nn.Linear(d_in, d_out, bias=False, dtype=dtype)
        self.out_proj = nn.Linear(d_out, d_out, bias=False, dtype=dtype)

        # KV cache pointers injected externally for inference.
        self.k_cache = None
        self.v_cache = None

    def forward(self, x, meta, cos, sin):
        # x: (total_q, d_in)
        # meta: PagedAttentionMetadata with positions/page_table/cache_seqlens/...
        # 1. Q/K/V projection
        q = self.W_query(x)  # (total_q, d_out)
        k = self.W_key(x)    # (total_q, n_kv_groups * head_dim)
        v = self.W_value(x)  # (total_q, n_kv_groups * head_dim)
        nheads_k = self.num_kv_groups
        head_dim = self.head_dim
        # reshape k, v: (total_q, nheads_k, head_dim)
        k = k.view(-1, nheads_k, head_dim)
        v = v.view(-1, nheads_k, head_dim)
        # 2. RoPE (use meta.positions as absolute positions for each token)
        pos = meta.positions  # (total_q,)
        cos_pos = cos[pos]
        sin_pos = sin[pos]
        # k: (total_q, nheads_k, head_dim)
        k1 = k[..., : head_dim // 2]
        k2 = k[..., head_dim // 2:]
        cos_pos_k = cos_pos.unsqueeze(1)  # (total_q, 1, head_dim)
        sin_pos_k = sin_pos.unsqueeze(1)
        k_rot = torch.cat([-k2, k1], dim=-1)
        k_rope = k * cos_pos_k + k_rot * sin_pos_k
        # v does NOT apply RoPE
        # 3. Write KV into paged cache
        write_kv_cache(self.k_cache, self.v_cache, k_rope, v, meta)
        # 4. Q projection + rope
        q = q.view(-1, self.num_heads, head_dim)
        q1 = q[..., : head_dim // 2]
        q2 = q[..., head_dim // 2:]
        cos_pos_q = cos_pos.unsqueeze(1)
        sin_pos_q = sin_pos.unsqueeze(1)
        q_rot = torch.cat([-q2, q1], dim=-1)
        q = q * cos_pos_q + q_rot * sin_pos_q
        # Ensure q matches the KV cache dtype.
        q = q.to(self.k_cache.dtype)
        # 5. Call flash_attn_with_kvcache
        out = self.flash_attn_kernel(
            q=q,
            k_cache=self.k_cache,
            v_cache=self.v_cache,
            page_table=meta.page_table.to(torch.int32),
            cache_seqlens=meta.cache_seqlens.to(torch.int32),
            cu_seqlens_q=meta.cu_seqlens_q.to(torch.int32),
            cu_seqlens_k_new=meta.cu_seqlens_k_new.to(torch.int32),
            max_seqlen_q=meta.max_seqlen_q,
            softmax_scale=head_dim ** -0.5,
            causal=True,
            ver=3,
        )
        out = out.reshape(out.shape[0], -1)
        out = self.out_proj(out)
        return out
    
    
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = GroupedQueryAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            num_kv_groups=cfg["n_kv_groups"],
            dtype=cfg["dtype"]
        )
        self.ff = FeedForward(cfg)
        self.norm1 = nn.RMSNorm(cfg["emb_dim"], eps=1e-5, dtype=cfg["dtype"])
        self.norm2 = nn.RMSNorm(cfg["emb_dim"], eps=1e-5, dtype=cfg["dtype"])

    def forward(self, x, meta, cos, sin):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x, meta, cos, sin)
        x = x + shortcut
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = x + shortcut
        return x


class Llama3Model(nn.Module):
    def __init__(self, cfg, flash_attn_kernel=None, kv_caches=None):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=cfg["dtype"])
        self.trf_blocks = nn.ModuleList([
            TransformerBlock(cfg) for _ in range(cfg["n_layers"])
        ])
        self.final_norm = nn.RMSNorm(cfg["emb_dim"], eps=1e-5, dtype=cfg["dtype"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=cfg["dtype"])
        cos, sin = compute_rope_params(
            head_dim=cfg["emb_dim"] // cfg["n_heads"],
            theta_base=cfg["rope_base"],
            context_length=cfg["context_length"],
            freq_config=cfg["rope_freq"]
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.cfg = cfg
        self.flash_attn_kernel = flash_attn_kernel
        # kv_caches: List[(k_cache, v_cache)]
        self.kv_caches = kv_caches
        # Inject KV cache pointers / kernel into each layer.
        if kv_caches is not None:
            for l, block in enumerate(self.trf_blocks):
                block.att.k_cache = kv_caches[l][0]
                block.att.v_cache = kv_caches[l][1]
                block.att.flash_attn_kernel = flash_attn_kernel


    def forward_hidden(self, x, meta):
        """Return final hidden states for all query tokens (total_q, emb_dim)."""
        for block in self.trf_blocks:
            x = block(x, meta, self.cos, self.sin)
        x = self.final_norm(x)
        return x

    def forward_last_logits(self, x, meta):
        """Return logits for the last query token of each sequence (B, vocab).

        This avoids allocating a huge (total_q, vocab) tensor during prefill when
        total_q can be tens of thousands.
        """
        h = self.forward_hidden(x, meta)
        cu = meta.cu_seqlens_q
        # last index within flattened query tokens for each sequence
        last_idx = (cu[1:] - 1).to(dtype=torch.int64)
        last_h = h.index_select(0, last_idx)
        return self.out_head(last_h.to(self.cfg["dtype"]))

    def forward(self, x, meta):
        # Full logits for all query tokens (kept for compatibility; may OOM on large prefill).
        h = self.forward_hidden(x, meta)
        logits = self.out_head(h.to(self.cfg["dtype"]))
        return logits
    






def assign(left, right, tensor_name="unknown"):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch in tensor '{tensor_name}'. Left: {left.shape}, Right: {right.shape}")
    
    with torch.no_grad():
        if isinstance(right, torch.Tensor):
            left.copy_(right)
        else:
            left.copy_(torch.as_tensor(right, dtype=left.dtype, device=left.device))

    return left 


def load_weights_into_llama(model, param_config, params):
    model.tok_emb.weight = assign(model.tok_emb.weight, params["model.embed_tokens.weight"], "model.embed_tokens.weight")

    for l in range(param_config["n_layers"]):

        # Load attention weights
        model.trf_blocks[l].att.W_query.weight = assign(
            model.trf_blocks[l].att.W_query.weight,
            params[f"model.layers.{l}.self_attn.q_proj.weight"],
            f"model.layers.{l}.self_attn.q_proj.weight"
        )
        model.trf_blocks[l].att.W_key.weight = assign(
            model.trf_blocks[l].att.W_key.weight,
            params[f"model.layers.{l}.self_attn.k_proj.weight"],
            f"model.layers.{l}.self_attn.k_proj.weight"
        )
        model.trf_blocks[l].att.W_value.weight = assign(
            model.trf_blocks[l].att.W_value.weight,
            params[f"model.layers.{l}.self_attn.v_proj.weight"],
            f"model.layers.{l}.self_attn.v_proj.weight"
        )
        model.trf_blocks[l].att.out_proj.weight = assign(
            model.trf_blocks[l].att.out_proj.weight,
            params[f"model.layers.{l}.self_attn.o_proj.weight"],
            f"model.layers.{l}.self_attn.o_proj.weight"
        )
        model.trf_blocks[l].norm1.weight = assign(
            model.trf_blocks[l].norm1.weight,
            params[f"model.layers.{l}.input_layernorm.weight"],
            f"model.layers.{l}.input_layernorm.weight"
        )

        # Load FeedForward weights
        model.trf_blocks[l].ff.fc1.weight = assign(
            model.trf_blocks[l].ff.fc1.weight,
            params[f"model.layers.{l}.mlp.gate_proj.weight"],
            f"model.layers.{l}.mlp.gate_proj.weight"
        )
        model.trf_blocks[l].ff.fc2.weight = assign(
            model.trf_blocks[l].ff.fc2.weight,
            params[f"model.layers.{l}.mlp.up_proj.weight"],
            f"model.layers.{l}.mlp.up_proj.weight"
        )
        model.trf_blocks[l].ff.fc3.weight = assign(
            model.trf_blocks[l].ff.fc3.weight,
            params[f"model.layers.{l}.mlp.down_proj.weight"],
            f"model.layers.{l}.mlp.down_proj.weight"
        )
        model.trf_blocks[l].norm2.weight = assign(
            model.trf_blocks[l].norm2.weight,
            params[f"model.layers.{l}.post_attention_layernorm.weight"],
            f"model.layers.{l}.post_attention_layernorm.weight"
        )

    # Load output layer weights
    model.final_norm.weight = assign(model.final_norm.weight, params["model.norm.weight"], "model.norm.weight")

    if "lm_head.weight" in params.keys():
        model.out_head.weight = assign(model.out_head.weight, params["lm_head.weight"], "lm_head.weight")
    else:
        model.out_head.weight = model.tok_emb.weight
        print("Model uses weight tying.")
        

# from safetensors.torch import load_file
# combined_weights = load_file("./Llama3.2-1B/model.safetensors")
# load_weights_into_llama(model, LLAMA32_CONFIG, combined_weights)
# model.to(device)
# del combined_weights  # free up memory



def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)  # add batch dimension
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)  # remove batch dimension
    return tokenizer.decode(flat.tolist())


def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):

    # For-loop is the same as before: Get logits, and only focus on last time step
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]

        # New: Filter logits with top_k sampling
        if top_k is not None:
            # Keep only top_k values
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(logits < min_val, torch.tensor(float('-inf')).to(logits.device), logits)

        # New: Apply temperature scaling
        if temperature > 0.0:
            logits = logits / temperature

            # New (not in book): numerical stability tip to get equivalent results on mps device
            # subtract rowwise max before softmax
            logits = logits - logits.max(dim=-1, keepdim=True).values
            
            # Apply softmax to get probabilities
            probs = torch.softmax(logits, dim=-1)  # (batch_size, context_len)

            # Sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)  # (batch_size, 1)

        # Otherwise same as before: get idx of the vocab entry with the highest logits value
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # (batch_size, 1)

        if idx_next == eos_id:  # Stop generating early if end-of-sequence token is encountered and eos_id is specified
            break

        # Same as before: append sampled index to the running sequence
        idx = torch.cat((idx, idx_next), dim=1)  # (batch_size, num_tokens+1)

    return idx


def sample_next_tokens_from_logits(seqs, meta, logits, tokenizer, *, temperature: float = 0.0, top_k=None, top_p=None):
    """Pick next tokens for each sequence from flattened logits.

    Returns `list[int]`.
    - If `temperature == 0`, use deterministic argmax (after top_k/top_p filtering).
    - If `temperature > 0`, apply temperature scaling, then top_k/top_p filtering,
      and finally sample from softmax.
    """
    cu = meta.cu_seqlens_q.cpu().tolist()
    next_tokens = []
    device = logits.device
    dtype = logits.dtype
    for i, _ in enumerate(seqs):
        start, end = cu[i], cu[i + 1]
        logits_i = logits[start:end]
        # Use the last timestep logits for this sequence.
        logits_vec = logits_i[-1]

        # 1) Numerical stability: shift by max
        logits_shift = logits_vec - logits_vec.max()

        # 2) Top-K filtering
        if top_k is not None:
            k = int(top_k)
            if k <= 0:
                pass
            else:
                k = min(k, logits_shift.numel())
                topk_vals, _ = torch.topk(logits_shift, k)
                min_val = topk_vals[-1]
                neg_inf = torch.tensor(float('-inf'), device=device, dtype=dtype)
                logits_shift = torch.where(logits_shift < min_val, neg_inf, logits_shift)

        # 3) Top-P (nucleus) filtering
        if top_p is not None:
            p = float(top_p)
            if 0.0 < p < 1.0:
                # Sort logits and keep the smallest prefix whose cumulative prob exceeds p.
                sorted_logits, sorted_idx = torch.sort(logits_shift, descending=True)
                probs_sorted = torch.softmax(sorted_logits, dim=0)
                cum_probs = probs_sorted.cumsum(dim=0)
                # First index where cumulative prob > p
                exceed = torch.nonzero(cum_probs > p, as_tuple=False)
                if exceed.numel() == 0:
                    keep_n = probs_sorted.numel()
                else:
                    keep_n = int(exceed[0].item()) + 1
                if keep_n < probs_sorted.numel():
                    cutoff_idx = sorted_idx[keep_n:]
                    neg_inf = torch.tensor(float('-inf'), device=device, dtype=dtype)
                    logits_shift[cutoff_idx] = neg_inf

        # 4) Argmax or sampling
        if temperature == 0.0:
            # Deterministic choice (after filtering)
            next_id = int(torch.argmax(logits_shift).item())
        else:
            # Temperature scaling + multinomial sampling
            scaled = logits_shift / float(temperature)
            # Guard against all -inf => softmax NaN
            if not torch.isfinite(scaled).any():
                next_id = int(torch.argmax(logits_shift).item())
            else:
                probs = torch.softmax(scaled, dim=-1)
                # Fallback to argmax on numerical issues
                if torch.isnan(probs).any() or probs.sum() <= 0.0:
                    next_id = int(torch.argmax(logits_shift).item())
                else:
                    next_id = int(torch.multinomial(probs, num_samples=1).item())

        next_tokens.append(next_id)

    return next_tokens


def sample_next_tokens_from_batch_logits(logits, *, temperature: float = 0.0, top_k=None, top_p=None):
    """Sample next tokens from per-sequence logits of shape (B, vocab).

    This is used by the scheduler loop to avoid materializing (total_q, vocab) logits
    and to avoid synchronizing on cu_seqlens.
    """
    if logits.dim() != 2:
        raise ValueError(f"expected logits with shape (B, vocab), got {tuple(logits.shape)}")

    device = logits.device
    dtype = logits.dtype

    # 1) Numerical stability: shift by max per row
    logits_shift = logits - logits.max(dim=-1, keepdim=True).values

    # 2) Top-K filtering (optional)
    if top_k is not None:
        k = int(top_k)
        if k > 0 and k < logits_shift.shape[-1]:
            topk_vals, topk_idx = torch.topk(logits_shift, k, dim=-1)
            neg_inf = torch.tensor(float("-inf"), device=device, dtype=dtype)
            filtered = torch.full_like(logits_shift, neg_inf)
            filtered.scatter_(1, topk_idx, topk_vals)
            logits_shift = filtered

    # 3) Top-P filtering (optional; more expensive)
    if top_p is not None:
        p = float(top_p)
        if 0.0 < p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits_shift, descending=True, dim=-1)
            probs_sorted = torch.softmax(sorted_logits, dim=-1)
            cum_probs = probs_sorted.cumsum(dim=-1)
            # Keep at least 1 token
            keep = cum_probs <= p
            keep[..., 0] = True
            neg_inf = torch.tensor(float("-inf"), device=device, dtype=dtype)
            sorted_logits = torch.where(keep, sorted_logits, neg_inf)
            # Scatter back to original order
            restored = torch.full_like(logits_shift, neg_inf)
            restored.scatter_(1, sorted_idx, sorted_logits)
            logits_shift = restored

    # 4) Argmax or sampling
    if temperature == 0.0:
        next_ids = torch.argmax(logits_shift, dim=-1)
        return [int(x) for x in next_ids.tolist()]

    scaled = logits_shift / float(temperature)
    # Handle degenerate all -inf rows
    finite_mask = torch.isfinite(scaled).any(dim=-1)
    # Softmax + multinomial
    probs = torch.softmax(scaled, dim=-1)
    # If a row is invalid, fall back to argmax of logits_shift
    next_ids = torch.argmax(logits_shift, dim=-1)
    if finite_mask.all():
        next_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)
    else:
        if finite_mask.any():
            sampled = torch.multinomial(probs[finite_mask], num_samples=1).squeeze(-1)
            next_ids = next_ids.clone()
            next_ids[finite_mask] = sampled
    return [int(x) for x in next_ids.tolist()]

def run_scheduler_loop(bm, scheduler, model, meta_builder, tokenizer, 
                       prefix_cache=None, 
                       num_decode_steps: int | None = None, 
                       temperature: float = 0.0, top_k=None, top_p=None,
                       *,
                       stop_on_eos: bool = True,
                       prefill_batch_size: int = 1024,
                       decode_batch_size: int = 1024,
                       max_outer_iters: int | None = None,
                       log_every: int = 0,
                       log_finished: int = 0,
                       log_finished_max_tokens: int = 32,
                       log_finished_max_chars: int = 400,
                       verify_max_new_tokens: bool = True,
                       verify_raise: bool = False,
                       logger=None):
    """A continuous scheduler worker loop.

    This loop is the "engine" used by the experiments:

    - It repeatedly admits requests (KV-capacity bounded), runs prompt prefill,
      then runs 1-token decode steps with continue-batching.
    - It is designed to handle very large queues (e.g. 10k requests) under a
      fixed KV cache capacity.

    Key concepts / invariants (teaching notes):

    - `block_size == 1`:
        Each token position maps to exactly one physical KV block id.
        So `Sequence.block_ids[pos]` is *the* physical slot for that token.

    - `Sequence.cached_len`:
        How many tokens already have KV written. For decode, we maintain:
        `cached_len == seq_len - 1` before we append/allocate the next token.

    - `Sequence.pending_token`:
        The sampled next token id that will be appended on the *next* decode step.
        This decouples batching order: the token sampled for sequence i does not
        depend on whether it is adjacent in the next batch.

    - Reservation-based admission:
        The scheduler reserves `max_new_tokens` blocks up-front when admitting a
        request, so we do not run out of blocks mid-flight.

    - OOM avoidance during prefill:
        Prefill can have large `total_q`; we compute only per-sequence last-token
        logits `(B, vocab)` via `model.forward_last_logits()`.

    For offline benchmarks, set `stop_on_eos=False` to ignore EOS and stop only
    by `max_new_tokens`.

    Note: num_decode_steps is kept for compatibility but is not used for stopping.
    Use max_outer_iters to bound the work per call.
    """

    eos_id = getattr(tokenizer, "eos_token_id", None)

    # Prefer a local, dependency-free colored logger.
    if logger is None:
        try:
            from utils.logger import init_logger

            logger = init_logger("experiments.llama3_2", suffix="sched")
        except Exception:
            logger = None

    finished_logged = 0

    def _maybe_log_finished(seq, why: str):
        nonlocal finished_logged
        prompt_len = int(getattr(seq, "prompt_len", 0))
        token_ids = list(getattr(seq, "token_ids", []))
        gen_ids = token_ids[prompt_len:]
        gen_len = len(gen_ids)

        # Verification: in benchmark mode (stop_on_eos=False) we expect to generate exactly max_new_tokens.
        if (not stop_on_eos) and verify_max_new_tokens:
            expected = getattr(seq, "max_new_tokens", None)
            if expected is None:
                max_len = getattr(seq, "max_len", None)
                if max_len is not None:
                    expected = int(max_len) - prompt_len
            if expected is not None:
                expected = int(expected)
                if gen_len != expected:
                    msg = (
                        f"[verify] uid={getattr(seq, 'uid', '?')} expected_gen={expected} actual_gen={gen_len} "
                        f"prompt_len={prompt_len} total_len={len(token_ids)} why={why}"
                    )
                    if logger is not None:
                        logger.warning(msg)
                    else:
                        print(msg)
                    if verify_raise:
                        raise AssertionError(msg)

        # Optional detailed printing (bounded) for a few finished sequences.
        if log_finished <= 0 or finished_logged >= int(log_finished):
            return

        finished_logged += 1

        if logger is None:
            return

        logger.info(
            f"[finish] uid={getattr(seq, 'uid', '?')} why={why} "
            f"prompt_len={prompt_len} gen_len={gen_len} total_len={len(token_ids)}"
        )

        if gen_len > 0:
            # Token-level view (tail only, to avoid flooding).
            tail_n = max(1, int(log_finished_max_tokens))
            tail_ids = gen_ids[-tail_n:]
            try:
                tail_toks = tokenizer.convert_ids_to_tokens(tail_ids)
            except Exception:
                tail_toks = tail_ids
            logger.info(f"  gen_ids_tail  = {tail_ids}")
            logger.info(f"  gen_toks_tail = {tail_toks}")

            # Text-level view (truncated).
            try:
                gen_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
            except Exception:
                gen_text = tokenizer.decode(gen_ids)
            max_chars = max(0, int(log_finished_max_chars))
            if max_chars and len(gen_text) > max_chars:
                gen_text = gen_text[-max_chars:]
            logger.info(f"  gen_text_tail = {gen_text!r}")

    outer = 0
    while True:
        if max_outer_iters is not None and outer >= int(max_outer_iters):
            break
        outer += 1

        # ============================================================
        # (0) Admission stage
        # ============================================================
        # Try to admit more work from `scheduler.waiting`.
        # Strategy B: not FIFO. We scan and admit any request that fits.
        #
        # Fitting means: (free_blocks - reserved_total) >= prompt_need + max_new_tokens
        # where `prompt_need` accounts for prefix-cache hits.
        admitted = 0
        if hasattr(scheduler, "try_admit"):
            admitted = scheduler.try_admit(prefix_cache=prefix_cache)

        if log_every and (outer == 1 or outer % int(log_every) == 0 or admitted > 0):
            waiting_n = len(getattr(scheduler, "waiting", []))
            prefill_n = len(getattr(scheduler, "prefill_ready", []))
            decode_n = len(getattr(scheduler, "decode_ready", []))
            finished_n = len(getattr(scheduler, "finished", []))
            reserved_total = int(getattr(scheduler, "reserved_total", 0))
            free_blocks = int(getattr(bm, "free_count", -1))
            cache_flag = "on" if prefix_cache is not None else "off"
            msg = (
                f"iter={outer} admitted={admitted} "
                f"waiting={waiting_n} prefill={prefill_n} decode={decode_n} finished={finished_n} "
                f"reserved={reserved_total} free={free_blocks} cache={cache_flag}"
            )

            # Heuristic: if we still have waiting but can't admit anything, we're block-bound.
            if waiting_n > 0 and admitted == 0 and (free_blocks - reserved_total) <= 0:
                if logger is not None:
                    logger.warning(msg + " [BLOCK-BOUND]")
                else:
                    print("[loop][WARN] " + msg + " [BLOCK-BOUND]")
            else:
                if logger is not None:
                    logger.info(msg)
                else:
                    print("[loop] " + msg)

        # Exit condition: nothing waiting, nothing runnable.
        if not scheduler.has_work():
            break

        # ============================================================
        # (1) Prefill stage
        # ============================================================
        # For each admitted sequence, we need to write prompt KV into the cache.
        #
        # The meta builder flattens per-seq queries into `meta.input_ids_flat`,
        # and the attention kernel writes KV to `meta.out_loc` (physical block ids).
        prefill_batch = scheduler.pop_prefill_batch(prefill_batch_size)
        if prefill_batch:
            # Edge case: fully cached prompt => q_len == 0 (nothing to compute).
            # We cannot call prefill in that case.
            #
            # Fallback used here (for keeping the experiment moving):
            # - Treat it as prefill-done.
            # - Seed `pending_token` from the last prompt token so decode can start.
            #
            # In a production engine you would handle this differently (e.g. run a
            # dedicated decode step with the last prompt token as query).
            runnable = []
            for s in prefill_batch:
                if (s.seq_len - s.cached_len) <= 0:
                    s.mark_prefill_done()
                    if s.reserved_decode <= 0:
                        _maybe_log_finished(s, why="prefill_cached_no_decode")
                        scheduler.mark_finished(s)
                    else:
                        if s.pending_token is None:
                            s.pending_token = int(s.token_ids[-1])
                        scheduler.decode_ready.append(s)
                else:
                    runnable.append(s)

            if runnable:
                # Build paged-attention metadata for prompt suffixes.
                # If prefix cache hits, only the uncached suffix contributes to Q.
                meta = meta_builder.build(runnable, mode="prefill")
                x = model.tok_emb(meta.input_ids_flat)
                with torch.no_grad():
                    # IMPORTANT: only compute per-seq last logits to avoid (total_q, vocab) OOM.
                    logits_last = model.forward_last_logits(x, meta)

                # Sample the first decode token for each sequence and store it as pending.
                # We do NOT append it yet: we append+allocate at the start of the decode step.
                next_tokens = sample_next_tokens_from_batch_logits(
                    logits_last,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )

                for s, tid in zip(runnable, next_tokens):
                    # Mark prefill done: cached_len becomes prompt_len.
                    scheduler.mark_prefill_done(s)
                    if s.reserved_decode > 0:
                        s.pending_token = int(tid)
                    if prefix_cache is not None:
                        # Insert ONLY the prompt part into the prefix cache.
                        # (Generated tokens are not inserted in this experiment.)
                        prompt_tokens = s.token_ids[: s.prompt_len]
                        prompt_blocks = s.block_ids[: s.prompt_len]
                        prefix_cache.insert(prompt_tokens, prompt_blocks)

            scheduler.release_finished()
            continue

        # ============================================================
        # (2) Decode stage: one token per sequence
        # ============================================================
        # Each decode iteration advances each selected sequence by exactly 1 token.
        #
        # Step ordering is important:
        #   1) Append the pending token to CPU token_ids and allocate 1 new KV block.
        #   2) Run the model for that token (mode="decode"), which writes KV.
        #   3) Sample the next token and put it into pending_token.
        decode_batch = scheduler.pop_decode_batch(decode_batch_size)
        if not decode_batch:
            scheduler.release_finished()
            continue

        runnable = []
        for s in decode_batch:
            # Stop condition by max_new_tokens budget.
            if s.seq_len >= s.max_len or s.reserved_decode <= 0:
                _maybe_log_finished(s, why="budget_exhausted")
                scheduler.mark_finished(s)
                continue

            if s.pending_token is None:
                # Should not happen; fallback to keep running.
                s.pending_token = int(s.token_ids[-1])

            # Consume reservation and allocate the new KV block for this token.
            tok = int(s.pending_token)
            s.pending_token = None
            s.append_token_and_allocate(bm, tok)
            s.reserved_decode -= 1
            scheduler.reserved_total -= 1
            runnable.append(s)

        if not runnable:
            scheduler.release_finished()
            continue

        meta = meta_builder.build(runnable, mode="decode")
        x = model.tok_emb(meta.input_ids_flat)
        with torch.no_grad():
            # Decode also uses last-logits path (cheap and consistent).
            logits_last = model.forward_last_logits(x, meta)

        next_tokens = sample_next_tokens_from_batch_logits(
            logits_last,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

        for s, next_id in zip(runnable, next_tokens):
            # We just wrote KV for the token we appended above.
            s.mark_last_token_cached()

            is_full = (s.seq_len >= s.max_len) or (s.reserved_decode <= 0)
            is_eos = (stop_on_eos and eos_id is not None and int(next_id) == int(eos_id))

            if is_full or is_eos:
                # If stopping early due to EOS, release the remaining reservation.
                if is_eos and s.reserved_decode > 0:
                    scheduler.reserved_total -= int(s.reserved_decode)
                    s.reserved_decode = 0
                _maybe_log_finished(s, why=("eos" if is_eos else "max_len_or_budget"))
                scheduler.mark_finished(s)
            else:
                # Keep the sequence alive: carry the sampled token into pending_token,
                # and it will be appended+allocated at the next decode step.
                s.pending_token = int(next_id)
                scheduler.decode_ready.append(s)

        scheduler.release_finished()


def run_offline_benchmark_random(
    runner,
    *,
    num_seqs: int = 256,
    max_input_len: int = 1024,
    max_new_tokens: int = 1024,
    seed: int = 0,
    logger=None,
):
    """Offline benchmark for the experimental scheduler/worker loop.

    Spec:
    - Sample `num_seqs=256` random input sequences.
    - Disable radix/prefix cache (random sequences won't hit).
    - Prompt length sampled from [0, max_input_len] (this code uses [1, max_input_len]
      because Sequence requires non-empty prompt).
    - max_new_tokens per request sampled from [0, max_new_tokens].
    """

    import random
    import time

    from paged_kv.block_manager import Sequence

    if logger is None:
        try:
            from utils.logger import init_logger

            logger = init_logger("experiments.llama3_2", suffix="bench")
        except Exception:
            logger = None

    random.seed(int(seed))

    vocab_size = int(getattr(runner.model, "cfg", {}).get("vocab_size", 0) or 128_256)
    num_seqs = int(num_seqs)
    max_input_len = int(max_input_len)
    max_new_tokens = int(max_new_tokens)
    if num_seqs <= 0:
        raise ValueError("num_seqs must be > 0")
    if max_input_len <= 0:
        raise ValueError("max_input_len must be > 0")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")

    seqs = []
    total_prompt_tokens = 0
    total_out_tokens = 0

    for i in range(num_seqs):
        # NOTE: Sequence requires non-empty prompt; approximate [0, max_input_len] as [1, max_input_len].
        prompt_len = random.randint(1, max_input_len)
        out_len = random.randint(0, max_new_tokens)

        token_ids = [random.randint(0, vocab_size - 1) for _ in range(prompt_len)]
        seqs.append(Sequence(token_ids=token_ids, max_new_tokens=out_len, uid=i))
        total_prompt_tokens += int(prompt_len)
        total_out_tokens += int(out_len)

    runner.add_sequences(seqs)

    if logger is not None:
        logger.info(
            f"==== Offline Bench (random tokens) ==== num_seqs={num_seqs} "
            f"max_input_len={max_input_len} max_new_tokens={max_new_tokens} seed={seed}"
        )
        logger.info(
            f"Total prompt tokens: {total_prompt_tokens} | Total output tokens (planned): {total_out_tokens}"
        )
        logger.info("prefix_cache enabled: False")

    t0 = time.time()
    runner.run(
        run_scheduler_loop,
        num_decode_steps=None,
        temperature=0.0,
        top_k=None,
        top_p=None,
        stop_on_eos=False,
        log_every=0,
        log_finished=0,
        verify_max_new_tokens=False,
        use_prefix_cache=False,
        logger=logger,
    )
    dt = time.time() - t0

    # Throughput is measured on output tokens only (consistent with common offline decode benchmarks).
    out_tps = (float(total_out_tokens) / dt) if dt > 0 else float("inf")
    total_tps = (float(total_prompt_tokens + total_out_tokens) / dt) if dt > 0 else float("inf")

    if logger is not None:
        logger.info(f"Time: {dt:.2f}s")
        logger.info(f"Throughput (output only): {out_tps:.2f} tok/s")
        logger.info(f"Throughput (prompt+output): {total_tps:.2f} tok/s")
    else:
        print(f"Time: {dt:.2f}s")
        print(f"Throughput (output only): {out_tps:.2f} tok/s")
        print(f"Throughput (prompt+output): {total_tps:.2f} tok/s")

LLAMA32_CONFIG = {
    "vocab_size": 128_256,           # Vocabulary size
    "context_length": 131_072,       # Context length that was used to train the model
    "emb_dim": 2048,                 # Embedding dimension
    "n_heads": 32,                   # Number of attention heads
    "n_layers": 16,                  # Number of layers
    "hidden_dim": 8192,              # Size of the intermediate dimension in FeedForward
    "n_kv_groups": 8,                # Key-Value groups for grouped-query attention
    "rope_base": 500_000.0,          # The base in RoPE's "theta"
    "dtype": torch.bfloat16,         # Lower-precision dtype to reduce memory usage
    "rope_freq": {                   # RoPE frequency scaling
        "factor": 32.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_context_length": 8192,
    }
}

if __name__ == "__main__":
    import argparse
    import os
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["demo", "bench"], default="demo")
    parser.add_argument("--num_seqs", type=int, default=256)
    parser.add_argument("--max_input_len", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    model_path = os.path.expanduser("~/huggingface/Llama-3.2-1B-Instruct/model.safetensors")
    tokenizer_path = os.path.expanduser("~/huggingface/Llama-3.2-1B-Instruct/")
    
    from paged_kv.runner import ModelRunner
    
    # Initialize runner
    runner = ModelRunner.from_pretrained(
        config=LLAMA32_CONFIG,
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        device="cuda" if torch.cuda.is_available() else "cpu",
        model_cls=Llama3Model,
        load_weights_fn=load_weights_into_llama,
        num_blocks=80_000,  # KV-cache capacity in blocks (block_size=1)
    )

    initial_free = runner.bm.free_count
    print(f"BM initial free_count: {initial_free}")

    if args.mode == "bench":
        run_offline_benchmark_random(
            runner,
            num_seqs=args.num_seqs,
            max_input_len=args.max_input_len,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
        )
    else:
        # ==========================================
        # Demo: 2 prompts + print sampled outputs
        # ==========================================
        from utils.logger import init_logger

        log = init_logger("experiments.llama3_2", suffix="demo")
        log.info("==== Demo: 2 prompts ====")

        enable_prefix_cache = False
        log.info(f"prefix_cache enabled: {enable_prefix_cache}")

        prompts = [
            ("Introduce yourself in 3 sentences.", 64),
            ("List all prime numbers within 100.", 128),
        ]

        for i, (text, max_new) in enumerate(prompts):
            seq = runner.add_prompt_text(text, max_new_tokens=max_new)
            log.info(f"[enqueue] uid={seq.uid} prompt_len={seq.prompt_len} max_new={seq.max_new_tokens}")

        log.info(f"Enqueued: {len(prompts)}")
        log.info(f"Scheduler waiting: {len(runner.scheduler.waiting)}")

        # Run to completion; print generated tokens/text for both requests.
        runner.run(
            run_scheduler_loop,
            num_decode_steps=None,
            temperature=0.0,
            top_k=None,
            top_p=None,
            stop_on_eos=False,
            log_every=0,
            log_finished=2,
            log_finished_max_tokens=64,
            log_finished_max_chars=800,
            verify_max_new_tokens=True,
            verify_raise=False,
            use_prefix_cache=enable_prefix_cache,
            logger=log,
        )

        log.info("==== Done ====")