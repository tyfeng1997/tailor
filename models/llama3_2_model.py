from __future__ import annotations

import torch
import torch.nn as nn


def write_kv_cache(k_cache, v_cache, k, v, meta):
    """Write RoPE-applied K/V into the paged KV cache.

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


def compute_rope_params(
    head_dim,
    theta_base=10_000,
    context_length=4096,
    freq_config=None,
    dtype=torch.float32,
):
    assert head_dim % 2 == 0, "Embedding dimension must be even"

    inv_freq = 1.0 / (
        theta_base
        ** (
            torch.arange(0, head_dim, 2, dtype=dtype)[: (head_dim // 2)].float()
            / head_dim
        )
    )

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

    positions = torch.arange(context_length, dtype=dtype)
    angles = positions.unsqueeze(1) * inv_freq.unsqueeze(0)
    angles = torch.cat([angles, angles], dim=1)

    cos = torch.cos(angles)
    sin = torch.sin(angles)

    return cos, sin


class GroupedQueryAttention(nn.Module):
    def __init__(
        self,
        d_in,
        d_out,
        num_heads,
        num_kv_groups,
        dtype=None,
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
        q = self.W_query(x)
        k = self.W_key(x)
        v = self.W_value(x)
        nheads_k = self.num_kv_groups
        head_dim = self.head_dim

        k = k.view(-1, nheads_k, head_dim)
        v = v.view(-1, nheads_k, head_dim)

        pos = meta.positions
        cos_pos = cos[pos]
        sin_pos = sin[pos]

        k1 = k[..., : head_dim // 2]
        k2 = k[..., head_dim // 2 :]
        cos_pos_k = cos_pos.unsqueeze(1)
        sin_pos_k = sin_pos.unsqueeze(1)
        k_rot = torch.cat([-k2, k1], dim=-1)
        k_rope = k * cos_pos_k + k_rot * sin_pos_k

        write_kv_cache(self.k_cache, self.v_cache, k_rope, v, meta)

        q = q.view(-1, self.num_heads, head_dim)
        q1 = q[..., : head_dim // 2]
        q2 = q[..., head_dim // 2 :]
        cos_pos_q = cos_pos.unsqueeze(1)
        sin_pos_q = sin_pos.unsqueeze(1)
        q_rot = torch.cat([-q2, q1], dim=-1)
        q = q * cos_pos_q + q_rot * sin_pos_q

        q = q.to(self.k_cache.dtype)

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
            dtype=cfg["dtype"],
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
        self.trf_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = nn.RMSNorm(cfg["emb_dim"], eps=1e-5, dtype=cfg["dtype"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=cfg["dtype"])

        cos, sin = compute_rope_params(
            head_dim=cfg["emb_dim"] // cfg["n_heads"],
            theta_base=cfg["rope_base"],
            context_length=cfg["context_length"],
            freq_config=cfg["rope_freq"],
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.cfg = cfg
        self.flash_attn_kernel = flash_attn_kernel
        self.kv_caches = kv_caches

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
        """Return logits for the last query token of each sequence (B, vocab)."""
        h = self.forward_hidden(x, meta)
        cu = meta.cu_seqlens_q
        last_idx = (cu[1:] - 1).to(dtype=torch.int64)
        last_h = h.index_select(0, last_idx)
        return self.out_head(last_h.to(self.cfg["dtype"]))

    def forward(self, x, meta):
        h = self.forward_hidden(x, meta)
        logits = self.out_head(h.to(self.cfg["dtype"]))
        return logits


LLAMA32_CONFIG = {
    "vocab_size": 128_256,
    "context_length": 131_072,
    "emb_dim": 2048,
    "n_heads": 32,
    "n_layers": 16,
    "hidden_dim": 8192,
    "n_kv_groups": 8,
    "rope_base": 500_000.0,
    "dtype": torch.bfloat16,
    "rope_freq": {
        "factor": 32.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_context_length": 8192,
    },
}
