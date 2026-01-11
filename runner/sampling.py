from __future__ import annotations

import torch


def sample_next_tokens_from_batch_logits(
    logits,
    *,
    temperature: float = 0.0,
    top_k=None,
    top_p=None,
):
    """Sample next tokens from per-sequence logits of shape (B, vocab).

    Used by the scheduler loop to avoid materializing (total_q, vocab) logits.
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
            keep = cum_probs <= p
            keep[..., 0] = True
            neg_inf = torch.tensor(float("-inf"), device=device, dtype=dtype)
            sorted_logits = torch.where(keep, sorted_logits, neg_inf)
            restored = torch.full_like(logits_shift, neg_inf)
            restored.scatter_(1, sorted_idx, sorted_logits)
            logits_shift = restored

    # 4) Argmax or sampling
    if temperature == 0.0:
        next_ids = torch.argmax(logits_shift, dim=-1)
        return [int(x) for x in next_ids.tolist()]

    scaled = logits_shift / float(temperature)
    finite_mask = torch.isfinite(scaled).any(dim=-1)
    probs = torch.softmax(scaled, dim=-1)

    next_ids = torch.argmax(logits_shift, dim=-1)
    if finite_mask.all():
        next_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)
    else:
        if finite_mask.any():
            sampled = torch.multinomial(probs[finite_mask], num_samples=1).squeeze(-1)
            next_ids = next_ids.clone()
            next_ids[finite_mask] = sampled

    return [int(x) for x in next_ids.tolist()]
