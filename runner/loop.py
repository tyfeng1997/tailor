from __future__ import annotations

import torch

from .sampling import sample_next_tokens_from_batch_logits


def run_scheduler_loop(
    bm,
    scheduler,
    model,
    meta_builder,
    tokenizer,
    prefix_cache=None,
    num_decode_steps: int | None = None,
    temperature: float = 0.0,
    top_k=None,
    top_p=None,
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
    logger=None,
):
    """A continuous scheduler worker loop.

    This loop is the "engine" used by the experiments:

    - It repeatedly admits requests (KV-capacity bounded), runs prompt prefill,
      then runs 1-token decode steps with continue-batching.

    Notes:
    - num_decode_steps is kept for compatibility but is not used for stopping.
      Use max_outer_iters to bound the work per call.
    """

    eos_id = getattr(tokenizer, "eos_token_id", None)

    if logger is None:
        try:
            from utils.logger import init_logger

            logger = init_logger("experiments.llama3_2", suffix="sched")
        except Exception:
            logger = None

    finished_logged = 0

    outer = 0
    while True:
        if max_outer_iters is not None and outer >= int(max_outer_iters):
            break
        outer += 1

        # (0) Admission stage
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

        if not scheduler.has_work():
            break

        # (1) Prefill stage
        prefill_batch = scheduler.pop_prefill_batch(prefill_batch_size)
        if prefill_batch:
            runnable = []
            for s in prefill_batch:
                if (s.seq_len - s.cached_len) <= 0:
                    s.mark_prefill_done()
                    if s.reserved_decode <= 0:
                        scheduler.mark_finished(s)
                    else:
                        if s.pending_token is None:
                            s.pending_token = int(s.token_ids[-1])
                        scheduler.decode_ready.append(s)
                else:
                    runnable.append(s)

            if runnable:
                meta = meta_builder.build(runnable, mode="prefill")
                x = model.tok_emb(meta.input_ids_flat)
                with torch.no_grad():
                    logits_last = model.forward_last_logits(x, meta)

                next_tokens = sample_next_tokens_from_batch_logits(
                    logits_last,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )

                for s, tid in zip(runnable, next_tokens):
                    scheduler.mark_prefill_done(s)
                    if s.reserved_decode > 0:
                        s.pending_token = int(tid)
                    if prefix_cache is not None:
                        prompt_tokens = s.token_ids[: s.prompt_len]
                        prompt_blocks = s.block_ids[: s.prompt_len]
                        prefix_cache.insert(prompt_tokens, prompt_blocks)

            scheduler.release_finished()
            continue

        # (2) Decode stage
        decode_batch = scheduler.pop_decode_batch(decode_batch_size)
        if not decode_batch:
            scheduler.release_finished()
            continue

        runnable = []
        for s in decode_batch:
            if s.seq_len >= s.max_len or s.reserved_decode <= 0:
                scheduler.mark_finished(s)
                continue

            if s.pending_token is None:
                s.pending_token = int(s.token_ids[-1])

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
            logits_last = model.forward_last_logits(x, meta)

        next_tokens = sample_next_tokens_from_batch_logits(
            logits_last,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

        for s, next_id in zip(runnable, next_tokens):
            s.mark_last_token_cached()

            is_full = (s.seq_len >= s.max_len) or (s.reserved_decode <= 0)
            is_eos = (stop_on_eos and eos_id is not None and int(next_id) == int(eos_id))

            if is_full or is_eos:
                if is_eos and s.reserved_decode > 0:
                    scheduler.reserved_total -= int(s.reserved_decode)
                    s.reserved_decode = 0
                scheduler.mark_finished(s)
            else:
                s.pending_token = int(next_id)
                scheduler.decode_ready.append(s)

        scheduler.release_finished()
