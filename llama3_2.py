"""Teaching-oriented experiment entrypoint.

The implementation is split into smaller modules:

- Model definition: models/llama3_2_model.py
- Scheduler worker loop + sampling: runner/loop.py, runner/sampling.py

This file keeps the CLI + benchmark helpers together, and re-exports the most
commonly imported symbols for backward compatibility.
"""

from __future__ import annotations

from models.llama3_2_model import LLAMA32_CONFIG, Llama3Model
from runner.loop import run_scheduler_loop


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
    
    from runner.runner import ModelRunner
    from utils.load_llama_weights import load_weights_into_llama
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