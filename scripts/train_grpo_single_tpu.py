#!/usr/bin/env python3
"""Single-Chip Cloud TPU GRPO Trainer for GeoRL-TPU.

Fallback / single-slice GRPO implementation for 1x Cloud TPU v6e-1 (32 GB HBM)
when a second TPU slice is unavailable for VeRL's disaggregated Trainer+Rollout
architecture (`colocate: False`).

Uses the exact same:
  - Parquet prompt datasets (`data/train.parquet`, `data/val.parquet`)
  - Four-tier deterministic geospatial reward engine (`src/reward_geo.py`)
  - Critic-free GRPO group-relative advantage + low-variance KL penalty
  - Standard HuggingFace checkpoint output (directly evaluable by `scripts/eval_before_after.py`)

Example (fast 2-step smoke test on georl-trainer v6e-1):
  python scripts/train_grpo_single_tpu.py \
      --model Qwen/Qwen3-1.7B \
      --epochs 1 --max-steps 2 \
      --prompts-per-step 2 --group-size 4 \
      --max-new-tokens 768 \
      --val-samples 4 \
      --out-dir results/checkpoints/qwen3_1_7b_smoke
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.reward_geo import compute_score_detailed  # noqa: E402


def get_device() -> torch.device:
    try:
        import torch_tpu  # noqa: F401

        dev = torch.device("tpu")
        _ = torch.zeros(1, device=dev)
        return dev
    except Exception:
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")


def format_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    enable_thinking: bool = True,
) -> tuple[str, bool]:
    """Render chat template and return (prompt_text, prompt_ends_with_think_open)."""
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    sig = inspect.signature(tokenizer.apply_chat_template)
    if "enable_thinking" in sig.parameters:
        kwargs["enable_thinking"] = enable_thinking
    prompt_text = tokenizer.apply_chat_template(list(messages), **kwargs)
    ends_with_think = prompt_text.rstrip().endswith("<think>")
    return prompt_text, ends_with_think


def normalize_completion(completion: str, prompt_ends_with_think: bool) -> str:
    """Restore opening <think> tag if the chat template placed it at the end of the prompt."""
    if prompt_ends_with_think and not completion.lstrip().startswith("<think>"):
        return "<think>\n" + completion
    return completion


def score_completion(row: pd.Series, completion: str) -> dict[str, Any]:
    return compute_score_detailed(
        data_source=row["data_source"],
        solution_str=completion,
        ground_truth=row["reward_model"]["ground_truth"],
        extra_info=row["extra_info"],
    )


def safe_generate(
    model: AutoModelForCausalLM,
    enc: dict[str, torch.Tensor],
    use_static_cache: bool,
    **gen_kwargs: Any,
) -> torch.Tensor:
    """Run model.generate with KV cache enabled (and static cache on TPU to avoid per-token XLA recompiles)."""
    prev_use_cache = model.config.use_cache
    model.config.use_cache = True
    try:
        if use_static_cache:
            try:
                return model.generate(**enc, use_cache=True, cache_implementation="static", **gen_kwargs)
            except Exception as exc:
                print(
                    f"[GeoRL-TPU] Static cache unavailable ({type(exc).__name__}: {exc}); "
                    "falling back to default KV cache.",
                    flush=True,
                )
        return model.generate(**enc, use_cache=True, **gen_kwargs)
    finally:
        model.config.use_cache = prev_use_cache


def compute_completion_logprobs(
    model: AutoModelForCausalLM,
    full_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Return per-token log-probabilities for the completion span [prompt_len:]."""
    outputs = model(input_ids=full_ids, use_cache=False)
    logits = outputs.logits[:, prompt_len - 1 : -1, :]  # [1, comp_len, vocab]
    target_ids = full_ids[:, prompt_len:]  # [1, comp_len]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_log_probs = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    return token_log_probs.squeeze(0)  # [comp_len]


@torch.no_grad()
def evaluate_val(
    model: AutoModelForCausalLM,
    tokenizer: Any,
    val_df: pd.DataFrame,
    device: torch.device,
    max_new_tokens: int,
    enable_thinking: bool,
    use_static_cache: bool,
    max_samples: int | None = None,
    print_sample: bool = True,
) -> dict[str, Any]:
    model.eval()
    subset = val_df.iloc[:max_samples] if max_samples and max_samples > 0 else val_df
    total = len(subset)
    details_list: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for i, (_, row) in enumerate(subset.iterrows(), start=1):
        pt0 = time.perf_counter()
        prompt_text, ends_with_think = format_prompt(
            tokenizer, row["prompt"], enable_thinking=enable_thinking
        )
        enc = tokenizer(prompt_text, return_tensors="pt").to(device)
        out = safe_generate(
            model,
            enc,
            use_static_cache=use_static_cache,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        gen_ids = out[0, enc["input_ids"].shape[1] :]
        raw_comp = tokenizer.decode(gen_ids, skip_special_tokens=True)
        comp = normalize_completion(raw_comp, ends_with_think)
        det = score_completion(row, comp)
        details_list.append(det)

        task_id = row["extra_info"].get("task_id", f"val_{i}")
        print(
            f"  [VAL {i}/{total}] task={task_id} score={det['total_score']:.2f} "
            f"(fmt={det['format_score']:.1f}, syn={det['syntax_api_score']:.1f}, "
            f"exe={det['execution_score']:.1f}, cor={det['correctness_score']:.1f}) "
            f"toks={int(gen_ids.numel())} ({time.perf_counter() - pt0:.1f}s)",
            flush=True,
        )
        if print_sample and i == 1:
            preview = comp[:600].replace("\n", "\\n")
            print(f"  [SAMPLE COMPLETION] ends_with_think={ends_with_think} | errors={det['errors']}", flush=True)
            print(f"  [SAMPLE TEXT] {preview}", flush=True)

    n = max(1, len(details_list))
    return {
        "val_count": len(details_list),
        "val_pass_at_1": round(sum(1 for d in details_list if d["total_score"] == 1.0) / n, 4),
        "val_mean_reward": round(sum(d["total_score"] for d in details_list) / n, 4),
        "val_format": round(sum(d["format_score"] for d in details_list) / n, 4),
        "val_syntax_api": round(sum(d["syntax_api_score"] for d in details_list) / n, 4),
        "val_execution": round(sum(d["execution_score"] for d in details_list) / n, 4),
        "val_correctness": round(sum(d["correctness_score"] for d in details_list) / n, 4),
        "val_elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-chip TPU GRPO trainer for GeoRL-TPU")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--train-file", type=Path, default=REPO_ROOT / "data/train.parquet")
    parser.add_argument("--val-file", type=Path, default=REPO_ROOT / "data/val.parquet")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results/checkpoints/qwen3_1_7b_grpo_single_tpu",
    )
    parser.add_argument(
        "--metrics-file",
        type=Path,
        default=REPO_ROOT / "results/grpo_single_tpu_metrics.jsonl",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=0, help="If >0, stop after this many optimizer steps")
    parser.add_argument("--prompts-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--kl-coef", type=float, default=0.01, help="0.0 disables frozen ref model to save HBM")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=1, help="Evaluate val set every N epochs")
    parser.add_argument("--val-samples", type=int, default=0, help="If >0, limit val evaluation to N samples")
    parser.add_argument("--skip-initial-val", action="store_true", help="Skip step-0 validation for fast smoke runs")
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pass enable_thinking to Qwen3 chat template (use --no-enable-thinking to disable)",
    )
    parser.add_argument(
        "--static-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use cache_implementation='static' during generation to avoid per-token XLA recompiles",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Deterministic offline geospatial sandbox env
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["PROJ_NETWORK"] = "OFF"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = get_device()
    use_static_cache = bool(args.static_cache and device.type in ("tpu", "cuda"))
    print(
        f"[GeoRL-TPU] Device: {device} | Model: {args.model} | "
        f"enable_thinking={args.enable_thinking} | static_cache={use_static_cache} | "
        f"max_new_tokens={args.max_new_tokens}",
        flush=True,
    )

    train_df = pd.read_parquet(args.train_file)
    val_df = pd.read_parquet(args.val_file)
    print(f"[GeoRL-TPU] Loaded {len(train_df)} train / {len(val_df)} val tasks", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    dtype = torch.bfloat16 if device.type in ("tpu", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    ref_model = None
    if args.kl_coef > 0.0:
        print(f"[GeoRL-TPU] Loading frozen reference model (kl_coef={args.kl_coef})...", flush=True)
        ref_model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.metrics_file.parent.mkdir(parents=True, exist_ok=True)

    def log_metric(record: dict[str, Any]) -> None:
        with args.metrics_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    best_val_reward = -1.0
    if not args.skip_initial_val:
        print(
            f"[GeoRL-TPU] Running baseline validation (step 0, samples={args.val_samples or len(val_df)})...",
            flush=True,
        )
        val0 = evaluate_val(
            model,
            tokenizer,
            val_df,
            device,
            max_new_tokens=args.max_new_tokens,
            enable_thinking=args.enable_thinking,
            use_static_cache=use_static_cache,
            max_samples=args.val_samples or None,
            print_sample=True,
        )
        val0.update({"phase": "val", "epoch": 0, "step": 0})
        print(f"[VAL step=0] {json.dumps(val0)}", flush=True)
        log_metric(val0)
        best_val_reward = val0["val_mean_reward"]

    global_step = 0
    indices = list(range(len(train_df)))
    printed_train_sample = False

    for epoch in range(1, args.epochs + 1):
        random.shuffle(indices)
        for batch_start in range(0, len(indices), args.prompts_per_step):
            batch_idx = indices[batch_start : batch_start + args.prompts_per_step]
            step_t0 = time.perf_counter()

            # 1. Rollout phase: generate G completions per prompt
            model.eval()
            rollout_groups: list[dict[str, Any]] = []
            all_rewards: list[float] = []
            all_details: list[dict[str, Any]] = []

            for p_i, idx in enumerate(batch_idx, start=1):
                pt0 = time.perf_counter()
                row = train_df.iloc[idx]
                prompt_text, ends_with_think = format_prompt(
                    tokenizer, row["prompt"], enable_thinking=args.enable_thinking
                )
                enc = tokenizer(prompt_text, return_tensors="pt").to(device)
                prompt_len = enc["input_ids"].shape[1]

                with torch.no_grad():
                    gen_out = safe_generate(
                        model,
                        enc,
                        use_static_cache=use_static_cache,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        num_return_sequences=args.group_size,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )

                completions: list[str] = []
                seq_tensors: list[torch.Tensor] = []
                for g in range(args.group_size):
                    seq = gen_out[g]
                    comp_ids = seq[prompt_len:]
                    eos_positions = (comp_ids == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                    if len(eos_positions) > 0:
                        end_pos = int(eos_positions[0].item()) + 1
                        comp_ids = comp_ids[:end_pos]
                    if comp_ids.numel() == 0:
                        continue
                    full_seq = torch.cat([enc["input_ids"][0], comp_ids], dim=0).unsqueeze(0)
                    seq_tensors.append(full_seq)
                    raw_comp = tokenizer.decode(comp_ids, skip_special_tokens=True)
                    completions.append(normalize_completion(raw_comp, ends_with_think))

                if len(completions) < 2:
                    continue

                # 2. Reward scoring in parallel CPU sandboxes
                with ThreadPoolExecutor(max_workers=min(4, len(completions))) as pool:
                    details = list(pool.map(lambda c: score_completion(row, c), completions))

                rewards = [float(d["total_score"]) for d in details]
                all_rewards.extend(rewards)
                all_details.extend(details)

                task_id = row["extra_info"].get("task_id", f"train_{idx}")
                print(
                    f"  [ROLLOUT e={epoch} s={global_step + 1} p={p_i}/{len(batch_idx)}] "
                    f"task={task_id} rewards={[round(r, 2) for r in rewards]} "
                    f"({time.perf_counter() - pt0:.1f}s)",
                    flush=True,
                )
                if not printed_train_sample:
                    printed_train_sample = True
                    preview = completions[0][:600].replace("\n", "\\n")
                    print(
                        f"  [TRAIN SAMPLE] ends_with_think={ends_with_think} | "
                        f"score={details[0]['total_score']:.2f} | errors={details[0]['errors']}",
                        flush=True,
                    )
                    print(f"  [TRAIN SAMPLE TEXT] {preview}", flush=True)

                mean_r = float(np.mean(rewards))
                std_r = float(np.std(rewards))
                if std_r < 1e-6:
                    continue

                advantages = [(r - mean_r) / (std_r + 1e-8) for r in rewards]
                rollout_groups.append(
                    {
                        "prompt_len": prompt_len,
                        "seqs": seq_tensors,
                        "advantages": advantages,
                    }
                )

            # 3. GRPO policy update phase (micro-batch = 1 sequence with grad accumulation)
            total_seqs = sum(len(g["seqs"]) for g in rollout_groups)
            step_loss_val = 0.0
            step_kl_val = 0.0

            if total_seqs > 0:
                model.train()
                model.config.use_cache = False
                optimizer.zero_grad(set_to_none=True)

                for grp in rollout_groups:
                    prompt_len = grp["prompt_len"]
                    for full_seq, adv in zip(grp["seqs"], grp["advantages"]):
                        logp = compute_completion_logprobs(model, full_seq, prompt_len)
                        pg_loss = -(adv * logp.mean())

                        kl_term = torch.tensor(0.0, device=device)
                        if ref_model is not None:
                            with torch.no_grad():
                                ref_logp = compute_completion_logprobs(ref_model, full_seq, prompt_len)
                            log_ratio = ref_logp - logp
                            kl_per_tok = torch.exp(log_ratio.clamp(-10.0, 10.0)) - log_ratio - 1.0
                            kl_term = kl_per_tok.mean()

                        loss = (pg_loss + args.kl_coef * kl_term) / total_seqs
                        loss.backward()
                        step_loss_val += float(loss.detach().item())
                        step_kl_val += float(kl_term.detach().item()) / total_seqs

                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            global_step += 1
            n_det = max(1, len(all_details))
            step_rec = {
                "phase": "train",
                "epoch": epoch,
                "step": global_step,
                "mean_reward": round(float(np.mean(all_rewards)) if all_rewards else 0.0, 4),
                "pass_rate": round(sum(1 for r in all_rewards if r == 1.0) / max(1, len(all_rewards)), 4),
                "format": round(sum(d["format_score"] for d in all_details) / n_det, 4),
                "syntax_api": round(sum(d["syntax_api_score"] for d in all_details) / n_det, 4),
                "execution": round(sum(d["execution_score"] for d in all_details) / n_det, 4),
                "correctness": round(sum(d["correctness_score"] for d in all_details) / n_det, 4),
                "active_groups": len(rollout_groups),
                "loss": round(step_loss_val, 5) if math.isfinite(step_loss_val) else None,
                "kl": round(step_kl_val, 5) if math.isfinite(step_kl_val) else None,
                "elapsed_s": round(time.perf_counter() - step_t0, 1),
            }
            print(f"[TRAIN e={epoch} s={global_step}] {json.dumps(step_rec)}", flush=True)
            log_metric(step_rec)

            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        if epoch % args.eval_every == 0 or (args.max_steps > 0 and global_step >= args.max_steps):
            val_m = evaluate_val(
                model,
                tokenizer,
                val_df,
                device,
                max_new_tokens=args.max_new_tokens,
                enable_thinking=args.enable_thinking,
                use_static_cache=use_static_cache,
                max_samples=args.val_samples or None,
                print_sample=False,
            )
            val_m.update({"phase": "val", "epoch": epoch, "step": global_step})
            print(f"[VAL e={epoch} s={global_step}] {json.dumps(val_m)}", flush=True)
            log_metric(val_m)

            if val_m["val_mean_reward"] >= best_val_reward:
                best_val_reward = val_m["val_mean_reward"]
                best_dir = args.out_dir / "best"
                best_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(best_dir)
                tokenizer.save_pretrained(best_dir)
                print(
                    f"[GeoRL-TPU] Saved new best checkpoint ({best_val_reward:.4f}) to {best_dir}",
                    flush=True,
                )

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    final_dir = args.out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"[GeoRL-TPU] Training complete! Final checkpoint saved to {final_dir}", flush=True)


if __name__ == "__main__":
    main()
