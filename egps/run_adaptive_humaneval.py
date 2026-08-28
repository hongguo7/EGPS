"""
vLLM version of the Adaptive Block-Size Power Sampling inference script for the
HumanEval dataset
(paper reproduction: "Uncertainty-Driven Adaptive Sampling for Resource-Efficient
 Language Model Inference", Algorithm 1)

A comparison script parallel to run_egps_humaneval.py (our method).
Dataset loading and prompt formatting (including the instruct-style branch for
phi) are identical to 3_1_2; HumanEval is not graded online — use the official
evalplus / human-eval tools to evaluate the output CSV offline.

Paper defaults (§5.4): B_min=48, B_max=384, θ=1.8, N_MCMC=10, α=4.0, τ=1/α=0.25
For Phi-3.5, adding --max_model_len 16384 is recommended (matching the 3_1_2_Phi
variant, to keep the KV cache from exhausting GPU memory).
"""

import os
import json
import random
import re
import argparse
import time
from tqdm import tqdm

import pandas as pd
import numpy as np
import torch
import sys

# Path handling
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from adaptive_sampler import MHLLM_AdaptiveBlock
from mh_vllm import SamplingParams


def format_prompt_humaneval(data, model, tokenizer):
    """Format the HumanEval prompt (same as run_egps_humaneval)"""
    prompt = data["prompt"]

    if model in ("phi", "phi_grpo"):
        signature = re.search(
            rf"def\s+({data['entry_point']}.*?):\s*\n", data["prompt"]
        ).group(1)
        description = "\n".join(
            [
                line.strip()
                for line in re.search(
                    rf"(?:\"\"\"|''')(.*?)(?:\"\"\"|''')", data["prompt"], re.DOTALL
                )
                .group(1)
                .split("\n")
            ]
        )
        input_text = (
            f"Write a Python function `{signature}` to solve the following problem:\n"
            f"{description}\n"
            f"{data['prompt']}"
        )
    else:
        input_text = prompt

    # Apply formatting for models that need a chat template
    if model in ("qwen_math_grpo", "phi_grpo", "phi", "tulu"):
        answer_context = [{"role": "user", "content": input_text}]
        input_text = tokenizer.apply_chat_template(
            answer_context, tokenize=False, add_generation_prompt=True
        )

    return input_text


MODEL_MAP = {
    "qwen": "Qwen/Qwen2.5-7B",
    "qwen_math": "Qwen/Qwen2.5-Math-7B",
    "qwen_math_grpo": "stellalisy/rethink_rlvr_reproduce-ground_truth-qwen2.5_math_7b-lr5e-7-kl0.00-step150",
    "phi": "microsoft/Phi-3.5-mini-instruct",
    "phi_grpo": "microsoft/Phi-3.5-mini-instruct",
    "tulu": "allenai/Llama-3.1-Tulu-3-8B-DPO",
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Adaptive Block-Size Power Sampling - HumanEval (paper reproduction)"
    )

    # Basic arguments
    parser.add_argument("--save_str", type=str, default="results/adaptive/humaneval/")
    parser.add_argument("--model", type=str, default="qwen",
                        choices=list(MODEL_MAP.keys()))
    parser.add_argument("--temperature", type=float, default=0.25,
                        help="Proposal temperature τ (paper: 1/α = 0.25)")
    parser.add_argument("--alpha", type=float, default=4.0,
                        help="Power distribution parameter α")
    parser.add_argument("--coupled_temperature", action="store_true", default=False,
                        help="Force τ = 1/α (paper's setting; overrides --temperature)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=3072)
    parser.add_argument("--max_model_len", type=int, default=None,
                        help="vLLM max_model_len (16384 recommended for phi, matching 3_1_2_Phi)")
    parser.add_argument("--start", type=int, default=0,
                        help="First problem index (inclusive)")
    parser.add_argument("--end", type=int, default=None,
                        help="Last problem index (exclusive; default: all)")

    # ── Core hyperparameters of the paper (§5.4) ──
    parser.add_argument("--b_min", type=int, default=48,
                        help="B_min: fine-grained block size (paper: 48)")
    parser.add_argument("--b_max", type=int, default=384,
                        help="B_max: coarse block size / lookahead window (paper: 384)")
    parser.add_argument("--uncertainty_threshold", "--theta", type=float, default=1.8,
                        dest="uncertainty_threshold",
                        help="θ: entropy threshold in nats (paper: 1.8)")
    parser.add_argument("--aggregation", type=str, default="max",
                        choices=["max", "mean", "p95"],
                        help="Eq.7 uncertainty aggregation (paper default: max)")
    parser.add_argument("--mcmc_steps", type=int, default=10,
                        help="N_MCMC per block (paper: fixed 10)")

    # ── Implementation-convention options ──
    parser.add_argument("--resample_scope", type=str, default="global",
                        choices=["global", "block"],
                        help="MH resample index range: global=[0,t+B_k] (paper) "
                             "or block=current block only (ablation)")
    parser.add_argument("--entropy_source", type=str, default="base",
                        choices=["base", "proposal"],
                        help="Entropy from base (τ=1, paper) or proposal (τ-scaled)")
    parser.add_argument("--tail_correction", action="store_true", default=False,
                        help="Tail-correct truncated top-k entropy")
    parser.add_argument("--num_logprobs", type=int, default=20,
                        help="Top-k logprobs per position for entropy estimation")
    parser.add_argument("--uncertainty_source", type=str, default="lookahead",
                        choices=["lookahead", "draft"],
                        help="U_t source: lookahead=per-stage speculation "
                             "(default) / draft=entropy map of a pre-generated "
                             "full draft (an alternative reading of the paper)")

    args = parser.parse_args()

    if args.coupled_temperature:
        args.temperature = 1.0 / args.alpha

    # Set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model_str = MODEL_MAP[args.model]

    save_str = os.path.join(args.save_str, args.model)
    os.makedirs(save_str, exist_ok=True)

    # Print configuration
    print("=" * 80)
    print("EXPERIMENT CONFIGURATION (Adaptive Block-Size Power Sampling) - HumanEval")
    print("=" * 80)
    print(f"Dataset: HumanEval (164 problems)")
    print(f"Model: {args.model} ({model_str})")
    print(f"Alpha: {args.alpha}")
    print(f"Temperature: {args.temperature}"
          + (" (coupled τ=1/α)" if args.coupled_temperature else ""))
    print(f"\nAdaptive Block-Size (paper Algorithm 1):")
    print(f"  ├─ B_min / B_max: {args.b_min} / {args.b_max}")
    print(f"  ├─ θ (uncertainty threshold): {args.uncertainty_threshold}")
    print(f"  ├─ Aggregation (Eq.7): {args.aggregation}")
    print(f"  ├─ N_MCMC per block: {args.mcmc_steps}")
    print(f"  ├─ Resample scope: {args.resample_scope}")
    print(f"  └─ Entropy source: {args.entropy_source}"
          + (" + tail_correction" if args.tail_correction else "")
          + f" (top-{args.num_logprobs})")
    if args.max_model_len:
        print(f"max_model_len: {args.max_model_len}")
    print(f"Seed: {args.seed}")
    print("=" * 80)

    # ===== Load the HumanEval dataset =====
    json_file = "data/HumanEval.jsonl"
    with open(json_file, "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]
    print(f"\n✓ HumanEval Dataset loaded: {len(dataset)} problems")

    # Initialize model
    print(f"\nLoading model: {model_str}")
    vllm_kwargs = {}
    if args.max_model_len:
        vllm_kwargs["max_model_len"] = args.max_model_len
    sampler = MHLLM_AdaptiveBlock(model=model_str, trust_remote_code=True, **vllm_kwargs)
    print("✓ Model loaded successfully\n")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # MCMC sampling parameters
    sampling_params_mcmc = SamplingParams(
        temperature=args.temperature,
        alpha=args.alpha,
        max_tokens=args.max_new_tokens,
    )

    # Process problems
    results = []
    token_stats_rows = []
    start = args.start
    end = args.end if args.end is not None else len(dataset)

    # ── Build the output paths up front (supports incremental per-problem
    #    writes, so a killed job does not lose finished results) ──
    tc_tag = "_tc" if args.tail_correction else ""
    us_tag = "" if args.uncertainty_source == "lookahead" else "_draft"
    es_tag = "" if args.entropy_source == "base" else f"_{args.entropy_source}"
    scope_tag = "" if args.resample_scope == "global" else f"_{args.resample_scope}"
    range_tag = "" if (start == 0 and end == len(dataset)) else f"_r{start}-{end}"

    filename = (
        f"{args.model}_he_adaptive_mh_"
        f"steps{args.mcmc_steps}_temp{args.temperature}_alpha{args.alpha}_"
        f"bmin{args.b_min}_bmax{args.b_max}_theta{args.uncertainty_threshold}_"
        f"{args.aggregation}{scope_tag}{es_tag}{tc_tag}{us_tag}{range_tag}_"
        f"seed{args.seed}.csv"
    )
    output_dir = os.path.join(save_str, "outputs")
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, filename)
    token_stats_dir = os.path.join(save_str, "token_stats")
    os.makedirs(token_stats_dir, exist_ok=True)
    token_stats_file = os.path.join(token_stats_dir, filename)

    print(f"Processing problems {start} to {end}")
    print("=" * 80)

    for problem_idx, data in enumerate(tqdm(dataset[start:end], desc="Adaptive Block MCMC on HumanEval")):
        prompt = data["prompt"]
        task_id = data["task_id"]

        print(f"\nProblem {start + problem_idx}: {task_id}")
        print(f"Q: {prompt[:100]}...")

        input_text = format_prompt_humaneval(data, args.model, sampler.tokenizer)

        try:
            mcmc_start_time = time.time()

            mcmc_result = sampler.adaptive_sample(
                input_text,
                sampling_params=sampling_params_mcmc,
                b_min=args.b_min,
                b_max=args.b_max,
                uncertainty_threshold=args.uncertainty_threshold,
                aggregation=args.aggregation,
                max_new_tokens=args.max_new_tokens,
                num_mcmc_steps=args.mcmc_steps,
                resample_scope=args.resample_scope,
                entropy_source=args.entropy_source,
                entropy_tail_correction=args.tail_correction,
                num_logprobs=args.num_logprobs,
                uncertainty_source=args.uncertainty_source,
                use_tqdm=False,
                return_metadata=True,
            )

            mcmc_elapsed = time.time() - mcmc_start_time

            mcmc_completion = mcmc_result['text']
            mcmc_output_tokens = mcmc_result['output_tokens']
            mcmc_generated_tokens = mcmc_result['generated_tokens']

            print(f"  Sampling done, length: {len(mcmc_completion)} characters")
            print(f"  Output tokens: {mcmc_output_tokens}")
            print(f"  Total generated tokens: {mcmc_generated_tokens}")
            print(f"  fine/coarse blocks: {mcmc_result['fine_blocks']}/{mcmc_result['coarse_blocks']}")
            print(f"  MCMC elapsed time: {mcmc_elapsed:.2f} s")

            token_stats_rows.append({
                "problem_id": f"{task_id}_seed{args.seed}",
                "output_tokens": mcmc_output_tokens,
                "generated_tokens": mcmc_generated_tokens,
                "mcmc_time_seconds": round(mcmc_elapsed, 3),
            })

            # Save result
            result = {
                "question": prompt,
                "id": task_id,
                "mcmc_completion": mcmc_completion,
                "sampling_mode": "adaptive_block_mh",
                "b_min": args.b_min,
                "b_max": args.b_max,
                "uncertainty_threshold": args.uncertainty_threshold,
                "aggregation": args.aggregation,
                "resample_scope": args.resample_scope,
                "entropy_source": args.entropy_source,
                "total_blocks": mcmc_result['total_blocks'],
                "fine_blocks": mcmc_result['fine_blocks'],
                "coarse_blocks": mcmc_result['coarse_blocks'],
                "avg_block_size": round(mcmc_result['avg_block_size'], 1),
                "acceptance_ratio": round(mcmc_result['acceptance_ratio'], 4),
                "lookahead_discarded_tokens": mcmc_result['lookahead_discarded_tokens'],
                "mcmc_output_tokens": mcmc_output_tokens,
                "mcmc_generated_tokens": mcmc_generated_tokens,
                "mcmc_time_seconds": round(mcmc_elapsed, 3),
            }
            results.append(result)

        except Exception as e:
            print(f"\n❌ ERROR processing problem {task_id}")
            print(f"Error message: {e}")
            import traceback
            traceback.print_exc()

            token_stats_rows.append({
                "problem_id": f"{task_id}_seed{args.seed}",
                "output_tokens": 0,
                "generated_tokens": 0,
                "mcmc_time_seconds": 0.0,
            })

            results.append({
                "question": prompt,
                "id": task_id,
                "mcmc_completion": f"ERROR: {e}",
                "sampling_mode": "adaptive_block_mh",
                "b_min": args.b_min,
                "b_max": args.b_max,
                "uncertainty_threshold": args.uncertainty_threshold,
                "aggregation": args.aggregation,
                "resample_scope": args.resample_scope,
                "entropy_source": args.entropy_source,
                "total_blocks": 0,
                "fine_blocks": 0,
                "coarse_blocks": 0,
                "avg_block_size": 0.0,
                "acceptance_ratio": 0.0,
                "lookahead_discarded_tokens": 0,
                "mcmc_output_tokens": 0,
                "mcmc_generated_tokens": 0,
                "mcmc_time_seconds": 0.0,
            })

        # 🆕 Write to disk right after each problem (finished results are kept
        # even if the job is killed)
        pd.DataFrame(results).to_csv(output_file, index=False)
        pd.DataFrame(token_stats_rows).to_csv(token_stats_file, index=False)

    # ===== Save results =====
    print("\n" + "=" * 80)
    print("Saving results...")

    df = pd.DataFrame(results)
    df.to_csv(output_file, index=False)
    print(f"✓ Results saved to: {output_file}")

    # ===== Token statistics =====
    total_output = sum(r["output_tokens"] for r in token_stats_rows)
    total_generated = sum(r["generated_tokens"] for r in token_stats_rows)
    total_time = sum(r["mcmc_time_seconds"] for r in token_stats_rows)

    token_stats_rows.append({
        "problem_id": "TOTAL",
        "output_tokens": total_output,
        "generated_tokens": total_generated,
        "mcmc_time_seconds": round(total_time, 3),
    })

    token_stats_df = pd.DataFrame(token_stats_rows)
    token_stats_file = os.path.join(token_stats_dir, filename)
    token_stats_df.to_csv(token_stats_file, index=False)
    print(f"✓ Token statistics saved to: {token_stats_file}")

    # Print the token statistics summary
    print(f"\nToken statistics summary:")
    print(f"  Total output tokens:    {total_output}")
    print(f"  Total generated tokens: {total_generated}")
    if total_output > 0:
        print(f"  Generated/output ratio: {total_generated / total_output:.2f}x")
    n_valid = sum(1 for r in token_stats_rows[:-1] if r["mcmc_time_seconds"] > 0)
    print(f"  Total MCMC time:        {total_time:.2f} s")
    if n_valid > 0:
        print(f"  Average MCMC time:      {total_time / n_valid:.2f} s/problem")
    if torch.cuda.is_available():
        peak_alloc = torch.cuda.max_memory_allocated() / 1024 ** 3
        peak_reserved = torch.cuda.max_memory_reserved() / 1024 ** 3
        print(f"\nPeak GPU memory:")
        print(f"  peak_allocated: {peak_alloc:.2f} GB")
        print(f"  peak_reserved:  {peak_reserved:.2f} GB")

    # Block statistics summary
    ok_results = [r for r in results if r["total_blocks"] > 0]
    if ok_results:
        total_fine = sum(r["fine_blocks"] for r in ok_results)
        total_coarse = sum(r["coarse_blocks"] for r in ok_results)
        total_blocks = total_fine + total_coarse
        print(f"\nBlock statistics summary:")
        print(f"  Total blocks: {total_blocks}")
        if total_blocks > 0:
            print(f"  🔬 fine (B={args.b_min}):   {total_fine} ({total_fine / total_blocks * 100:.1f}%)")
            print(f"  🚄 coarse (B={args.b_max}): {total_coarse} ({total_coarse / total_blocks * 100:.1f}%)")
        avg_bs = np.mean([r["avg_block_size"] for r in ok_results])
        print(f"  Average commit block size: {avg_bs:.1f}")

    # ===== Summary (HumanEval requires code-execution based evaluation) =====
    mode_label = (f"ADAPTIVE[{args.b_min},{args.b_max}]"
                  f"+θ{args.uncertainty_threshold}({args.aggregation})"
                  f"+{args.resample_scope.upper()}")

    print("\n" + "=" * 80)
    print("SUMMARY - HumanEval")
    print("=" * 80)
    print(f"  Mode: {mode_label}")
    print(f"  Total problems: {len(results)}")
    n_errors = sum(1 for r in results if str(r["mcmc_completion"]).startswith("ERROR:"))
    if n_errors > 0:
        print(f"  Errors: {n_errors}")
    print(f"  Successfully generated: {len(results) - n_errors}")
    print()
    print("  Note: pass@k evaluation for HumanEval requires executing the code,")
    print("  so please grade the outputs with the official evalplus or human-eval tools.")
    print("=" * 80)

    # Cleanup
    print("\nCleaning up resources...")
    try:
        if hasattr(sampler, 'llm') and hasattr(sampler.llm, 'llm_engine'):
            del sampler.llm.llm_engine
        del sampler
        print("✓ Resources cleaned up")
    except Exception as e:
        print(f"Warning during cleanup (can be ignored): {e}")

    print("\n✓ Complete!\n")
