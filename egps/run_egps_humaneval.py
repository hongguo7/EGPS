"""
vLLM-based dynamic MH/MTM sampling inference script for the HumanEval dataset (pure MCMC, no baseline)
Supports Lookback + entropy-based dynamic triggering
🆕 Supports coupled temperature (τ = 1/α)
🆕 Supports entropy-guided resampling (tightened range + forward-entropy weighted sampling)
The baseline is produced separately by run_baseline.py; its results are shared.
Added: token generation statistics (output tokens vs. tokens actually generated)
Added: MCMC sampling time statistics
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

# Path setup
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from egps_sampler import EGPSSampler
from mh_vllm import SamplingParams


def format_prompt_humaneval(data, model, tokenizer):
    """Format the HumanEval prompt"""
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

    # Apply the chat template for models that require one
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
        description="Dynamic MH/MTM Sampling (no baseline) - HumanEval - Entropy + SA + Lookback"
    )

    # Basic arguments
    parser.add_argument("--save_str", type=str, default="results/egps/humaneval/")
    parser.add_argument("--model", type=str, default="qwen",
                        choices=list(MODEL_MAP.keys()))
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--alpha", type=float, default=4.0,
                        help="Power distribution parameter α")
    parser.add_argument("--cot", type=bool, default=True)
    parser.add_argument("--seed", type=int, default=0)

    # Sampling algorithm
    parser.add_argument("--sampling_mode", type=str, default="dynamic_mh",
                        choices=["dynamic_mh", "dynamic_mtm"],
                        help="Sampling mode: dynamic_mh or dynamic_mtm")

    # MCMC parameters
    parser.add_argument("--mcmc_steps", type=int, default=10,
                        help="Number of MCMC iterations per refinement block")

    # Entropy-based triggering parameters
    parser.add_argument("--block_size", type=int, default=192,
                        help="Fixed block size for generation")
    parser.add_argument("--entropy_threshold", type=float, default=0.5,
                        help="Entropy threshold for triggering MCMC")

    # MTM-specific parameters
    parser.add_argument("--num_proposals", type=int, default=5,
                        help="Number of proposals per MCMC step (MTM only)")
    parser.add_argument("--selection_strategy", type=str, default="weighted",
                        choices=["weighted", "best", "greedy"],
                        help="MTM proposal selection strategy")

    # Coupled Temperature parameters
    parser.add_argument("--coupled_temperature", action="store_true", default=False,
                        help="Enable coupled temperature: τ_t = 1/α_t (proposal matches target)")

    # Lookback parameters
    parser.add_argument("--lookback_blocks", type=int, default=0,
                        help="Number of blocks to look back (0=local, 9999=global)")

    # Entropy-guided resample parameters
    parser.add_argument("--entropy_guided", action="store_true", default=True,
                        help="Enable entropy-guided resample position selection (default: True)")
    parser.add_argument("--no_entropy_guided", action="store_true", default=False,
                        help="Disable entropy-guided resample")
    parser.add_argument("--entropy_padding", type=int, default=8,
                        help="Padding for entropy-guided resample range (default: 8)")

    parser.add_argument("--max_model_len", type=int, default=None,
                        help="vLLM max_model_len (16384 recommended for Phi-3.5)")

    args = parser.parse_args()

    # Handle the --no_entropy_guided flag
    if args.no_entropy_guided:
        args.entropy_guided = False

    # Set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model_str = MODEL_MAP[args.model]

    save_str = os.path.join(args.save_str, args.model)
    os.makedirs(save_str, exist_ok=True)

    # Lookback description
    if args.lookback_blocks >= 9999:
        lb_desc = "GLOBAL"
    elif args.lookback_blocks == 0:
        lb_desc = "LOCAL (current block only)"
    else:
        lb_desc = f"{args.lookback_blocks} blocks ({args.lookback_blocks * args.block_size} tokens)"

    # Print configuration
    print("=" * 80)
    print("EXPERIMENT CONFIGURATION (pure MCMC, no baseline) - HumanEval")
    print("=" * 80)
    print(f"Dataset: HumanEval (164 problems)")
    print(f"Model: {args.model} ({model_str})")
    print(f"Sampling mode: {args.sampling_mode.upper()}")
    print(f"Alpha (α_max): {args.alpha}")

    if args.coupled_temperature:
        print(f"Temperature: COUPLED (τ = 1/α)")
        print(f"  τ = 1/{args.alpha} = {1.0/args.alpha:.4f}")
    else:
        print(f"Temperature: {args.temperature} (FIXED)")

    print(f"\nEntropy-based Triggering:")
    print(f"  ├─ Block size: {args.block_size}")
    print(f"  ├─ Entropy threshold: {args.entropy_threshold}")
    print(f"  ├─ MCMC steps per block: {args.mcmc_steps}")
    print(f"  ├─ Entropy-guided resample: {args.entropy_guided}")
    if args.entropy_guided:
        print(f"  │   └─ Padding: {args.entropy_padding}")
    print(f"  └─ Resample Range: {lb_desc}")

    if args.sampling_mode == "dynamic_mtm":
        print(f"\nMTM Configuration:")
        print(f"  ├─ Proposals per step: {args.num_proposals}")
        print(f"  └─ Selection strategy: {args.selection_strategy}")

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
    sampler = EGPSSampler(model=model_str, trust_remote_code=True, **vllm_kwargs)
    print("✓ Model loaded successfully\n")

    # MCMC sampling parameters
    sampling_params_mcmc = SamplingParams(
        temperature=args.temperature,
        alpha=args.alpha,
        max_tokens=3072,
    )

    # Process problems
    results = []
    token_stats_rows = []
    start = 0
    end = len(dataset)
    print(f"Processing problems {start} to {end}")
    print("=" * 80)

    for problem_idx, data in enumerate(tqdm(dataset[start:end], desc="Dynamic MCMC on HumanEval")):
        prompt = data["prompt"]
        task_id = data["task_id"]

        print(f"\nProblem {start + problem_idx}: {task_id}")
        print(f"Q: {prompt[:100]}...")

        input_text = format_prompt_humaneval(data, args.model, sampler.tokenizer)

        try:
            mcmc_start_time = time.time()

            # Dynamic MCMC sampling (use return_metadata=True to obtain statistics)
            if args.sampling_mode == "dynamic_mh":
                mcmc_result = sampler.mh_sample_dynamic(
                    input_text,
                    sampling_params=sampling_params_mcmc,
                    block_size=args.block_size,
                    max_new_tokens=3072,
                    num_mcmc_steps=args.mcmc_steps,
                    entropy_threshold=args.entropy_threshold,
                    use_mtm=False,
                    lookback_blocks=args.lookback_blocks,
                    coupled_temperature=args.coupled_temperature,
                    entropy_guided=args.entropy_guided,
                    entropy_padding=args.entropy_padding,
                    use_tqdm=False,
                    return_metadata=True,
                )

            else:  # dynamic_mtm
                mcmc_result = sampler.mh_sample_dynamic(
                    input_text,
                    sampling_params=sampling_params_mcmc,
                    block_size=args.block_size,
                    max_new_tokens=3072,
                    num_mcmc_steps=args.mcmc_steps,
                    entropy_threshold=args.entropy_threshold,
                    use_mtm=True,
                    num_proposals=args.num_proposals,
                    selection_strategy=args.selection_strategy,
                    lookback_blocks=args.lookback_blocks,
                    coupled_temperature=args.coupled_temperature,
                    entropy_guided=args.entropy_guided,
                    entropy_padding=args.entropy_padding,
                    use_tqdm=False,
                    return_metadata=True,
                )

            mcmc_elapsed = time.time() - mcmc_start_time

            mcmc_completion = mcmc_result['text']
            mcmc_output_tokens = mcmc_result['output_tokens']
            mcmc_generated_tokens = mcmc_result['generated_tokens']

            print(f"  MH sampling complete, length: {len(mcmc_completion)} characters")
            print(f"  Output tokens: {mcmc_output_tokens}")
            print(f"  Total generated tokens: {mcmc_generated_tokens}")
            print(f"  MCMC elapsed time: {mcmc_elapsed:.2f} seconds")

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
                "sampling_mode": args.sampling_mode,
                "lookback_blocks": args.lookback_blocks,
                "coupled_temperature": args.coupled_temperature,
                "entropy_guided": args.entropy_guided,
                "entropy_padding": args.entropy_padding,
                "mcmc_output_tokens": mcmc_output_tokens,
                "mcmc_generated_tokens": mcmc_generated_tokens,
                "mcmc_time_seconds": round(mcmc_elapsed, 3),
            }

            if args.sampling_mode == "dynamic_mtm":
                result["num_proposals"] = args.num_proposals
                result["selection_strategy"] = args.selection_strategy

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
                "sampling_mode": args.sampling_mode,
                "lookback_blocks": args.lookback_blocks,
                "coupled_temperature": args.coupled_temperature,
                "entropy_guided": args.entropy_guided,
                "entropy_padding": args.entropy_padding,
                "mcmc_output_tokens": 0,
                "mcmc_generated_tokens": 0,
                "mcmc_time_seconds": 0.0,
            })

    # ===== Save results =====
    print("\n" + "=" * 80)
    print("Saving results...")

    df = pd.DataFrame(results)

    # Build the output filename
    ct_tag = "_CT" if args.coupled_temperature else ""

    eg_tag = f"_EG{args.entropy_padding}" if args.entropy_guided else "_noEG"

    if args.lookback_blocks >= 9999:
        lb_tag = "_global"
    elif args.lookback_blocks > 0:
        lb_tag = f"_lb{args.lookback_blocks}"
    else:
        lb_tag = ""

    if args.sampling_mode == "dynamic_mh":
        filename = (
            f"{args.model}_he_entropy_mh_"
            f"steps{args.mcmc_steps}_temp{args.temperature}_alpha{args.alpha}_"
            f"bs{args.block_size}_et{args.entropy_threshold}"
            f"{lb_tag}{ct_tag}{eg_tag}_"
            f"seed{args.seed}.csv"
        )
    else:  # dynamic_mtm
        filename = (
            f"{args.model}_he_entropy_mtm_"
            f"steps{args.mcmc_steps}_temp{args.temperature}_alpha{args.alpha}_"
            f"K{args.num_proposals}_{args.selection_strategy}_"
            f"bs{args.block_size}_et{args.entropy_threshold}"
            f"{lb_tag}{ct_tag}{eg_tag}_"
            f"seed{args.seed}.csv"
        )

    # Result file -> {save_str}/outputs/
    output_dir = os.path.join(save_str, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    output_file = os.path.join(output_dir, filename)
    df.to_csv(output_file, index=False)
    print(f"✓ Results saved to: {output_file}")

    # ===== Token statistics =====
    token_stats_dir = os.path.join(save_str, "token_stats")
    os.makedirs(token_stats_dir, exist_ok=True)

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
    print(f"  Total MCMC time:        {total_time:.2f} seconds")
    if n_valid > 0:
        print(f"  Average MCMC time:      {total_time / n_valid:.2f} seconds/problem")

    # ===== Summary statistics (accuracy cannot be computed directly for HumanEval; it requires code-execution evaluation) =====
    mode_label = args.sampling_mode.upper()
    if args.coupled_temperature:
        mode_label += "+CT"
    if args.entropy_guided:
        mode_label += f"+EG(pad={args.entropy_padding})"
    if args.lookback_blocks >= 9999:
        mode_label += "+GLOBAL"
    elif args.lookback_blocks > 0:
        mode_label += f"+LB{args.lookback_blocks}"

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
    print("  Note: HumanEval pass@k evaluation requires executing the generated code;")
    print("  please grade the outputs with the official evalplus or human-eval tools.")

    if args.sampling_mode == "dynamic_mtm":
        print(f"  (K={args.num_proposals}, strategy={args.selection_strategy})")

    if args.coupled_temperature:
        print(f"  (coupled temperature: τ = 1/α)")

    if args.entropy_guided:
        print(f"  (entropy-guided resample: padding={args.entropy_padding})")

    print(f"  (lookback: {lb_desc})")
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