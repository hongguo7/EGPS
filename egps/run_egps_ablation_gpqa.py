"""
vLLM-based dynamic MH/MTM sampling inference script for the GPQA dataset (pure MCMC, no baseline)
Supports Lookback + entropy-based dynamic triggering
🆕 Supports coupled temperature (τ = 1/α)
The baseline is produced separately by run_baseline.py; its results are shared.
Added: token generation statistics (output tokens vs. tokens actually generated)
Added: MCMC sampling time statistics
"""
# Compared with the commented-out version above, the seed setup was changed to stay consistent with run_egps_gpqa.py.
import os
import json
import random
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

from egps_sampler_ablation import EGPSSampler
from mh_vllm import SamplingParams

from grader_utils.parse_utils import parse_answer
from constants import *


def safe_grade_gpqa(predicted_answer, correct_answer):
    """Safe GPQA grading function: compare option letters"""
    try:
        if predicted_answer is None or correct_answer is None:
            return 0
        # Extract the first uppercase letter A/B/C/D
        pred = predicted_answer.strip().upper()
        gold = correct_answer.strip().upper()
        # If predicted_answer is long text, try to extract the last A/B/C/D that appears
        for char in reversed(pred):
            if char in "ABCD":
                pred = char
                break
        return int(pred == gold)
    except Exception:
        return 0


def format_prompt_gpqa(question, model, tokenizer, cot=True):
    """Format the GPQA prompt (question already contains the options)"""
    if model in ("qwen", "qwen_math"):
        format_str = question
        format_str += COT if cot else BASE

    elif model in ("qwen_math_grpo", "phi_grpo", "phi", "tulu"):
        content_str = question
        content_str += COT if cot else BASE
        answer_context = [{"role": "user", "content": content_str}]
        format_str = tokenizer.apply_chat_template(
            answer_context, tokenize=False, add_generation_prompt=True
        )

    return format_str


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
        description="Dynamic MH/MTM Sampling on GPQA (no baseline) - Entropy + SA + Lookback"
    )

    # Basic arguments
    parser.add_argument("--save_str", type=str, default="results/egps_ablation/gpqa/")
    parser.add_argument("--model", type=str, default="qwen_math",
                        choices=list(MODEL_MAP.keys()))
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--alpha", type=float, default=4.0,
                        help="Power distribution parameter α")
    parser.add_argument("--cot", type=bool, default=True)
    parser.add_argument("--batch_idx", type=int, default=0)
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

    args = parser.parse_args()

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
    print("EXPERIMENT CONFIGURATION - GPQA (pure MCMC, no baseline)")
    print("=" * 80)
    print(f"Model: {args.model} ({model_str})")
    print(f"Dataset: GPQA")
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
    print(f"  └─ MCMC steps per block: {args.mcmc_steps}")

    print(f"\nResample Range: {lb_desc}")

    if args.sampling_mode == "dynamic_mtm":
        print(f"\nMTM Configuration:")
        print(f"  ├─ Proposals per step: {args.num_proposals}")
        print(f"  └─ Selection strategy: {args.selection_strategy}")

    print(f"Seed: {args.seed}")
    print("=" * 80)

    # ========== Load GPQA dataset ==========
    json_file = "data/GPQA.jsonl"
    with open(json_file, "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]
    print(f"\n✓ GPQA Dataset loaded: {len(dataset)} problems")

    # ========== Step 1: build all problems with a fixed seed=0 (fixed option permutation) ==========
    random.seed(0)
    start = 0
    end = len(dataset)

    all_problems = []
    for data in dataset[start:end]:
        choices = [data["Incorrect Answer 1"], data["Incorrect Answer 2"], data["Incorrect Answer 3"]]
        random.shuffle(choices)
        gold_index = random.randint(0, 3)
        choices.insert(gold_index, data["Correct Answer"])
        query_prompt = GPQA_QUERY_TEMPLATE.format(
            A=choices[0], B=choices[1], C=choices[2], D=choices[3],
            Question=data["Question"]
        )
        answer = "ABCD"[gold_index]
        all_problems.append({
            "query_prompt": query_prompt,
            "correct_letter": answer,
        })
    print(f"✓ Problem construction complete (fixed permutation with seed=0), {len(all_problems)} problems in total")

    # ========== Step 2: switch to the MCMC seed ==========
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Initialize model
    print(f"\nLoading model: {model_str}")
    sampler = EGPSSampler(model=model_str, trust_remote_code=True)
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
    print(f"Processing problems {start} to {end}")
    print("=" * 80)

    for problem_idx, prob in enumerate(tqdm(all_problems, desc="Dynamic MCMC - GPQA")):

        query_prompt = prob["query_prompt"]
        answer = prob["correct_letter"]

        input_text = format_prompt_gpqa(query_prompt, args.model, sampler.tokenizer, args.cot)

        try:
            # Record the MCMC start time
            mcmc_start_time = time.time()

            # Dynamic MCMC sampling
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
                    use_tqdm=False,
                    return_metadata=True,
                )

            mcmc_elapsed = time.time() - mcmc_start_time

            mcmc_completion = mcmc_result['text']
            mcmc_output_tokens = mcmc_result['output_tokens']
            mcmc_generated_tokens = mcmc_result['generated_tokens']

            print(f"  Output tokens: {mcmc_output_tokens}")
            print(f"  Total generated tokens: {mcmc_generated_tokens}")
            print(f"  MCMC elapsed time: {mcmc_elapsed:.2f} seconds")

            token_stats_rows.append({
                "problem_id": f"Q{start + problem_idx}_seed{args.seed}",
                "output_tokens": mcmc_output_tokens,
                "generated_tokens": mcmc_generated_tokens,
                "mcmc_time_seconds": round(mcmc_elapsed, 3),
            })

            # Parse answer (GPQA uses parse_answer to extract the option letter)
            mcmc_answer = parse_answer(mcmc_completion)

            # Save result
            result = {
                "question": query_prompt,
                "correct_answer": answer,
                "mcmc_completion": mcmc_completion,
                "mcmc_answer": mcmc_answer,
                "sampling_mode": args.sampling_mode,
                "lookback_blocks": args.lookback_blocks,
                "coupled_temperature": args.coupled_temperature,
                "mcmc_output_tokens": mcmc_output_tokens,
                "mcmc_generated_tokens": mcmc_generated_tokens,
                "mcmc_time_seconds": round(mcmc_elapsed, 3),
            }

            if args.sampling_mode == "dynamic_mtm":
                result["num_proposals"] = args.num_proposals
                result["selection_strategy"] = args.selection_strategy

            results.append(result)

        except Exception as e:
            print(f"\n❌ ERROR processing problem {start + problem_idx + 1}")
            print(f"Error message: {e}")
            import traceback
            traceback.print_exc()

            token_stats_rows.append({
                "problem_id": f"Q{start + problem_idx}_seed{args.seed}",
                "output_tokens": 0,
                "generated_tokens": 0,
                "mcmc_time_seconds": 0.0,
            })

            results.append({
                "question": query_prompt,
                "correct_answer": answer,
                "mcmc_completion": f"ERROR: {e}",
                "mcmc_answer": None,
                "sampling_mode": args.sampling_mode,
                "lookback_blocks": args.lookback_blocks,
                "coupled_temperature": args.coupled_temperature,
                "mcmc_output_tokens": 0,
                "mcmc_generated_tokens": 0,
                "mcmc_time_seconds": 0.0,
            })

    # Save results
    print("\n" + "=" * 80)
    print("Saving results...")

    df = pd.DataFrame(results)

    # Build the output filename
    ct_tag = "_CT" if args.coupled_temperature else ""

    if args.lookback_blocks >= 9999:
        lb_tag = "_global"
    elif args.lookback_blocks > 0:
        lb_tag = f"_lb{args.lookback_blocks}"
    else:
        lb_tag = ""

    if args.sampling_mode == "dynamic_mh":
        filename = (
            f"{args.model}_gpqa_entropy_mh_"
            f"steps{args.mcmc_steps}_temp{args.temperature}_alpha{args.alpha}_"
            f"bs{args.block_size}_et{args.entropy_threshold}"
            f"{lb_tag}{ct_tag}_"
            f"seed{args.seed}.csv"
        )
    else:  # dynamic_mtm
        filename = (
            f"{args.model}_gpqa_entropy_mtm_"
            f"steps{args.mcmc_steps}_temp{args.temperature}_alpha{args.alpha}_"
            f"K{args.num_proposals}_{args.selection_strategy}_"
            f"bs{args.block_size}_et{args.entropy_threshold}"
            f"{lb_tag}{ct_tag}_"
            f"seed{args.seed}.csv"
        )

    # Result file -> {save_str}/outputs/
    output_dir = os.path.join(save_str, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    output_file = os.path.join(output_dir, filename)
    df.to_csv(output_file, index=False)
    print(f"✓ Results saved to: {output_file}")

    # Token statistics file -> {save_str}/token_stats/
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

    # Accuracy (GPQA: compare option letters)
    mcmc_correct = sum(safe_grade_gpqa(r["mcmc_answer"], r["correct_answer"]) for r in results)
    total = len(results)

    mode_label = args.sampling_mode.upper()
    if args.coupled_temperature:
        mode_label += "+CT"
    if args.lookback_blocks >= 9999:
        mode_label += "+GLOBAL"
    elif args.lookback_blocks > 0:
        mode_label += f"+LB{args.lookback_blocks}"

    print("\n" + "=" * 80)
    print("ACCURACY STATISTICS - GPQA")
    print("=" * 80)
    print(f"  {mode_label}: {mcmc_correct}/{total} = {mcmc_correct / total * 100:.2f}%")

    if args.sampling_mode == "dynamic_mtm":
        print(f"  (K={args.num_proposals}, strategy={args.selection_strategy})")

    if args.coupled_temperature:
        print(f"  (coupled temperature: τ = 1/α)")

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