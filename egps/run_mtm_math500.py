"""
vLLM version of the MTM sampling inference script for the MATH dataset (pure MCMC, no baseline)
The baseline is generated separately by run_baseline.py; the results are shared.
"""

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

# ===== Path setup =====
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)
# ===== End of path setup =====

from mtm_sampler import MHLLM_mtm
from mh_vllm import SamplingParams

from grader_utils.parse_utils import parse_answer
from constants import *
from grader_utils.math_grader import grade_answer


def safe_grade(ans, correct_ans):
    """Safe math grading function."""
    try:
        return int(grade_answer(ans, correct_ans))
    except Exception:
        return 0


def format_prompt(question, model, tokenizer, cot=True):
    """Format the prompt."""
    if model in ("qwen", "qwen_math"):
        format_str = PROMPT + question
        format_str += COT if cot else BASE

    elif model in ("qwen_math_grpo", "phi_grpo", "phi", "tulu"):
        content_str = PROMPT + question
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
    parser = argparse.ArgumentParser(description="MTM sampling only (no baseline)")
    parser.add_argument("--save_str", type=str, default="results/mtm/math500/")
    parser.add_argument("--model", type=str, default="qwen",
                        choices=list(MODEL_MAP.keys()))
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--alpha", type=float, default=4,
                        help="Power distribution parameter")
    parser.add_argument("--dataset", type=str, default="MATH")
    parser.add_argument("--cot", type=bool, default=True)
    parser.add_argument("--mcmc_steps", type=int, default=10)
    parser.add_argument("--block_size", type=int, default=192)
    parser.add_argument("--num_proposals", type=int, default=5,
                        help="Number of proposals per MCMC step")
    parser.add_argument("--selection_strategy", type=str, default="weighted",
                        choices=["weighted", "best", "greedy"],
                        help="Proposal selection strategy for MTM")
    parser.add_argument("--batch_idx", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # Set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model = args.model
    temp = args.temperature
    alpha = args.alpha
    mcmc_steps = args.mcmc_steps
    block_size = args.block_size
    num_proposals = args.num_proposals
    selection_strategy = args.selection_strategy
    model_str = MODEL_MAP[model]

    save_str = os.path.join(args.save_str, model)
    os.makedirs(save_str, exist_ok=True)

    # Print configuration
    print("=" * 60)
    print("MTM sampling configuration (pure MCMC, no baseline):")
    print(f"  Model:       {model} ({model_str})")
    print(f"  Temperature: {temp}")
    print(f"  Alpha:       {alpha}")
    print(f"  MCMC steps:  {mcmc_steps}")
    print(f"  Block size:  {block_size}")
    print(f"  Proposals:   {num_proposals}")
    print(f"  Strategy:    {selection_strategy}")
    print(f"  Batch index: {args.batch_idx}")
    print(f"  Seed:        {args.seed}")
    print("=" * 60)

    # Load the dataset
    if args.dataset == "MATH":
        dataset = json.load(open("data/MATH500.json", "r"))
    print(f"✓ Dataset loaded, {len(dataset)} problems in total")

    # Initialize the vLLM MTM sampler
    print(f"\nLoading model: {model_str}")
    sampler = MHLLM_mtm(model=model_str, trust_remote_code=True)
    print("✓ Model loaded")

    # MTM sampling parameters
    sampling_params_mcmc = SamplingParams(
        temperature=temp,
        alpha=alpha,
        max_tokens=3072,
    )

    # Result lists
    results = []
    token_stats_rows = []

    # Processing range
    start = 0
    end = len(dataset)
    print(f"\n mtm processing problems {start} to {end}")
    print("=" * 60)

    for problem_idx, data in enumerate(tqdm(dataset[start:end], desc="MTM Sampling")):
        question = data["prompt"]
        answer = data["answer"]

        print(f"\nProblem {start + problem_idx}:")
        print(f"Q: {question[:100]}...")

        input_text = format_prompt(question, model, sampler.tokenizer, args.cot)

        try:
            # MTM sampling
            print(
                f"MTM sampling (temp={temp}, alpha={alpha}, steps={mcmc_steps}, "
                f"K={num_proposals}, strategy={selection_strategy})...")
            mcmc_start_time = time.time()
            mcmc_completion, mcmc_stats = sampler.mh_sample_mtm(
                input_text,
                sampling_params=sampling_params_mcmc,
                block_size=block_size,
                max_new_tokens=3072,
                num_mcmc_steps=mcmc_steps,
                num_proposals=num_proposals,
                selection_strategy=selection_strategy,
                use_tqdm=False,
            )
            mcmc_elapsed = time.time() - mcmc_start_time

            print(f"MTM sampling done, length: {len(mcmc_completion)} characters")
            print(f"  Output tokens: {mcmc_stats['output_tokens']}")
            print(f"  Total generated tokens: {mcmc_stats['generated_tokens']}")
            print(f"  MCMC elapsed time: {mcmc_elapsed:.2f} seconds")

            # Token statistics
            token_stats_rows.append({
                "problem_id": f"Q{start + problem_idx}_seed{args.seed}",
                "output_tokens": mcmc_stats["output_tokens"],
                "generated_tokens": mcmc_stats["generated_tokens"],
                "mcmc_time_seconds": round(mcmc_elapsed, 3),
            })

            # Parse the answer
            mcmc_answer = parse_answer(mcmc_completion)

            print(f"  Correct answer: {answer}")
            print(f"  MTM sampling:   {mcmc_answer}")

            results.append({
                "question": question,
                "correct_answer": answer,
                "mcmc_completion": mcmc_completion,
                "mcmc_answer": mcmc_answer,
                "num_proposals": num_proposals,
                "selection_strategy": selection_strategy,
                "mcmc_output_tokens": mcmc_stats["output_tokens"],
                "mcmc_generated_tokens": mcmc_stats["generated_tokens"],
                "mcmc_time_seconds": round(mcmc_elapsed, 3),
            })

        except Exception as e:
            print(f"\nError: failed while processing problem {start + problem_idx}")
            print(f"Error message: {e}")

            token_stats_rows.append({
                "problem_id": f"Q{start + problem_idx}_seed{args.seed}",
                "output_tokens": 0,
                "generated_tokens": 0,
                "mcmc_time_seconds": 0.0,
            })

            results.append({
                "question": question,
                "correct_answer": answer,
                "mcmc_completion": f"ERROR: {e}",
                "mcmc_answer": None,
                "num_proposals": num_proposals,
                "selection_strategy": selection_strategy,
                "mcmc_output_tokens": 0,
                "mcmc_generated_tokens": 0,
                "mcmc_time_seconds": 0.0,
            })
            continue

    # ===== Save results =====
    print("\n" + "=" * 60)
    print("Saving results...")

    output_dir = os.path.join(save_str, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    df = pd.DataFrame(results)
    output_file = os.path.join(
        output_dir,
        f"{model}_math_mtm_results_{mcmc_steps}_{temp}_{alpha}_K{num_proposals}_{selection_strategy}_{args.batch_idx}_{args.seed}.csv"
    )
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
    token_stats_file = os.path.join(
        token_stats_dir,
        f"{model}_token_stats_mtm_{mcmc_steps}_{temp}_{alpha}_K{num_proposals}_{selection_strategy}_{args.batch_idx}_{args.seed}.csv"
    )
    token_stats_df.to_csv(token_stats_file, index=False)
    print(f"✓ Token statistics saved to: {token_stats_file}")

    # Print statistics summary
    print(f"\nToken statistics summary:")
    print(f"  Total output tokens:    {total_output}")
    print(f"  Total generated tokens: {total_generated}")
    if total_output > 0:
        print(f"  Generated/output ratio: {total_generated / total_output:.2f}x")
    n_valid = sum(1 for r in token_stats_rows[:-1] if r["mcmc_time_seconds"] > 0)
    print(f"  Total MCMC time:        {total_time:.2f} seconds")
    if n_valid > 0:
        print(f"  Average MCMC time:      {total_time / n_valid:.2f} seconds/problem")

    # Accuracy
    mcmc_correct = sum(safe_grade(r["mcmc_answer"], r["correct_answer"]) for r in results)
    total = len(results)

    print("\n" + "=" * 60)
    print("Accuracy statistics:")
    print(f"  MTM sampling: {mcmc_correct}/{total} = {mcmc_correct / total * 100:.2f}%")
    print(f"    (K={num_proposals}, strategy={selection_strategy})")
    print("=" * 60)

    # Cleanup
    print("\nCleaning up resources...")
    try:
        if hasattr(sampler, 'llm') and hasattr(sampler.llm, 'llm_engine'):
            del sampler.llm.llm_engine
        del sampler
        print("✓ Resource cleanup done")
    except Exception as e:
        print(f"Error while cleaning up resources (can be ignored): {e}")

    print("\nDone!")