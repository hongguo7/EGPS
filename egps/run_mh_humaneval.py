"""
vLLM version of the MH sampling inference script for the HumanEval dataset (pure MCMC, no baseline)
The baseline is generated separately by run_baseline.py; the results are shared.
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

# ===== Path setup =====
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)
# ===== End of path setup =====

from mh_sampler import MHLLM
from mh_vllm import SamplingParams

from constants import *


def format_prompt_humaneval(data, model, tokenizer):
    """Format the HumanEval prompt."""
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

    # Format for models that require a chat template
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
    parser = argparse.ArgumentParser(description="MH sampling on HumanEval (no baseline)")
    parser.add_argument("--save_str", type=str, default="results/mh/humaneval/")
    parser.add_argument("--model", type=str, default="qwen",
                        choices=list(MODEL_MAP.keys()))
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=4,
                        help="Power distribution parameter")
    parser.add_argument("--dataset", type=str, default="HUMANEVAL")
    parser.add_argument("--cot", type=bool, default=True)
    parser.add_argument("--mcmc_steps", type=int, default=10)
    parser.add_argument("--block_size", type=int, default=192)
    # parser.add_argument("--batch_idx", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # Set random seeds
    # random.seed(0)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model = args.model
    temp = args.temperature
    alpha = args.alpha
    mcmc_steps = args.mcmc_steps
    block_size = args.block_size
    model_str = MODEL_MAP[model]

    save_str = os.path.join(args.save_str, model)
    os.makedirs(save_str, exist_ok=True)

    # Print configuration
    print("=" * 60)
    print("MH sampling configuration (pure MCMC, no baseline) - HumanEval:")
    print(f"  Model:       {model} ({model_str})")
    print(f"  Temperature: {temp}")
    print(f"  Alpha:       {alpha}")
    print(f"  MCMC steps:  {mcmc_steps}")
    print(f"  Block size:  {block_size}")
    # print(f"  Batch index: {args.batch_idx}")
    print(f"  Seed:        {args.seed}")
    print("=" * 60)

    # Load the dataset
    if args.dataset == "HUMANEVAL":
        json_file = "data/HumanEval.jsonl"
        with open(json_file, "r", encoding="utf-8") as f:
            dataset = [json.loads(line) for line in f if line.strip()]
    print(f"✓ Dataset loaded, {len(dataset)} problems in total")

    # Initialize the vLLM MH sampler
    print(f"\nLoading model: {model_str}")
    sampler = MHLLM(model=model_str, trust_remote_code=True, max_model_len=16384)
    print("✓ Model loaded")

    # MH sampling parameters
    sampling_params_mh = SamplingParams(
        temperature=temp,
        alpha=alpha,
        max_tokens=3072,
    )

    # Result lists
    results = []
    token_stats_rows = []

    # Processing range (HumanEval has 164 problems in total, 41 per batch)
    # start = 41 * args.batch_idx
    # end = 41 * (args.batch_idx + 1)
    start =0
    end = len(dataset)
    print(f"\nProcessing problems {start} to {end}")
    print("=" * 60)

    for problem_idx, data in enumerate(tqdm(dataset[start:end], desc="MH Sampling on HumanEval")):
        prompt = data["prompt"]
        task_id = data["task_id"]

        print(f"\nProblem {start + problem_idx}: {task_id}")
        print(f"Q: {prompt[:100]}...")

        input_text = format_prompt_humaneval(data, model, sampler.tokenizer)

        try:
            # MH sampling
            print(f"MH sampling (temp={temp}, alpha={alpha}, steps={mcmc_steps})...")
            mcmc_start_time = time.time()
            mcmc_completion, mcmc_stats = sampler.mh_sample(
                input_text,
                sampling_params=sampling_params_mh,
                block_size=block_size,
                max_new_tokens=3072,
                num_mcmc_steps=mcmc_steps,
                use_tqdm=False,
            )
            mcmc_elapsed = time.time() - mcmc_start_time

            print(f"MH sampling done, length: {len(mcmc_completion)} characters")
            print(f"  Output tokens: {mcmc_stats['output_tokens']}")
            print(f"  Total generated tokens: {mcmc_stats['generated_tokens']}")
            print(f"  MCMC elapsed time: {mcmc_elapsed:.2f} seconds")

            # Token statistics
            token_stats_rows.append({
                "problem_id": f"{task_id}_seed{args.seed}",
                "output_tokens": mcmc_stats["output_tokens"],
                "generated_tokens": mcmc_stats["generated_tokens"],
                "mcmc_time_seconds": round(mcmc_elapsed, 3),
            })

            results.append({
                "question": prompt,
                "id": task_id,
                "mcmc_completion": mcmc_completion,
                "mcmc_output_tokens": mcmc_stats["output_tokens"],
                "mcmc_generated_tokens": mcmc_stats["generated_tokens"],
                "mcmc_time_seconds": round(mcmc_elapsed, 3),
            })

        except Exception as e:
            print(f"\nError: failed while processing problem {task_id}")
            print(f"Error message: {e}")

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
        f"{model}_he_mh_results_{mcmc_steps}_{temp}_{alpha}_{args.seed}.csv"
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
        f"{model}_token_stats_he_mh_{mcmc_steps}_{temp}_{alpha}_{args.seed}.csv"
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

    print("\n" + "=" * 60)
    print(f"Processed {len(results)} problems in total")
    n_errors = sum(1 for r in results if r["mcmc_completion"].startswith("ERROR:"))
    if n_errors > 0:
        print(f"  {n_errors} of them failed")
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