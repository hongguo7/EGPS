"""
vLLM version of the GPQA MH sampling script — fully aligned with the PyTorch version
Key alignment points:
  1. random.seed(0) + batch_idx splitting (33 problems per batch)
  2. mcmc_completion includes the prompt when saved (consistent with PyTorch)
  3. Save both std and naive (optional, if needed)
"""

import os
import json
import random
import argparse
import time
from tqdm import tqdm

import pandas as pd
import numpy as np
import sys

# ===== Path setup =====
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from mh_sampler import MHLLM
from mh_vllm import SamplingParams
from constants import *

MODEL_MAP = {
    "qwen": "Qwen/Qwen2.5-7B",
    "qwen_math": "Qwen/Qwen2.5-Math-7B",
    "qwen_math_grpo": "stellalisy/rethink_rlvr_reproduce-ground_truth-qwen2.5_math_7b-lr5e-7-kl0.00-step150",
    "phi": "microsoft/Phi-3.5-mini-instruct",
    "phi_grpo": "microsoft/Phi-3.5-mini-instruct",
    "tulu": "allenai/Llama-3.1-Tulu-3-8B-DPO",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MH sampling on GPQA (aligned with PyTorch)")
    parser.add_argument("--save_str", type=str, default="results/mh/gpqa/")
    parser.add_argument("--model", type=str, default="qwen_math",
                        choices=list(MODEL_MAP.keys()))
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--alpha", type=float, default=4)
    parser.add_argument("--dataset", type=str, default="GPQA")
    parser.add_argument("--cot", type=bool, default=True)
    parser.add_argument("--mcmc_steps", type=int, default=10)
    parser.add_argument("--block_size", type=int, default=192)
    parser.add_argument("--batch_idx", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # ===== Exactly consistent with PyTorch: random.seed(0) =====
    # random.seed(0)
    random.seed(args.seed)
    np.random.seed(args.seed)

    model = args.model
    temp = args.temperature
    alpha = args.alpha
    mcmc_steps = args.mcmc_steps
    block_size = args.block_size
    model_str = MODEL_MAP[model]

    save_str = os.path.join(args.save_str, model)
    os.makedirs(save_str, exist_ok=True)

    print("=" * 60)
    print("MH sampling configuration (aligned with PyTorch) - GPQA:")
    print(f"  Model:       {model} ({model_str})")
    print(f"  Temperature: {temp}")
    print(f"  Alpha:       {alpha}")
    print(f"  MCMC steps:  {mcmc_steps}")
    print(f"  Block size:  {block_size}")
    print(f"  Batch index: {args.batch_idx}")
    print(f"  Seed:        {args.seed}")
    print("=" * 60)

    # Load the dataset
    json_file = "data/GPQA.jsonl"
    with open(json_file, "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]
    print(f"✓ Dataset loaded, {len(dataset)} problems in total")

    # Load the model
    print(f"\nLoading model: {model_str}")
    sampler = MHLLM(model=model_str, trust_remote_code=True, max_model_len=16384)
    print("✓ Model loaded")

    # Sampling parameters
    sampling_params_mh = SamplingParams(
        temperature=temp,
        alpha=alpha,
        max_tokens=3072,
    )

    results = []
    token_stats_rows = []

    # ===== Exactly consistent with PyTorch: batch_idx splitting, 33 problems per batch =====
    start = 33 * args.batch_idx
    end = 33 * (args.batch_idx + 1)
    print(f"\nProcessing problems {start} to {end}")
    print("=" * 60)

    for problem_idx, data in enumerate(tqdm(dataset[start:end], desc="MH Sampling on GPQA")):
        # ===== Prompt construction exactly consistent with PyTorch =====
        choices = [data["Incorrect Answer 1"], data["Incorrect Answer 2"], data["Incorrect Answer 3"]]
        random.shuffle(choices)
        gold_index = random.randint(0, 3)
        choices.insert(gold_index, data["Correct Answer"])
        query_prompt = GPQA_QUERY_TEMPLATE.format(
            A=choices[0], B=choices[1], C=choices[2], D=choices[3],
            Question=data["Question"]
        )
        answer = "ABCD"[gold_index]

        print(f"\nProblem {start + problem_idx}:")
        print(f"Q: {data['Question'][:100]}...")
        print(f"Correct option: {answer}")

        try:
            print(f"MH sampling (temp={temp}, alpha={alpha}, steps={mcmc_steps})...")
            mcmc_start_time = time.time()
            mcmc_completion, mcmc_stats = sampler.mh_sample(
                query_prompt,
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

            # ===== Key: prepend the prompt to mcmc_completion, consistent with PyTorch =====
            mcmc_completion_with_prompt = query_prompt + mcmc_completion

            token_stats_rows.append({
                "problem_id": f"Q{start + problem_idx}_seed{args.seed}",
                "output_tokens": mcmc_stats["output_tokens"],
                "generated_tokens": mcmc_stats["generated_tokens"],
                "mcmc_time_seconds": round(mcmc_elapsed, 3),
            })

            results.append({
                "question": query_prompt,
                "correct_answer": answer,
                "mcmc_completion": mcmc_completion_with_prompt,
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
                "question": query_prompt,
                "correct_answer": answer,
                "mcmc_completion": f"ERROR: {e}",
                "mcmc_output_tokens": 0,
                "mcmc_generated_tokens": 0,
                "mcmc_time_seconds": 0.0,
            })
            continue

    # ===== Save (filename format consistent with PyTorch) =====
    df = pd.DataFrame(results)
    output_file = os.path.join(
        save_str,
        f"{model}_gpqa_base_power_samp_results_{mcmc_steps}_{temp}_{args.batch_idx}_{args.seed}.csv"
    )
    df.to_csv(output_file, index=False)
    print(f"\n✓ Results saved to: {output_file}")

    # Token statistics
    token_stats_dir = os.path.join(save_str, "token_stats")
    os.makedirs(token_stats_dir, exist_ok=True)

    total_output = sum(r["output_tokens"] for r in token_stats_rows)
    total_generated = sum(r["generated_tokens"] for r in token_stats_rows)
    total_time = sum(r["mcmc_time_seconds"] for r in token_stats_rows)

    print(f"\nToken statistics:")
    print(f"  Total output tokens:    {total_output}")
    print(f"  Total generated tokens: {total_generated}")
    if total_output > 0:
        print(f"  Generated/output ratio: {total_generated / total_output:.2f}x")
    print(f"  Total MCMC time:        {total_time:.2f} seconds")

    # Cleanup
    try:
        if hasattr(sampler, 'llm') and hasattr(sampler.llm, 'llm_engine'):
            del sampler.llm.llm_engine
        del sampler
    except:
        pass

    print("\nDone!")