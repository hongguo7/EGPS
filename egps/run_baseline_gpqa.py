"""
Baseline generation script: standard sampling + low-temperature sampling - GPQA version
Independent of MTM/MH; run once, and the results are shared by all MCMC experiments.

Note:
  - Prompt construction uses a fixed seed=0 (as in the original paper), so the problem layout is the same for every seed.
  - Sampling randomness is controlled by args.seed.
"""

import os
import json
import random
import argparse
import time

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

from mh_vllm import LLM, SamplingParams
from transformers import AutoTokenizer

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
    parser = argparse.ArgumentParser(description="Baseline generation (standard + low-temp) - GPQA")
    parser.add_argument("--save_str", type=str, default="results/baseline/gpqa/")
    parser.add_argument("--model", type=str, default="qwen_math",
                        choices=list(MODEL_MAP.keys()))
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--dataset", type=str, default="GPQA")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    model = args.model
    temp = args.temperature
    model_str = MODEL_MAP[model]

    save_str = os.path.join(args.save_str, model)
    os.makedirs(save_str, exist_ok=True)

    # ===== Print configuration =====
    print("=" * 60)
    print("Baseline configuration (GPQA):")
    print(f"  Model:       {model} ({model_str})")
    print(f"  Dataset:     GPQA")
    print(f"  Temperature: 1.0 (standard) / {temp} (low-temp)")
    print(f"  Seed:        {args.seed}")
    print("=" * 60)

    # ===== Load dataset =====
    json_file = "data/GPQA.jsonl"
    with open(json_file, "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]
    print(f"✓ Dataset loaded, {len(dataset)} problems in total")

    # ===== Step 1: build all problems with a fixed seed=0 (option permutation matches the original paper and the MCMC script) =====
    random.seed(0)

    prompts = []
    correct_answers = []
    questions = []

    for data in dataset:
        choices = [
            data["Incorrect Answer 1"],
            data["Incorrect Answer 2"],
            data["Incorrect Answer 3"],
        ]
        random.shuffle(choices)
        gold_index = random.randint(0, 3)
        choices.insert(gold_index, data["Correct Answer"])
        query_prompt = GPQA_QUERY_TEMPLATE.format(
            A=choices[0], B=choices[1], C=choices[2], D=choices[3],
            Question=data["Question"],
        )
        answer = "ABCD"[gold_index]

        prompts.append(query_prompt)
        correct_answers.append(answer)
        questions.append(query_prompt)

    print(f"✓ Prompt construction finished (fixed seed=0 permutation), {len(prompts)} prompts in total")

    # ===== Step 2: switch to the sampling seed =====
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ===== Load model =====
    print(f"\nLoading model: {model_str}")
    llm = LLM(model_str, trust_remote_code=True,max_model_len=16384)
    tokenizer = AutoTokenizer.from_pretrained(model_str, trust_remote_code=True)
    print("✓ Model loaded")

    # ===== Sampling parameters (with seed, for reproducibility) =====
    sampling_params_std = SamplingParams(
        temperature=1.0,
        max_tokens=3072,
        seed=args.seed,
    )
    sampling_params_naive = SamplingParams(
        temperature=temp,
        max_tokens=3072,
        seed=args.seed,
    )

    # ===== Batch generation =====
    print(f"\n[1/2] Standard generation (temperature=1.0)...")
    t0 = time.time()
    std_outputs = llm.generate(prompts, sampling_params=sampling_params_std)
    std_time = time.time() - t0
    print(f"✓ Standard generation finished, took {std_time:.1f}s")

    print(f"\n[2/2] Low-temperature generation (temperature={temp})...")
    t0 = time.time()
    naive_outputs = llm.generate(prompts, sampling_params=sampling_params_naive)
    naive_time = time.time() - t0
    print(f"✓ Low-temperature generation finished, took {naive_time:.1f}s")

    # ===== Collect results =====
    results = []
    for i in range(len(dataset)):
        std_completion = std_outputs[i].outputs[0].text
        naive_completion = naive_outputs[i].outputs[0].text

        results.append({
            "question": questions[i],
            "correct_answer": correct_answers[i],
            "std_completion": std_completion,
            "naive_completion": naive_completion,
        })

    # ===== Summary statistics =====
    total = len(results)

    print("\n" + "=" * 60)
    print("Generation statistics:")
    print(f"  Total problems: {total}")
    print(f"  Standard generation time: {std_time:.1f}s")
    print(f"  Low-temperature generation time: {naive_time:.1f}s")
    print("=" * 60)

    # ===== Save =====
    output_dir = os.path.join(save_str, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    df = pd.DataFrame(results)
    output_file = os.path.join(
        output_dir,
        f"{model}_gpqa_baseline_{temp}_seed{args.seed}.csv",
    )
    df.to_csv(output_file, index=False)
    print(f"\n✓ Results saved to: {output_file}")

    # ===== Cleanup =====
    try:
        if hasattr(llm, 'llm_engine'):
            del llm.llm_engine
        del llm
        print("✓ Resource cleanup finished")
    except Exception as e:
        print(f"Error while cleaning up resources (can be ignored): {e}")

    print("\nDone!")