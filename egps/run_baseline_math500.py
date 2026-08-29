"""
Baseline generation script: standard sampling + low-temperature sampling.
Independent of MTM/MH; run once, and the results are shared by all MCMC experiments.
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
    parser = argparse.ArgumentParser(description="Baseline generation (standard + low-temp)")
    parser.add_argument("--save_str", type=str, default="results/baseline/math500/")
    parser.add_argument("--model", type=str, default="qwen",
                        choices=list(MODEL_MAP.keys()))
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--dataset", type=str, default="MATH")
    parser.add_argument("--cot", type=bool, default=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # ===== Set random seeds =====
    # random.seed(0)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model = args.model
    temp = args.temperature
    model_str = MODEL_MAP[model]

    save_str = os.path.join(args.save_str, model)
    os.makedirs(save_str, exist_ok=True)

    # ===== Print configuration =====
    print("=" * 60)
    print("Baseline configuration:")
    print(f"  Model:       {model} ({model_str})")
    print(f"  Temperature: 1.0 (standard) / {temp} (low-temp)")
    print(f"  Seed:        {args.seed}")
    print("=" * 60)

    # ===== Load dataset =====
    if args.dataset == "MATH":
        dataset = json.load(open("data/MATH500.json", "r"))
    print(f"✓ Dataset loaded, {len(dataset)} problems in total")

    # ===== Load model =====
    print(f"\nLoading model: {model_str}")
    llm = LLM(model_str, trust_remote_code=True) #phi:max_model_len=16384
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
        # stop=["\nProblem:"],
    )

    # ===== Batch generation =====
    # First format all prompts
    prompts = [
        format_prompt(data["prompt"], model, tokenizer, args.cot)
        for data in dataset
    ]
    answers = [data["answer"] for data in dataset]
    questions = [data["prompt"] for data in dataset]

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

        std_answer = parse_answer(std_completion)
        naive_answer = parse_answer(naive_completion)

        results.append({
            "question": questions[i],
            "correct_answer": answers[i],
            "std_completion": std_completion,
            "std_answer": std_answer,
            "naive_completion": naive_completion,
            "naive_answer": naive_answer,
        })

    # ===== Compute accuracy =====
    std_correct = sum(safe_grade(r["std_answer"], r["correct_answer"]) for r in results)
    naive_correct = sum(safe_grade(r["naive_answer"], r["correct_answer"]) for r in results)
    total = len(results)

    print("\n" + "=" * 60)
    print("Accuracy statistics:")
    print(f"  Standard generation (T=1.0): {std_correct}/{total} = {std_correct / total * 100:.2f}%")
    print(f"  Low-temperature generation (T={temp}): {naive_correct}/{total} = {naive_correct / total * 100:.2f}%")
    print(f"  Standard generation time: {std_time:.1f}s")
    print(f"  Low-temperature generation time: {naive_time:.1f}s")
    print("=" * 60)

    # ===== Save =====
    output_dir = os.path.join(save_str, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    df = pd.DataFrame(results)
    output_file = os.path.join(
        output_dir,
        f"{model}_baseline_{temp}_seed{args.seed}.csv"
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