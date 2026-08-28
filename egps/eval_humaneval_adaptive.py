"""
Offline grading (pass@1) of HumanEval adaptive results.

Uses exactly the same evaluation machinery as eval_he.py of the original
reasoning-with-sampling (he_grader.extract_code +
he_check.evaluate_functional_correctness); only the column names were adapted:
the CSV of the adaptive runner has the columns id / mcmc_completion, and
mcmc_completion does not include the prompt (the problem prompt is concatenated
back before evaluation, matching how the original std/naive branches handle it).

Usage (from the egps/ directory):
    python eval_humaneval_adaptive.py results/adaptive/humaneval/qwen/outputs/xxx.csv [more.csv ...]
    python eval_humaneval_adaptive.py results/adaptive/humaneval/qwen/outputs/   # directory = merge all csv

Several CSVs (e.g. segments produced with --start/--end) are merged into a single
jsonl and graded together.
"""

import os
import sys
import json
import glob
import argparse

import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from grader_utils.he_grader import extract_code
from grader_utils.he_check import evaluate_functional_correctness

DATA_FILE = os.path.join(current_dir, "data", "HumanEval.jsonl")


def load_problems(data_file):
    with open(data_file, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pass_at_1(results):
    if isinstance(results, dict):
        for key in ("pass@1", "pass_at_1", "pass@k"):
            if key in results:
                return float(results[key])
        return float(next(iter(results.values())))
    return float(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="adaptive HE result csv files or directories")
    parser.add_argument("--data", default=DATA_FILE)
    parser.add_argument("--out", default=None,
                        help="Output path of the intermediate jsonl (default: the directory of the first csv)")
    args = parser.parse_args()

    files = []
    for a in args.paths:
        if os.path.isdir(a):
            files.extend(sorted(glob.glob(os.path.join(a, "*.csv"))))
        else:
            files.append(a)
    assert files, "No csv file found"

    problems_by_id = {p["task_id"]: p for p in load_problems(args.data)}

    out_jsonl = args.out or (os.path.splitext(files[0])[0] + "_samples.jsonl")
    n_rows = 0
    with open(out_jsonl, "w") as fout:
        for fname in files:
            df = pd.read_csv(fname)
            for i in range(len(df)):
                task_id = df["id"][i]
                p = problems_by_id[task_id]
                comp = df["mcmc_completion"][i]
                comp = str(comp) if pd.notna(comp) else ""
                # Same as the original std/naive branches: the completion does
                # not include the prompt, so concatenate it back before grading
                response = p["prompt"] + comp
                code = extract_code(response, p["entry_point"])
                fout.write(json.dumps({"task_id": task_id, "completion": code}) + "\n")
                n_rows += 1

    print(f"✓ {n_rows} completions written to {out_jsonl}")
    results = evaluate_functional_correctness(out_jsonl, [1], 4, 3.0, args.data)
    acc = pass_at_1(results)
    print("=" * 60)
    print(f"pass@1 = {acc:.4f}  (n={n_rows})")
    print("Reference (paper Table 1, HumanEval): Qwen-7B Adaptive 64.5 / Phi Adaptive 74.8 / "
          "Qwen-1.5B Adaptive 46.3")
