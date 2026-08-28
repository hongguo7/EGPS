# ===== passk_he.py (vLLM version) =====
# Merge all seeds and evaluate the pass@k curve

import pandas as pd
import json
import re
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
from grader_utils.he_grader import entry_point, extract_code

_SEED_RE = re.compile(r"_(?:seed)?(\d+)(?=\.[^.]+$)")


def group_fnames_by_seed(fnames: List[str]) -> Tuple[List[List[str]], List[int]]:
    seed_to_files: Dict[int, List[str]] = {}
    for f in fnames:
        m = _SEED_RE.search(f)
        if not m:
            continue
        seed = int(m.group(1))
        seed_to_files.setdefault(seed, []).append(f)
    if not seed_to_files:
        return [], []
    max_seed = max(seed_to_files.keys())
    groups: List[List[str]] = [[] for _ in range(max_seed + 1)]
    for s, files in seed_to_files.items():
        groups[s] = sorted(files)
    seeds_sorted = sorted(seed_to_files.keys())
    return groups, seeds_sorted


def fnames_to_json(grouped_fnames, output_fname, tag, data_file='data/HumanEval.jsonl'):
    with open(data_file, "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]
    dataset_map = {d["task_id"]: d for d in dataset}

    output_file = output_fname + "_full_" + tag + ".jsonl"

    with open(output_file, "w") as fout:
        for seed in range(len(grouped_fnames)):
            fnames = grouped_fnames[seed]
            for idx in range(len(fnames)):
                fname = fnames[idx]
                print(fname)
                df = pd.read_csv(fname)
                for i in range(len(df)):
                    task_id = df["task_id"][i] if "task_id" in df.columns else df["id"][i]
                    assert task_id in dataset_map, f"task_id {task_id} not found"

                    entry_pt = dataset_map[task_id]["entry_point"]
                    prompt = dataset_map[task_id]["prompt"]

                    if tag == "mcmc":
                        response = prompt + str(df["mcmc_completion"][i])
                    # elif tag == "std":
                    #     response = prompt + str(df["std_completion"][i])
                    # elif tag == "naive":
                    #     response = prompt + str(df["naive_completion"][i])
                    # if  tag == "std":
                    #     response = prompt + str(df["std_completion"][i])
                    # elif tag == "naive":
                    #     response = prompt + str(df["naive_completion"][i])

                    code_completion = extract_code(response, entry_pt)

                    fout.write(json.dumps({
                        "task_id": task_id,
                        "completion": code_completion,
                    }) + "\n")

    return output_file


def plot_passk(fnames, output_fname):
    grouped_fnames, SEEDS = group_fnames_by_seed(fnames)
    print(f"Found {len(SEEDS)} seeds: {SEEDS}")
    tag = "mcmc"#change the evaluation method here
    output_file = fnames_to_json(grouped_fnames, output_fname, tag)
    entry_point(output_file, k="1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16",
                problem_file="data/HumanEval.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=str)
    parser.add_argument("output_fname", type=str, nargs="?", default=None)
    args = parser.parse_args()
    folder = Path(args.folder)
    output_fname = args.output_fname if args.output_fname else str(folder / "passk_result")
    fnames = sorted(str(p) for p in folder.glob("*.csv"))
    plot_passk(fnames, output_fname)