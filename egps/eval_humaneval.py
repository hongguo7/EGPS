import pandas as pd
import json
import re
import argparse
from pathlib import Path
from grader_utils.he_grader import entry_point, extract_code

_SEED_RE = re.compile(r"_(?:seed)?(\d+)(?=\.[^.]+$)")

# Column names used by each of the three methods (if your CSV names them differently, change them here)
METHOD_CONFIG = {
    "std": {
        "completion_col":    "std_completion",
        "output_tokens_col": "std_output_tokens",
        "gen_tokens_col":    "std_generated_tokens",
        "time_col":          "std_time_seconds",
    },
    "naive": {
        "completion_col":    "naive_completion",
        "output_tokens_col": "naive_output_tokens",
        "gen_tokens_col":    "naive_generated_tokens",
        "time_col":          "naive_time_seconds",
    },
    "mcmc": {
        "completion_col":    "mcmc_completion",
        "output_tokens_col": "mcmc_output_tokens",
        "gen_tokens_col":    "mcmc_generated_tokens",
        "time_col":          "mcmc_time_seconds",
    },
}


def eval_single_csv(fname, output_prefix, method, data_file='data/HumanEval.jsonl'):
    """Evaluate pass@1 for a single CSV file and return the token / timing statistics."""
    cfg = METHOD_CONFIG[method]

    with open(data_file, "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]
    dataset_map = {d["task_id"]: d for d in dataset}

    output_file = output_prefix + f"_{method}.jsonl"
    seen_task_ids = set()

    df = pd.read_csv(fname)

    completion_col = cfg["completion_col"]
    assert completion_col in df.columns, \
        f"Column '{completion_col}' not found in {fname}"

    with open(output_file, "w") as fout:
        for i in range(len(df)):
            task_id = df["task_id"][i] if "task_id" in df.columns else df["id"][i]
            assert task_id in dataset_map, f"task_id {task_id} not found"
            seen_task_ids.add(task_id)

            entry_pt = dataset_map[task_id]["entry_point"]
            prompt = dataset_map[task_id]["prompt"]

            response = prompt + str(df[completion_col][i])
            code_completion = extract_code(response, entry_pt)

            fout.write(json.dumps({
                "task_id": task_id,
                "completion": code_completion,
            }) + "\n")

        # Fill in the missing problems
        missing = set(dataset_map.keys()) - seen_task_ids
        if missing:
            print(f"  ⚠️  {len(missing)} problems missing, filling with 'pass'")
            for tid in sorted(missing):
                fout.write(json.dumps({"task_id": tid, "completion": "    pass"}) + "\n")

    # ✅ Collect the token / timing statistics
    total = len(df)
    stats = {"total": total, "output_tokens": 0, "gen_tokens": 0, "time": 0.0}

    if cfg["output_tokens_col"] in df.columns:
        stats["output_tokens"] = df[cfg["output_tokens_col"]].sum()
    if cfg["gen_tokens_col"] in df.columns:
        stats["gen_tokens"] = df[cfg["gen_tokens_col"]].sum()
    if cfg["time_col"] in df.columns:
        stats["time"] = df[cfg["time_col"]].sum()

    return output_file, stats


def run_eval_for_method(method, fnames, output_fname):
    """Run every CSV file for a single method and aggregate the statistics."""
    import io
    import sys
    import numpy as np
    import re as re2

    print("\n" + "#" * 60)
    print(f"# Evaluating method: {method.upper()}")
    print("#" * 60)

    all_pass1 = []
    all_total = 0
    all_output_tokens = 0
    all_gen_tokens = 0
    all_time = 0.0

    for fname in fnames:
        m = _SEED_RE.search(fname)
        seed_label = f"seed{m.group(1)}" if m else Path(fname).stem

        print(f"--- [{method}] Evaluating: {fname} ---")
        output_file, stats = eval_single_csv(
            fname, f"{output_fname}_{seed_label}", method
        )

        # Capture the pass@1 output
        old_stdout = sys.stdout
        sys.stdout = buffer = io.StringIO()
        entry_point(output_file, k="1", problem_file="data/HumanEval.jsonl")
        output = buffer.getvalue()
        sys.stdout = old_stdout
        print(output.strip())

        # Parse pass@1
        match = re2.search(r"'pass@1':\s*(?:np\.float64\()?([\d.]+)", output)
        pass1 = float(match.group(1)) if match else 0.0
        all_pass1.append(pass1)

        # Aggregate
        n = stats["total"]
        all_total += n
        all_output_tokens += stats["output_tokens"]
        all_gen_tokens += stats["gen_tokens"]
        all_time += stats["time"]

        print(f"  Output tokens: {stats['output_tokens']:.0f} (avg {stats['output_tokens']/max(n,1):.1f})")
        print(f"  Generated tokens: {stats['gen_tokens']:.0f} (avg {stats['gen_tokens']/max(n,1):.1f})")
        print(f"  {method} time:  {stats['time']:.2f}s (avg {stats['time']/max(n,1):.2f}s)")
        print()

    denom = max(all_total, 1)

    print("=" * 60)
    print(f"[{method.upper()}] Summary")
    print(f"Files evaluated: {len(fnames)}")
    print(f"Total questions: {all_total}")
    print("-" * 60)
    print(f"pass@1 per seed: {[f'{p:.4f}' for p in all_pass1]}")
    print(f"pass@1 Mean:     {np.mean(all_pass1):.4f}" if all_pass1 else "pass@1 Mean:     N/A")
    print(f"pass@1 Std:      {np.std(all_pass1):.4f}" if all_pass1 else "pass@1 Std:      N/A")
    print("-" * 60)
    print(f"Output tokens     total: {all_output_tokens:.0f}  avg: {all_output_tokens/denom:.1f}")
    print(f"Generated tokens  total: {all_gen_tokens:.0f}  avg: {all_gen_tokens/denom:.1f}")
    print(f"{method} time (s)   total: {all_time:.2f}  avg: {all_time/denom:.2f}")
    if all_output_tokens > 0:
        print(f"Generated/output ratio:   {all_gen_tokens/all_output_tokens:.2f}x")
    print("=" * 60)

    return {
        "method": method,
        "pass1_list": all_pass1,
        "pass1_mean": float(np.mean(all_pass1)) if all_pass1 else 0.0,
        "pass1_std":  float(np.std(all_pass1))  if all_pass1 else 0.0,
        "total": all_total,
        "output_tokens": all_output_tokens,
        "gen_tokens": all_gen_tokens,
        "time": all_time,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=str)
    parser.add_argument("output_fname", type=str, nargs="?", default=None)
    parser.add_argument(
        "--method", type=str, default="all",
        choices=["std", "naive", "mcmc", "all"],
        help="Methods to evaluate; the default all runs all three",
    )
    args = parser.parse_args()

    folder = Path(args.folder)
    output_fname = args.output_fname if args.output_fname else str(folder / "eval_result")
    fnames = sorted(str(p) for p in folder.glob("*.csv"))

    print(f"Found {len(fnames)} CSV files\n")

    methods = ["std", "naive", "mcmc"] if args.method == "all" else [args.method]

    # Automatically skip methods whose column is missing from the CSV
    if fnames:
        sample_df = pd.read_csv(fnames[0], nrows=1)
        available = [
            m for m in methods
            if METHOD_CONFIG[m]["completion_col"] in sample_df.columns
        ]
        skipped = [m for m in methods if m not in available]
        if skipped:
            print(f"⚠️  Skipped (no matching column in the CSV): {skipped}\n")
        methods = available

    summaries = [run_eval_for_method(m, fnames, output_fname) for m in methods]

    # ✅ Final comparison table of the three methods
    if len(summaries) > 1:
        print("\n" + "*" * 70)
        print("* Method comparison (per-question averages)")
        print("*" * 70)
        print(f"{'method':<8} {'pass@1':>10} {'±std':>8} "
              f"{'out_tok':>12} {'gen_tok':>12} {'time(s)':>10}")
        for s in summaries:
            denom = max(s["total"], 1)
            print(f"{s['method']:<8} "
                  f"{s['pass1_mean']:>10.4f} "
                  f"{s['pass1_std']:>8.4f} "
                  f"{s['output_tokens']/denom:>12.1f} "
                  f"{s['gen_tokens']/denom:>12.1f} "
                  f"{s['time']/denom:>10.2f}")
        print("*" * 70)