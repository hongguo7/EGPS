import pandas as pd
import numpy as np
import argparse
from pathlib import Path
from grader_utils.math_grader import grade_answer


def safe_grade(ans, correct_ans):
    try:
        return int(grade_answer(ans, correct_ans))
    except Exception:
        return 0


def eval_math(fname):
    print(fname)
    df = pd.read_csv(fname)
    base_correct = 0
    temp_correct = 0
    mcmc_correct = 0
    total = len(df)

    for i in range(total):
        # base_correct += safe_grade(df["std_answer"][i], df["correct_answer"][i])
        # temp_correct += safe_grade(df["naive_answer"][i], df["correct_answer"][i])
        mcmc_correct += safe_grade(df["mcmc_answer"][i], df["correct_answer"][i])

    # Use this file's own problem count len(df) as the denominator, consistent with the aggregate / mean statistics below.
    # If you really want to always divide by 500 (counting missing problems as wrong), just change max(total, 1) on the line below to 500.
    print(f"MCMC accuracy:  {mcmc_correct / max(total, 1):.3f}")

    # Read by column name, since the position is not fixed
    sum_output_tokens = df["mcmc_output_tokens"].sum() if "mcmc_output_tokens" in df.columns else 0
    sum_gen_tokens = df["mcmc_generated_tokens"].sum() if "mcmc_generated_tokens" in df.columns else 0
    sum_mcmc_time = df["mcmc_time_seconds"].sum() if "mcmc_time_seconds" in df.columns else 0.0

    print(f"  [mcmc_output_tokens] sum={sum_output_tokens:.0f}, avg={sum_output_tokens/max(total,1):.1f}")
    print(f"  [mcmc_generated_tokens] sum={sum_gen_tokens:.0f}, avg={sum_gen_tokens/max(total,1):.1f}")
    print(f"  [mcmc_time_seconds] sum={sum_mcmc_time:.2f}, avg={sum_mcmc_time/max(total,1):.2f}")

    return base_correct, temp_correct, mcmc_correct, total, sum_output_tokens, sum_gen_tokens, sum_mcmc_time


def math_results(fnames):
    base_total = 0
    temp_total = 0
    mcmc_total = 0
    total = 0

    all_output_tokens = 0
    all_gen_tokens = 0
    all_mcmc_time = 0.0

    # Record the accuracy of every seed (every csv file): (filename, accuracy)
    per_seed_acc = []

    for fname in fnames:
        base, temp, mcmc, n, out_tok, gen_tok, mcmc_t = eval_math(fname)

        base_total += base
        temp_total += temp
        mcmc_total += mcmc
        total += n
        all_output_tokens += out_tok
        all_gen_tokens += gen_tok
        all_mcmc_time += mcmc_t

        seed_acc = mcmc / max(n, 1)
        per_seed_acc.append((Path(fname).name, seed_acc))

    denom = max(total, 1)
    base_acc = base_total / denom
    temp_acc = temp_total / denom
    mcmc_acc = mcmc_total / denom

    # Compute the mean and the standard deviation of the per-seed accuracies
    accs = np.array([a for _, a in per_seed_acc], dtype=float)
    acc_mean = float(accs.mean()) if accs.size > 0 else 0.0
    # ddof=0 -> population standard deviation (divide by N), used throughout the paper
    acc_std = float(accs.std(ddof=0)) if accs.size > 1 else 0.0

    print("\n" + "=" * 60)
    print(f"Files evaluated: {len(fnames)}")
    print(f"Total questions: {total}")
    print(f"Base accuracy:  {base_acc:.3f}")
    print(f"Temp accuracy:  {temp_acc:.3f}")
    print(f"MCMC accuracy:  {mcmc_acc:.3f}")
    print("-" * 60)
    print(f"Output tokens     total: {all_output_tokens:.0f}  avg: {all_output_tokens/denom:.1f}")
    print(f"Generated tokens  total: {all_gen_tokens:.0f}  avg: {all_gen_tokens/denom:.1f}")
    print(f"MCMC time (s)     total: {all_mcmc_time:.2f}  avg: {all_mcmc_time/denom:.2f}")
    print("-" * 60)
    seed_acc_strs = [f"{a:.4f}" for _, a in per_seed_acc]
    print(f"Per-seed accuracy: {seed_acc_strs}")
    print(f"Accuracy mean:             {acc_mean:.4f}")
    print(f"Accuracy std (ddof=0):     {acc_std:.4f}")
    print("=" * 60)

    return {
        "base_acc": base_acc,
        "temp_acc": temp_acc,
        "mcmc_acc": mcmc_acc,
        "total_output_tokens": all_output_tokens,
        "total_gen_tokens": all_gen_tokens,
        "total_mcmc_time": all_mcmc_time,
        "avg_output_tokens": all_output_tokens / denom,
        "avg_gen_tokens": all_gen_tokens / denom,
        "avg_mcmc_time": all_mcmc_time / denom,
        "per_seed_acc": per_seed_acc,
        "acc_mean": acc_mean,
        "acc_std": acc_std,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=str)
    args = parser.parse_args()

    folder = Path(args.folder)
    fnames = sorted(str(p) for p in folder.glob("*.csv"))
    math_results(fnames)