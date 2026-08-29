import pandas as pd
import numpy as np
import argparse
from pathlib import Path
from grader_utils.gpqa_grader import grade_answer, parse_answer_gpqa

def safe_grade(ans, correct_ans):
    try:
        return int(grade_answer(parse_answer_gpqa(ans), correct_ans))
    except Exception:
        return 0


def eval_gpqa(fname):
    print(fname)

    df = pd.read_csv(fname)

    mcmc_correct = 0
    total = len(df)

    std_correct = 0
    naive_correct = 0
    for i in range(total):
        # std_correct += safe_grade(df["std_completion"][i], df["correct_answer"][i])
        # naive_correct += safe_grade(df["naive_completion"][i], df["correct_answer"][i])

        # In the vLLM eval
        # mcmc_text = str(df["question"][i]) + str(df["mcmc_completion"][i])
        # mcmc_correct += safe_grade(mcmc_text, df["correct_answer"][i])
        # mcmc_correct += safe_grade(df["mcmc_completion"][i], df["correct_answer"][i])
        # mcmc_correct += safe_grade((df["mcmc_completion"][i][len(df["question"][i]):]), df["correct_answer"][i])
        mcmc_correct += safe_grade(df["mcmc_completion"][i], df["correct_letter"][i])
        # mcmc_correct += safe_grade((df["mcmc_completion"][i][len(df["question"][i]):]), df["correct_letter"][i])


    std_acc = std_correct / max(total, 1)
    naive_acc = naive_correct / max(total, 1)
    mcmc_acc = mcmc_correct / max(total, 1)
    # std_acc = std_correct / 33
    # naive_acc = naive_correct / 33
    # mcmc_acc = mcmc_correct / 33
    print(f"  total={total:.4f}")
    print(f"  std acc={std_acc:.4f}")
    print(f"  naive acc={naive_acc:.4f}")
    print(f"  mcmc acc={mcmc_acc:.4f}")

    sum_output_tokens = df["mcmc_output_tokens"].sum() if "mcmc_output_tokens" in df.columns else 0
    sum_gen_tokens = df["mcmc_generated_tokens"].sum() if "mcmc_generated_tokens" in df.columns else 0
    sum_mcmc_time = df["mcmc_time_seconds"].sum() if "mcmc_time_seconds" in df.columns else 0.0

    print(f"  [mcmc_output_tokens] sum={sum_output_tokens:.0f}, avg={sum_output_tokens/max(total,1):.1f}")
    print(f"  [mcmc_generated_tokens] sum={sum_gen_tokens:.0f}, avg={sum_gen_tokens/max(total,1):.1f}")
    print(f"  [mcmc_time_seconds] sum={sum_mcmc_time:.2f}, avg={sum_mcmc_time/max(total,1):.2f}")

    return {
        "mcmc_correct": mcmc_correct,
        "total": total,
        "mcmc_acc": mcmc_acc,
        "std_acc": std_acc,
        "naive_acc": naive_acc,
        "sum_output_tokens": sum_output_tokens,
        "sum_gen_tokens": sum_gen_tokens,
        "sum_mcmc_time": sum_mcmc_time,
    }


def gpqa_results(fnames):
    mcmc_total = 0
    total = 0

    all_output_tokens = 0
    all_gen_tokens = 0
    all_mcmc_time = 0.0

    # Per-file accuracies, used to compute the mean and the standard deviation
    per_file_mcmc_acc = []
    per_file_std_acc = []
    per_file_naive_acc = []

    for fname in fnames:
        result = eval_gpqa(fname)
        mcmc_total += result["mcmc_correct"]
        total += result["total"]
        all_output_tokens += result["sum_output_tokens"]
        all_gen_tokens += result["sum_gen_tokens"]
        all_mcmc_time += result["sum_mcmc_time"]

        per_file_mcmc_acc.append(result["mcmc_acc"])
        per_file_std_acc.append(result["std_acc"])
        per_file_naive_acc.append(result["naive_acc"])

    denom = max(total, 1)
    mcmc_acc_overall = mcmc_total / denom

    # Mean and standard deviation across seeds.
    # ddof=0 -> population standard deviation (divide by N), used throughout the paper.
    mcmc_mean = np.mean(per_file_mcmc_acc)
    mcmc_std = np.std(per_file_mcmc_acc, ddof=0) if len(per_file_mcmc_acc) > 1 else 0.0
    std_mean = np.mean(per_file_std_acc)
    std_std = np.std(per_file_std_acc, ddof=0) if len(per_file_std_acc) > 1 else 0.0
    naive_mean = np.mean(per_file_naive_acc)
    naive_std = np.std(per_file_naive_acc, ddof=0) if len(per_file_naive_acc) > 1 else 0.0

    print("\n" + "=" * 60)
    print(f"Files evaluated: {len(fnames)}")
    print(f"Total questions: {total}")
    print("-" * 60)
    print(f"Per-file std accuracies: {[f'{x:.4f}' for x in per_file_std_acc]}")
    print(f"Per-file naive accuracies: {[f'{x:.4f}' for x in per_file_naive_acc]}")
    print(f"Per-file MCMC accuracies: {[f'{x:.4f}' for x in per_file_mcmc_acc]}")
    print("-" * 60)
    print(f"MCMC accuracy (overall):  {mcmc_acc_overall:.4f}")
    print(f"MCMC accuracy (mean±std): {mcmc_mean:.4f} ± {mcmc_std:.4f}  (n={len(per_file_mcmc_acc)})")
    if std_mean > 0:
        print(f"Std  accuracy (mean±std): {std_mean:.4f} ± {std_std:.4f}  (n={len(per_file_std_acc)})")
    if naive_mean > 0:
        print(f"Naive accuracy(mean±std): {naive_mean:.4f} ± {naive_std:.4f}  (n={len(per_file_naive_acc)})")
    print("-" * 60)
    print(f"Output tokens     total: {all_output_tokens:.0f}  avg: {all_output_tokens/denom:.1f}")
    print(f"Generated tokens  total: {all_gen_tokens:.0f}  avg: {all_gen_tokens/denom:.1f}")
    print(f"MCMC time (s)     total: {all_mcmc_time:.2f}  avg: {all_mcmc_time/denom:.2f}")
    print("=" * 60)

    return {
        "mcmc_acc_overall": mcmc_acc_overall,
        "mcmc_acc_mean": mcmc_mean,
        "mcmc_acc_std": mcmc_std,
        "std_acc_mean": std_mean,
        "std_acc_std": std_std,
        "naive_acc_mean": naive_mean,
        "naive_acc_std": naive_std,
        "per_file_mcmc_acc": per_file_mcmc_acc,
        "total_output_tokens": all_output_tokens,
        "total_gen_tokens": all_gen_tokens,
        "total_mcmc_time": all_mcmc_time,
        "avg_output_tokens": all_output_tokens / denom,
        "avg_gen_tokens": all_gen_tokens / denom,
        "avg_mcmc_time": all_mcmc_time / denom,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=str)
    args = parser.parse_args()

    folder = Path(args.folder)
    fnames = sorted(str(p) for p in folder.glob("*.csv"))
    gpqa_results(fnames)