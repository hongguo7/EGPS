"""
Offline re-grading of GPQA adaptive results under both conventions.

Usage:
    python eval_gpqa_adaptive.py results/adaptive/gpqa/phi/outputs/xxx.csv [more.csv ...]
    python eval_gpqa_adaptive.py results/adaptive/gpqa/phi/outputs/   # directory = merge all csv

The two conventions:
  strict  — \\boxed{} extraction (parse_utils.parse_answer) + backward
            character scan for A-D (same as the grading built into
            run_egps_gpqa / the adaptive runner; on our reproduced phi baseline
            it agrees with Base/Low-Temp in Table 1 of the paper)
  lenient — the parse_answer_gpqa of the original reasoning-with-sampling:
            take the last word-boundary match of \\b(A|B|C|D)\\b over the whole
            text; \\boxed{} is not required

The CSV must contain the columns: mcmc_completion, correct_letter (the output
format of the adaptive runner).
Partial result CSVs from incremental writes can also be graded directly.
"""

import re
import sys
import os
import glob

import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)


def parse_answer_gpqa_lenient(pred):
    """The parse_answer_gpqa of the original reasoning-with-sampling (a line-by-line equivalent copy)"""
    pred = str(pred)
    pred = pred.replace("ки", "")
    pred = pred.strip("\n").rstrip(".").rstrip("/").strip(" ").lstrip(":")
    tmp = re.findall(r"\b(A|B|C|D)\b", pred.upper())
    if tmp:
        pred = tmp
    else:
        pred = [pred.strip().strip(".")]
    pred = pred[-1]
    return pred.rstrip(".").rstrip("/")


def lenient_grade(completion, gold):
    return int(parse_answer_gpqa_lenient(completion) == str(gold).strip().upper())


def strict_grade(completion, gold):
    from grader_utils.parse_utils import parse_answer
    p = parse_answer(str(completion))
    if p is None:
        return 0, None
    for ch in reversed(str(p).strip().upper()):
        if ch in "ABCD":
            return int(ch == gold), p
    return 0, p


def eval_file(fname):
    df = pd.read_csv(fname)
    n = len(df)
    s_ok = l_ok = none_parse = 0
    for comp, gold in zip(df["mcmc_completion"], df["correct_letter"]):
        s, parsed = strict_grade(comp, gold)
        if parsed is None:
            none_parse += 1
        s_ok += s
        l_ok += lenient_grade(comp, gold)
    return n, s_ok, l_ok, none_parse


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)

    files = []
    for a in args:
        if os.path.isdir(a):
            files.extend(sorted(glob.glob(os.path.join(a, "*.csv"))))
        else:
            files.append(a)

    N = S = L = NP = 0
    for f in files:
        n, s, l, np_ = eval_file(f)
        N += n; S += s; L += l; NP += np_
        print(f"{os.path.basename(f)}")
        print(f"  n={n}  strict={s}/{n}={s/max(n,1)*100:.1f}%  "
              f"lenient={l}/{n}={l/max(n,1)*100:.1f}%  none_parse={np_} ({np_/max(n,1)*100:.0f}%)")

    if len(files) > 1:
        print("=" * 60)
        print(f"MERGED: n={N}")
        print(f"  strict  = {S}/{N} = {S/max(N,1)*100:.2f}%")
        print(f"  lenient = {L}/{N} = {L/max(N,1)*100:.2f}%")
        print(f"  none_parse = {NP} ({NP/max(N,1)*100:.1f}%)")
    print("\nReference (paper Table 1, Phi GPQA): Base 27.3 / Low-T 29.3 / Uniform 36.4 / Adaptive 37.2")
