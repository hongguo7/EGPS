#!/usr/bin/env bash
# ============================================================================
# Baseline generation on HumanEval (standard T=1.0 and low-temperature T=0.25)
# ============================================================================
# Generates the baselines once; all MCMC experiments reuse them.
#
#   bash scripts/humaneval/run_baseline.sh
#
# Any parameter can be overridden by an environment variable, e.g.
#   SEED=1 MODEL=phi bash scripts/humaneval/run_baseline.sh
# Multi-seed sweep on SLURM (SEED falls back to the array index):
#   sbatch --array=0-7 scripts/humaneval/run_baseline.sh
# ============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."      # -> repository's egps/ directory

MODEL=${MODEL:-qwen_math}
SEED=${SEED:-${SLURM_ARRAY_TASK_ID:-0}}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-}               # set 16384 for Phi-3.5

SAVE_DIR=${SAVE_DIR:-results/baseline/humaneval/}

python run_baseline_humaneval.py \
    --model "${MODEL}" \
    --dataset HUMANEVAL \
    --temperature "${TEMPERATURE:-0.25}" \
    --seed "${SEED}" \
    --save_str "${SAVE_DIR}"
