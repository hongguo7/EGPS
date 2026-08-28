#!/usr/bin/env bash
# ============================================================================
# Baseline generation on MATH500 (standard T=1.0 and low-temperature T=0.25)
# ============================================================================
# Generates the baselines once; all MCMC experiments reuse them.
#
#   bash scripts/math500/run_baseline.sh
#
# Any parameter can be overridden by an environment variable, e.g.
#   SEED=1 MODEL=phi bash scripts/math500/run_baseline.sh
# Multi-seed sweep on SLURM (SEED falls back to the array index):
#   sbatch --array=0-7 scripts/math500/run_baseline.sh
# ============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."      # -> repository's egps/ directory

MODEL=${MODEL:-qwen_math}
SEED=${SEED:-${SLURM_ARRAY_TASK_ID:-0}}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-}               # set 16384 for Phi-3.5

SAVE_DIR=${SAVE_DIR:-results/baseline/math500/}

python run_baseline_math500.py \
    --model "${MODEL}" \
    --dataset MATH \
    --temperature "${TEMPERATURE:-0.25}" \
    --seed "${SEED}" \
    --cot True \
    --save_str "${SAVE_DIR}"
