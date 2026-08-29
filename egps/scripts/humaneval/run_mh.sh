#!/usr/bin/env bash
# ============================================================================
# MH power sampling baseline on HumanEval
# ============================================================================
# Uniform block-wise MH power sampling (Karan & Du, 2025).
#
#   bash scripts/humaneval/run_mh.sh
#
# Any parameter can be overridden by an environment variable, e.g.
#   SEED=1 MODEL=phi bash scripts/humaneval/run_mh.sh
# Multi-seed sweep on SLURM (SEED falls back to the array index):
#   sbatch --array=0-7 scripts/humaneval/run_mh.sh
# ============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."      # -> repository's egps/ directory

MODEL=${MODEL:-qwen_math}
SEED=${SEED:-${SLURM_ARRAY_TASK_ID:-0}}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-}               # set 16384 for Phi-3.5

SAVE_DIR=${SAVE_DIR:-results/mh/humaneval/}

python run_mh_humaneval.py \
    --model "${MODEL}" \
    --dataset HUMANEVAL \
    --alpha "${ALPHA:-4}" \
    --temperature "${TEMPERATURE:-0.25}" \
    --mcmc_steps "${MCMC_STEPS:-10}" \
    --block_size "${BLOCK_SIZE:-192}" \
    --batch_idx "${BATCH_IDX:-0}" \
    --seed "${SEED}" \
    --save_str "${SAVE_DIR}"
