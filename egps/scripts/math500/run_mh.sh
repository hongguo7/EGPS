#!/usr/bin/env bash
# ============================================================================
# MH power sampling baseline on MATH500
# ============================================================================
# Uniform block-wise MH power sampling (Karan & Du, 2025).
#
#   bash scripts/math500/run_mh.sh
#
# Any parameter can be overridden by an environment variable, e.g.
#   SEED=1 MODEL=phi bash scripts/math500/run_mh.sh
# Multi-seed sweep on SLURM (SEED falls back to the array index):
#   sbatch --array=0-7 scripts/math500/run_mh.sh
# ============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."      # -> repository's egps/ directory

MODEL=${MODEL:-qwen_math}
SEED=${SEED:-${SLURM_ARRAY_TASK_ID:-0}}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-}               # set 16384 for Phi-3.5

SAVE_DIR=${SAVE_DIR:-results/mh/math500/}

python run_mh_math500.py \
    --model "${MODEL}" \
    --dataset MATH \
    --alpha "${ALPHA:-4}" \
    --temperature "${TEMPERATURE:-0.25}" \
    --mcmc_steps "${MCMC_STEPS:-10}" \
    --block_size "${BLOCK_SIZE:-192}" \
    --batch_idx "${BATCH_IDX:-0}" \
    --seed "${SEED}" \
    --cot True \
    --save_str "${SAVE_DIR}"
