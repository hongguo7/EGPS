#!/usr/bin/env bash
# ============================================================================
# Adaptive block-size power sampling on HumanEval (comparison method)
# ============================================================================
# Reproduction of Abdulloh (2025) with the hyper-parameters given in that paper
# (B_min=48, B_max=384, theta=1.8, aggregation=max, N_MCMC=10, alpha=4, tau=1/alpha).
#
#   bash scripts/humaneval/run_adaptive.sh
#
# Any parameter can be overridden by an environment variable, e.g.
#   SEED=1 MODEL=phi bash scripts/humaneval/run_adaptive.sh
# Multi-seed sweep on SLURM (SEED falls back to the array index):
#   sbatch --array=0-7 scripts/humaneval/run_adaptive.sh
# ============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."      # -> repository's egps/ directory

MODEL=${MODEL:-qwen_math}
SEED=${SEED:-${SLURM_ARRAY_TASK_ID:-0}}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-}               # set 16384 for Phi-3.5

SAVE_DIR=${SAVE_DIR:-results/adaptive/humaneval/}

python run_adaptive_humaneval.py \
    --model "${MODEL}" \
    --alpha "${ALPHA:-4.0}" --coupled_temperature \
    --b_min "${B_MIN:-48}" --b_max "${B_MAX:-384}" \
    --uncertainty_threshold "${THETA:-1.8}" \
    --aggregation "${AGGREGATION:-max}" \
    --mcmc_steps "${MCMC_STEPS:-10}" \
    --resample_scope "${RESAMPLE_SCOPE:-global}" \
    --entropy_source "${ENTROPY_SOURCE:-base}" \
    --seed "${SEED}" \
    --save_str "${SAVE_DIR}" \
    ${MAX_MODEL_LEN:+--max_model_len ${MAX_MODEL_LEN}}
