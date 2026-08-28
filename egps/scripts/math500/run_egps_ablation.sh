#!/usr/bin/env bash
# ============================================================================
# EGPS ablations on MATH500 (paper appendix)
# ============================================================================
# The appendix ablations were run with egps_sampler_ablation.py (the variant
# without entropy-guided position selection), driven by run_egps_ablation_math500.py.
# Sweep one dimension at a time:
#   MTM strategy : SELECTION_STRATEGY=weighted|best|greedy
#   entropy thr. : ENTROPY_THRESHOLD=0.1 0.4 0.8 1.2 1.6
#   candidates K : NUM_PROPOSALS=3 5 10
#   MCMC steps   : MCMC_STEPS=5 10 20
#
#   ENTROPY_THRESHOLD=0.4 bash scripts/math500/run_egps_ablation.sh
#
# Any parameter can be overridden by an environment variable, e.g.
#   SEED=1 MODEL=phi bash scripts/math500/run_egps_ablation.sh
# Multi-seed sweep on SLURM (SEED falls back to the array index):
#   sbatch --array=0-7 scripts/math500/run_egps_ablation.sh
# ============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."      # -> repository's egps/ directory

MODEL=${MODEL:-qwen_math}
SEED=${SEED:-${SLURM_ARRAY_TASK_ID:-0}}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-}               # set 16384 for Phi-3.5

SAVE_DIR=${SAVE_DIR:-results/egps_ablation/math500/}
python run_egps_ablation_math500.py \
    --model "${MODEL}" \
    --sampling_mode "${SAMPLING_MODE:-dynamic_mtm}" \
    --lookback_blocks "${LOOKBACK_BLOCKS:-0}" \
    --entropy_threshold "${ENTROPY_THRESHOLD:-0.1}" \
    --block_size "${BLOCK_SIZE:-192}" \
    --mcmc_steps "${MCMC_STEPS:-10}" \
    --num_proposals "${NUM_PROPOSALS:-5}" \
    --selection_strategy "${SELECTION_STRATEGY:-weighted}" \
    --alpha "${ALPHA:-4.0}" \
    --temperature "${TEMPERATURE:-0.25}" \
    --seed "${SEED}" \
    --cot True \
    --save_str "${SAVE_DIR}"
