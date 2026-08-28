#!/usr/bin/env bash
# ============================================================================
# EGPS on MATH500 (main experiments)
# ============================================================================
# The four configurations reported in the paper, selected with CONFIG:
#   CONFIG=1  MH  proposal + global resampling
#   CONFIG=2  MH  proposal + block-local resampling
#   CONFIG=3  MTM proposal + global resampling        (EGPS_G)
#   CONFIG=4  MTM proposal + block-local resampling   (EGPS_L, default)
#
#   bash scripts/math500/run_egps.sh
#   CONFIG=3 ENTROPY_THRESHOLD=0.4 bash scripts/math500/run_egps.sh
#
# Any parameter can be overridden by an environment variable, e.g.
#   SEED=1 MODEL=phi bash scripts/math500/run_egps.sh
# Multi-seed sweep on SLURM (SEED falls back to the array index):
#   sbatch --array=0-7 scripts/math500/run_egps.sh
# ============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."      # -> repository's egps/ directory

MODEL=${MODEL:-qwen_math}
SEED=${SEED:-${SLURM_ARRAY_TASK_ID:-0}}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-}               # set 16384 for Phi-3.5

CONFIG=${CONFIG:-4}
case ${CONFIG} in
  1) SAMPLING_MODE=dynamic_mh;  LOOKBACK_BLOCKS=9999; DESC="MH + global"  ;;
  2) SAMPLING_MODE=dynamic_mh;  LOOKBACK_BLOCKS=0;    DESC="MH + local"   ;;
  3) SAMPLING_MODE=dynamic_mtm; LOOKBACK_BLOCKS=9999; DESC="MTM + global (EGPS_G)" ;;
  4) SAMPLING_MODE=dynamic_mtm; LOOKBACK_BLOCKS=0;    DESC="MTM + local (EGPS_L)"  ;;
  *) echo "Unknown CONFIG=${CONFIG} (expected 1-4)"; exit 1 ;;
esac

# Entropy threshold. The paper sweeps this rather than fixing one value; the
# accuracy/cost trade-off is reported across the sweep. Typical range: 0.1-0.8.
ENTROPY_THRESHOLD=${ENTROPY_THRESHOLD:-0.1}

BLOCK_SIZE=${BLOCK_SIZE:-192}
MCMC_STEPS=${MCMC_STEPS:-10}
ALPHA=${ALPHA:-4.0}
TEMPERATURE=${TEMPERATURE:-0.25}
NUM_PROPOSALS=${NUM_PROPOSALS:-5}
SELECTION_STRATEGY=${SELECTION_STRATEGY:-weighted}
ENTROPY_PADDING=${ENTROPY_PADDING:-8}
SAVE_DIR=${SAVE_DIR:-results/egps/math500/}

echo "EGPS | MATH500 | ${DESC} | model=${MODEL} theta=${ENTROPY_THRESHOLD} seed=${SEED}"

python run_egps_math500.py \
    --model "${MODEL}" \
    --sampling_mode "${SAMPLING_MODE}" \
    --lookback_blocks "${LOOKBACK_BLOCKS}" \
    --entropy_threshold "${ENTROPY_THRESHOLD}" \
    --entropy_padding "${ENTROPY_PADDING}" \
    --block_size "${BLOCK_SIZE}" \
    --mcmc_steps "${MCMC_STEPS}" \
    --num_proposals "${NUM_PROPOSALS}" \
    --selection_strategy "${SELECTION_STRATEGY}" \
    --alpha "${ALPHA}" \
    --temperature "${TEMPERATURE}" \
    --seed "${SEED}" \
    --cot True \
    --save_str "${SAVE_DIR}" \
    ${MAX_MODEL_LEN:+--max_model_len ${MAX_MODEL_LEN}}
