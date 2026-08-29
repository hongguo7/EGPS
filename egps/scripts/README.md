# Run scripts

One script per (dataset, method). All scripts:

* `cd` to the repository's `egps/` directory themselves — run them from anywhere;
* take every parameter from an environment variable with a documented default, so
  nothing needs to be edited to change a setting;
* use `SLURM_ARRAY_TASK_ID` as the seed when `SEED` is unset, so a multi-seed sweep is
  `sbatch --array=0-7 <script>`;
* contain no cluster-specific paths or module loads.

```
scripts/
├── math500/    run_egps.sh  run_egps_ablation.sh  run_mh.sh  run_mtm.sh  run_adaptive.sh  run_baseline.sh
├── humaneval/  run_egps.sh  run_mh.sh  run_adaptive.sh  run_baseline.sh
└── gpqa/       run_egps.sh  run_mh.sh  run_adaptive.sh  run_baseline.sh
```

## Common variables

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | `qwen_math` | `qwen_math` / `qwen` / `phi` |
| `SEED` | `$SLURM_ARRAY_TASK_ID`, else `0` | random seed |
| `MAX_MODEL_LEN` | unset | vLLM context limit; set `16384` for Phi-3.5 |
| `SAVE_DIR` | `results/<method>/<dataset>/` | output root |
| `ALPHA` / `TEMPERATURE` | `4.0` / `0.25` | power exponent, proposal temperature (`1/α`) |
| `BLOCK_SIZE` / `MCMC_STEPS` | `192` / `10` | block length, MCMC steps per block |

## EGPS-specific

`CONFIG` selects the four variants:

| `CONFIG` | Proposal | Resampling scope | Name in paper |
|---|---|---|---|
| 1 | MH | global | — |
| 2 | MH | block-local | — |
| 3 | MTM | global | EGPS_G |
| 4 (default) | MTM | block-local | EGPS_L |

`ENTROPY_THRESHOLD` (θ) is a **swept** hyper-parameter, not a fixed constant — the
paper reports the accuracy/cost trade-off across the sweep (typically 0.1–0.8). The
scripts default to `0.1`; set it per run:

```bash
for t in 0.1 0.2 0.4 0.8; do ENTROPY_THRESHOLD=$t bash scripts/math500/run_egps.sh; done
```

Other knobs: `NUM_PROPOSALS` (K, MTM only), `SELECTION_STRATEGY`
(`weighted` / `best` / `greedy`), `ENTROPY_PADDING` (resampling runway).

## Examples

```bash
bash scripts/math500/run_egps.sh                                  # EGPS_L, MATH500, seed 0
CONFIG=3 ENTROPY_THRESHOLD=0.4 bash scripts/math500/run_egps.sh   # EGPS_G, θ=0.4
MODEL=phi MAX_MODEL_LEN=16384 bash scripts/gpqa/run_egps.sh       # Phi-3.5 on GPQA
sbatch --array=0-7 scripts/humaneval/run_egps.sh                  # 8 seeds
NUM_PROPOSALS=10 bash scripts/math500/run_egps_ablation.sh        # K ablation
```
