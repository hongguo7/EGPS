# EGPS: Entropy-Guided Power Sampling

Official implementation of [**Sample Where You Struggle: Sharpening Base Model
Reasoning via Entropy-Guided Power Sampling**](https://arxiv.org/abs/2606.09926)
(Guo, Guo, Meinel & Yang, 2026).

EGPS is an inference-time sampling method that draws reasoning traces from the power
distribution `p^α` with MCMC, and uses token-level entropy to decide **where** the
sampling budget is spent.

EGPS builds on the block-wise power sampling of Karan & Du (2025) and adds two
entropy-driven mechanisms:

1. **Selective refinement** — a block is refined with MCMC only when it contains
   high-entropy tokens; confident blocks are committed as generated.
2. **Entropy-guided resampling** — within a refined block, resampling positions are
   drawn near high-entropy clusters (with a short "runway" before each cluster and
   forward-entropy weighting) instead of uniformly.

Both a Metropolis-Hastings (MH) and a Multiple-Try Metropolis (MTM) proposal are
supported, each with global or block-local resampling scope.

This repository also contains the baselines and the comparison method used in the
paper, so every reported number can be reproduced from the same code base.

## Repository layout

```
egps/
├── egps_sampler.py               # EGPS sampler (main experiments)
├── egps_sampler_ablation.py      # EGPS sampler variant used for the appendix ablations
├── mh_sampler.py                 # MH power sampling baseline (Karan & Du, 2025)
├── mtm_sampler.py                # MTM power sampling baseline
├── adaptive_sampler.py           # Adaptive block-size sampling (Abdulloh, 2025) — reproduction
├── mh_vllm/                      # vLLM extensions: exposes pre-temperature logprobs
├── grader_utils/                 # answer parsing and grading (MATH / GPQA / HumanEval)
├── data/                         # MATH500 only — see "Data" below
├── run_egps_{math500,humaneval,gpqa}.py
├── run_egps_ablation_{math500,humaneval,gpqa}.py
├── run_mh_{math500,humaneval,gpqa}.py
├── run_mtm_math500.py
├── run_adaptive_{math500,humaneval,gpqa}.py
├── run_baseline_{math500,humaneval,gpqa}.py
├── eval_{math500,humaneval,gpqa}.py, passk_*.py
└── scripts/{math500,humaneval,gpqa}/*.sh
```

### Why `mh_vllm/`

Power sampling needs, at every position, both the proposal probability (temperature
`1/α`) and the base-model probability (temperature 1). Stock vLLM returns only the
former. `mh_vllm/` subclasses vLLM's sampler, scheduler, worker and output types to
carry a second set of logprobs (`power_logprobs`) computed **before** temperature
scaling, all the way through to `CompletionOutput`.

## Data

Only MATH500 (`egps/data/MATH500.json`) is shipped with this repository. HumanEval and
GPQA Diamond are **not** redistributed here — keeping benchmark items out of scraped
public text reduces the risk of contaminating future training corpora, and GPQA in
particular is distributed under gated access at its authors' request.

Download them yourself into `egps/data/`:

| Dataset | Source | Save as |
|---|---|---|
| HumanEval | [openai/human-eval](https://github.com/openai/human-eval) (`HumanEval.jsonl.gz`) | `egps/data/HumanEval.jsonl` |
| GPQA Diamond | [Idavidrein/gpqa](https://huggingface.co/datasets/Idavidrein/gpqa) (gated) | `egps/data/GPQA.jsonl` |

Both are one JSON object per line. The GPQA runners read the fields `Question`,
`Correct Answer` and `Incorrect Answer 1..3`; the HumanEval runners read `task_id`,
`prompt` and `entry_point`.

## Installation

```bash
conda create -n egps python=3.10 && conda activate egps
pip install -r requirements.txt
```

`mh_vllm/` patches vLLM internals and is version-sensitive; it is developed against
the pinned vLLM version in `requirements.txt`.

## Quick start

```bash
cd egps

# EGPS on MATH500, MTM proposal + local resampling, seed 0
bash scripts/math500/run_egps.sh

# EGPS_G (global resampling) on GPQA with Phi-3.5-mini
CONFIG=3 MODEL=phi MAX_MODEL_LEN=16384 bash scripts/gpqa/run_egps.sh
```

Every script accepts environment-variable overrides (`MODEL`, `SEED`,
`ENTROPY_THRESHOLD`, `ALPHA`, `BLOCK_SIZE`, …) and reads `SLURM_ARRAY_TASK_ID` as the
seed when `SEED` is unset, so a multi-seed sweep is `sbatch --array=0-7 <script>`.

Supported `MODEL` values: `qwen_math` (Qwen2.5-Math-7B, default), `qwen`
(Qwen2.5-7B), `phi` (Phi-3.5-mini-instruct).

## Reproducing the paper

| Experiment | Script |
|---|---|
| EGPS main results | `scripts/{math500,humaneval,gpqa}/run_egps.sh` (`CONFIG=1..4`) |
| MH power sampling baseline | `scripts/{math500,humaneval,gpqa}/run_mh.sh` |
| MTM power sampling baseline | `scripts/math500/run_mtm.sh` |
| Standard / low-temperature baselines | `scripts/{math500,humaneval,gpqa}/run_baseline.sh` |
| Adaptive block-size comparison | `scripts/{math500,humaneval,gpqa}/run_adaptive.sh` |
| Appendix ablations | `scripts/math500/run_egps_ablation.sh` |

`CONFIG` selects the four EGPS variants: `1` MH+global, `2` MH+local,
`3` MTM+global (EGPS_G), `4` MTM+local (EGPS_L).

> **Note on `θ`.** The entropy threshold is a swept hyper-parameter, not a fixed
> constant: the paper reports the accuracy/cost trade-off across a sweep of `θ`
> (typically 0.1–0.8). Set `ENTROPY_THRESHOLD` per run, e.g.
> `for t in 0.1 0.2 0.4 0.8; do ENTROPY_THRESHOLD=$t bash scripts/math500/run_egps.sh; done`.

## Evaluation

Generation and evaluation are separate steps; runners write per-problem CSVs under
`results/`.

```bash
python eval_math500.py   results/egps/math500/qwen_math/outputs/
python eval_gpqa.py      results/egps/gpqa/qwen_math/outputs/
python eval_humaneval.py results/egps/humaneval/qwen_math/outputs/ he_samples
python passk_math500.py  results/egps/math500/qwen_math/outputs/
```

Each `eval_*.py` takes a folder, grades every CSV in it, groups results by seed, and
reports per-seed accuracy together with the mean and population standard deviation.

HumanEval is scored by executing the generated programs against the reference tests
(`grader_utils/he_check.py`), so evaluation is a separate step from generation.

For the adaptive reproduction, `eval_gpqa_adaptive.py` and `eval_humaneval_adaptive.py`
apply the same graders to its output format.

## Acknowledgements

EGPS builds on power sampling as introduced by Karan & Du (2025),
[*Reasoning with Sampling: Your Base Model is Smarter Than You Think*](https://arxiv.org/abs/2510.14901).
We follow their problem formulation and reuse their evaluation harness
(answer parsing, graders, benchmark splits).

Two upstream repositories this work builds on:

- [aakaran/reasoning-with-sampling](https://github.com/aakaran/reasoning-with-sampling) —
  the authors' reference implementation of MH power sampling (PyTorch / HuggingFace).
- [maxzuo/mh-llm](https://github.com/maxzuo/mh-llm) — an independent vLLM
  implementation of MH power sampling. Our `mh_vllm/` extensions, which expose the
  pre-temperature logprobs that power sampling needs, follow this approach.

`adaptive_sampler.py` is our reproduction of Abdulloh (2025), *Uncertainty-Driven
Adaptive Sampling for Resource-Efficient Language Model Inference*, which has no
public implementation; see the file's docstring for the choices we had to make where
the paper is underspecified.

## License

Apache License 2.0 — see [LICENSE](LICENSE).

## Citation

```bibtex
@article{guo2026sample,
  title   = {Sample Where You Struggle: Sharpening Base Model Reasoning via Entropy-Guided Power Sampling},
  author  = {Guo, Hong and Guo, Nianhui and Meinel, Christoph and Yang, Haojin},
  journal = {arXiv preprint arXiv:2606.09926},
  year    = {2026}
}
```
