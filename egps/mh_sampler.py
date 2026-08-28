import copy
import math
import random

from transformers import AutoTokenizer, PreTrainedTokenizer
from vllm.logprobs import Logprob
import tqdm

from mh_vllm import LLM, SamplingParams

_ACCEPTANCE_THRESHOLD = 1 - 1e-5

# 🆕 Safety margin for the boundary checks (leaves a buffer for the vLLM scheduler, avoiding hitting max_model_len and triggering the v1 scheduler bug)
_SAFETY_MARGIN = 32


class _dummytqdm:

  def __enter__(self):
    return self

  def __exit__(self, exc_type, exc_value, traceback):
    pass

  def update(self, n=1):
    pass

  def set_description(self, desc=None):
    pass


def _copy_sampling_params(
    sampling_params: SamplingParams,
    **kwargs,
) -> SamplingParams:
  new_params = sampling_params.clone()
  for key, value in kwargs.items():
    setattr(new_params, key, value)
  return new_params


class MHLLM:

  def __init__(
      self,
      model: str,
      trust_remote_code: bool = False,
      **vllm_kwargs,
  ):
    self.model_name = model
    self.vllm_kwargs = vllm_kwargs
    self.llm = LLM(model, trust_remote_code=trust_remote_code, **vllm_kwargs)
    self.tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        model,
        trust_remote_code=trust_remote_code,
    )
    # Cache of prompt encoding results, avoids re-encoding the same prompt
    self._prompt_ids_cache: dict[str, list[int]] = {}

    # 🆕 Grab vLLM's max_model_len for the boundary checks
    try:
      self.max_model_len = self.llm.llm_engine.vllm_config.model_config.max_model_len
    except Exception:
      try:
        self.max_model_len = self.llm.llm_engine.model_config.max_model_len
      except Exception:
        self.max_model_len = 4096  # fallback
    print(f"[MHLLM] max_model_len = {self.max_model_len}, "
          f"safety_margin = {_SAFETY_MARGIN}")

  def generate(self, *args, **kwargs):
    return self.llm.generate(*args, **kwargs)

  def _extract_logprobs(
      self,
      logprobs: list[dict[int, Logprob]],
  ) -> list[float]:
    # mh_vllm's gather_logprobs guarantees the sampled token is the first entry of the dict;
    # empirically verified twice, at temp=1.0 and temp=0.25, with MISMATCH=0.
    return [list(logprob.values())[0].logprob for logprob in logprobs]

  def _get_prompt_token_ids(self, prompt: str) -> list[int]:
    """Encode the prompt into token IDs; the result is cached to avoid re-encoding."""
    if prompt not in self._prompt_ids_cache:
      self._prompt_ids_cache[prompt] = self.tokenizer.encode(
          prompt,
          add_special_tokens=False,
      )
    return self._prompt_ids_cache[prompt]

  def _generate_intermediate_prompt(
      self,
      prompt: str,
      proposed_tokens: list[int],
  ) -> dict:
    # Concatenate directly at the token ID level, bypassing decode→retokenize boundary ambiguity
    prompt_ids = self._get_prompt_token_ids(prompt)
    return {"prompt_token_ids": prompt_ids + proposed_tokens}

  def _mh_sample(
      self,
      prompt: str,
      sampling_params: SamplingParams,
      block_size: int = 192,
      max_new_tokens: int = 3_072,
      num_mcmc_steps: int = 10,
  ) -> tuple[str, dict]:
    """Perform Metropolis-Hastings sampling for a single prompt.

    Returns:
        tuple[str, dict]: (generated_text, stats_dict)
          stats_dict contains:
            - "output_tokens": final output token count
            - "generated_tokens": total tokens generated across all calls
            - "block_details": per-block breakdown list
    """
    sampling_params = copy.deepcopy(sampling_params)
    sampling_params.n = 1
    sampling_params.logprobs = 1

    output_tokens = []
    logprob: list[float] = []
    power_logprob: list[float] = []

    # ===== Statistics variables =====
    total_generated_tokens = 0  # Total tokens produced by all generate calls
    block_details = []          # Detailed statistics for each block
    # ====================

    # 🆕 Cache the prompt token length, reused in several places
    prompt_ids_len = len(self._get_prompt_token_ids(prompt))

    # ★ Aligned with the PyTorch reference: exactly max_new_tokens // block_size rounds (= 16)
    assert max_new_tokens % block_size == 0, (
        f"max_new_tokens ({max_new_tokens}) must be divisible by "
        f"block_size ({block_size}) to match PyTorch reference."
    )
    block_steps = max_new_tokens // block_size

    for k in range(0, block_steps):
      # 🆕 Boundary check before the block starts: avoid triggering the vLLM v1 scheduler boundary bug
      total_ctx = prompt_ids_len + len(output_tokens) + block_size + _SAFETY_MARGIN
      if total_ctx > self.max_model_len:
        print(f"\n⚠️  Context approaching max_model_len: "
              f"prompt({prompt_ids_len}) + output({len(output_tokens)}) + "
              f"block({block_size}) + margin({_SAFETY_MARGIN}) "
              f"= {total_ctx} > {self.max_model_len}")
        print(f"   Stopping generation early with "
              f"{len(output_tokens)} tokens kept.\n")
        break

      block_generated = 0  # Tokens generated in the current block (initial generation + all MCMC proposals)

      sampling_params.max_tokens = block_size
      _prompt = self._generate_intermediate_prompt(prompt, output_tokens)
      output = self.llm.generate(
          _prompt,
          sampling_params=sampling_params,
          use_tqdm=False,
      )
      out = output[0].outputs[0]

      # Statistics: initial block generation
      block_generated += len(out.token_ids)

      output_tokens.extend(out.token_ids)
      logprob.extend(self._extract_logprobs(out.logprobs))
      power_logprob.extend(self._extract_logprobs(out.power_logprobs))

      for mcmc_step in range(num_mcmc_steps):
        # 🆕 MCMC step boundary check: avoiding prompt+regen exceeding max_model_len
        if prompt_ids_len + len(output_tokens) + _SAFETY_MARGIN > self.max_model_len:
          print(f"   [MH {mcmc_step + 1:2d}/{num_mcmc_steps}] "
                f"⚠️ context would exceed max_model_len, "
                f"ending MCMC early for this block")
          break

        # ★ Aligned with the PyTorch reference: the idx range includes the last position (relative index [0, L-1], L choices in total)
        idx = random.randint(0, len(output_tokens) - 1)
        mcmc_prompt = self._generate_intermediate_prompt(prompt, output_tokens[:idx])
        sampling_params.max_tokens = len(output_tokens) - idx
        mcmc_output = self.llm.generate(
            mcmc_prompt,
            sampling_params=sampling_params,
            use_tqdm=False,
        )
        out = mcmc_output[0].outputs[0]

        # Statistics: MCMC proposal generation (counted whether or not it is accepted)
        block_generated += len(out.token_ids)

        proposed_logprobs = self._extract_logprobs(out.logprobs)
        proposed_power_logprobs = self._extract_logprobs(out.power_logprobs)

        # Align to the proposal length, avoiding a biased log ratio when the lengths differ
        prop_len = len(out.token_ids)
        curr_logprobs = logprob[idx: idx + prop_len]
        curr_power_logprobs = power_logprob[idx: idx + prop_len]

        # MH acceptance:
        #   log A = α · (prop_pow − curr_pow) + (curr_log − prop_log)
        # where power_logprobs = log p_base (before temperature) and logprobs = log p̃ (after temperature, i.e. the proposal distribution q)
        log_prob_ratio = (sum(curr_logprobs) - sum(proposed_logprobs))
        if sampling_params.alpha == float('inf'):
          log_power_prob_ratio = 0.0
        else:
          log_power_prob_ratio = (
              sum(proposed_power_logprobs) -
              sum(curr_power_logprobs)) * sampling_params.alpha

        try:
          A = math.exp(log_power_prob_ratio + log_prob_ratio)
        except OverflowError:
          A = 1.0

        if A >= _ACCEPTANCE_THRESHOLD or random.random() < A:
          output_tokens = output_tokens[:idx] + list(out.token_ids)
          logprob = logprob[:idx] + proposed_logprobs
          power_logprob = power_logprob[:idx] + proposed_power_logprobs

      # Record the statistics of the current block
      block_output_len = len(output_tokens)
      total_generated_tokens += block_generated

      block_details.append({
          "block_idx": k,
          "block_output_tokens": block_output_len,
          "block_generated_tokens": block_generated,
          "cumulative_generated_tokens": total_generated_tokens,
      })

      # EOS detection: matches PyTorch's `eos in gen` semantics — search for EOS across the whole sequence
      # Once it appears, truncate to the first EOS and stop (stricter; guards against the edge case where EOS appears in the middle of an MCMC proposal)
      if self.tokenizer.eos_token_id in output_tokens:
        eos_idx = output_tokens.index(self.tokenizer.eos_token_id)
        output_tokens = output_tokens[:eos_idx + 1]
        logprob = logprob[:eos_idx + 1]
        power_logprob = power_logprob[:eos_idx + 1]
        print(f"\n✓ EOS reached at position {len(output_tokens)}")
        break

    text = self.tokenizer.decode(
        output_tokens,
        skip_special_tokens=True,
    )

    stats = {
        "output_tokens": len(output_tokens),
        "generated_tokens": total_generated_tokens,
        "block_details": block_details,
    }

    return text, stats

  def mh_sample(
      self,
      prompts: str | list[str],
      sampling_params: SamplingParams,
      block_size: int = 192,
      max_new_tokens: int = 3_072,
      num_mcmc_steps: int = 10,
      use_tqdm: bool = True,
  ) -> str | list[str] | tuple:
    """Generate text using MH sampling.

    When prompts is a single str, returns (text, stats_dict).
    When prompts is a list, returns (list[str], list[stats_dict]).
    """
    # Single prompt: call _mh_sample directly
    if isinstance(prompts, str):
      return self._mh_sample(
          prompts,
          sampling_params,
          block_size,
          max_new_tokens,
          num_mcmc_steps,
      )

    # ===== Batch processing =====
    sampling_params = _copy_sampling_params(
        sampling_params,
        n=1,
        logprobs=1,
    )

    remaining_prompt_idx = list(range(len(prompts)))
    output_tokens = [[] for _ in prompts]
    logprob: list[list[float]] = [[] for _ in prompts]
    power_logprob: list[list[float]] = [[] for _ in prompts]

    # Statistics variables (one set per prompt)
    total_generated_tokens = [0 for _ in prompts]
    block_details = [[] for _ in prompts]

    # 🆕 Pre-cache the token length of each prompt
    prompt_ids_lens = [
        len(self._get_prompt_token_ids(p)) for p in prompts
    ]

    # ★ Aligned with the PyTorch reference: exactly max_new_tokens // block_size rounds
    assert max_new_tokens % block_size == 0, (
        f"max_new_tokens ({max_new_tokens}) must be divisible by "
        f"block_size ({block_size}) to match PyTorch reference."
    )
    block_steps = max_new_tokens // block_size

    _tqdm = tqdm.tqdm if use_tqdm else _dummytqdm
    with _tqdm(
        total=len(remaining_prompt_idx),
        colour='#CBA6F8',
        desc='MH Sampling',
    ) as pbar:
      for k in range(0, block_steps):
        # 🆕 Boundary check before the block starts: drop prompts that exceed the limit
        to_drop = []
        for i in remaining_prompt_idx:
          ctx = (prompt_ids_lens[i] + len(output_tokens[i])
                 + block_size + _SAFETY_MARGIN)
          if ctx > self.max_model_len:
            print(f"\n⚠️  Prompt {i}: context would be {ctx} > "
                  f"max_model_len {self.max_model_len}. "
                  f"Stopping early with {len(output_tokens[i])} tokens kept.")
            to_drop.append(i)
        for i in to_drop:
          remaining_prompt_idx.remove(i)
          pbar.update(1)
        if not remaining_prompt_idx:
          break

        block_generated = {i: 0 for i in remaining_prompt_idx}

        _prompts = [
            self._generate_intermediate_prompt(
                prompts[i],
                output_tokens[i],
            ) for i in remaining_prompt_idx
        ]
        sp_list = [
            _copy_sampling_params(
                sampling_params,
                max_tokens=block_size,
            ) for i in remaining_prompt_idx
        ]

        outputs = self.llm.generate(
            _prompts,
            sampling_params=sp_list,
            use_tqdm=False,
        )
        for batch_idx, i in enumerate(remaining_prompt_idx):
          out = outputs[batch_idx].outputs[0]
          block_generated[i] += len(out.token_ids)
          output_tokens[i].extend(out.token_ids)
          logprob[i].extend(self._extract_logprobs(out.logprobs))
          power_logprob[i].extend(self._extract_logprobs(out.power_logprobs))

        for mcmc_step in range(num_mcmc_steps):
          # 🆕 MCMC step boundary check: only run MCMC on the prompts that still fit
          mcmc_idx = [
              i for i in remaining_prompt_idx
              if prompt_ids_lens[i] + len(output_tokens[i]) + _SAFETY_MARGIN
              <= self.max_model_len
          ]
          if not mcmc_idx:
            # All prompts have hit the boundary; break out of MCMC (the block's initial generation is already done)
            print(f"   [batch MCMC {mcmc_step + 1}/{num_mcmc_steps}] "
                  f"⚠️ all prompts would exceed max_model_len, "
                  f"ending MCMC early for this block")
            break

          # ★ Aligned with the PyTorch reference: idx includes the last position ([0, L-1])
          idx_list = [
              random.randint(0, len(output_tokens[i]) - 1)
              if len(output_tokens[i]) >= 1 else 0
              for i in mcmc_idx
          ]
          mcmc_prompts = [
              self._generate_intermediate_prompt(
                  prompts[i],
                  output_tokens[i][:idx_list[batch_idx]],
              ) for batch_idx, i in enumerate(mcmc_idx)
          ]
          sp_list = [
              _copy_sampling_params(
                  sampling_params,
                  max_tokens=len(output_tokens[i]) - idx_list[batch_idx],
              ) for batch_idx, i in enumerate(mcmc_idx)
          ]
          mcmc_outputs = self.llm.generate(
              mcmc_prompts,
              sampling_params=sp_list,
              use_tqdm=False,
          )
          outs = [out.outputs[0] for out in mcmc_outputs]

          # Count all tokens generated by MCMC proposals (only for prompts participating in MCMC)
          for batch_idx, i in enumerate(mcmc_idx):
            block_generated[i] += len(outs[batch_idx].token_ids)

          proposed_logprobs_list = [
              self._extract_logprobs(outs[batch_idx].logprobs)
              for batch_idx in range(len(mcmc_idx))
          ]
          proposed_power_logprobs_list = [
              self._extract_logprobs(outs[batch_idx].power_logprobs)
              for batch_idx in range(len(mcmc_idx))
          ]

          # Align to the proposal length
          curr_logprobs_list = [
              logprob[i][
                  idx_list[batch_idx]:
                  idx_list[batch_idx] + len(outs[batch_idx].token_ids)
              ]
              for batch_idx, i in enumerate(mcmc_idx)
          ]
          curr_power_logprobs_list = [
              power_logprob[i][
                  idx_list[batch_idx]:
                  idx_list[batch_idx] + len(outs[batch_idx].token_ids)
              ]
              for batch_idx, i in enumerate(mcmc_idx)
          ]

          log_prob_ratios = [
              (sum(curr_logprobs_list[batch_idx]) -
               sum(proposed_logprobs_list[batch_idx]))
              for batch_idx in range(len(mcmc_idx))
          ]
          if sampling_params.alpha == float('inf'):
            log_power_prob_ratios = [0.0 for _ in mcmc_idx]
          else:
            log_power_prob_ratios = [
                (sum(proposed_power_logprobs_list[batch_idx]) -
                 sum(curr_power_logprobs_list[batch_idx])) *
                sampling_params.alpha
                for batch_idx in range(len(mcmc_idx))
            ]

          for batch_idx, i in enumerate(mcmc_idx):
            try:
              A = math.exp(log_power_prob_ratios[batch_idx] +
                           log_prob_ratios[batch_idx])
            except OverflowError:
              A = 1.0
            if A >= _ACCEPTANCE_THRESHOLD or random.random() < A:
              output_tokens[i] = (output_tokens[i][:idx_list[batch_idx]] +
                                  list(outs[batch_idx].token_ids))
              logprob[i] = (logprob[i][:idx_list[batch_idx]] +
                            proposed_logprobs_list[batch_idx])
              power_logprob[i] = (power_logprob[i][:idx_list[batch_idx]] +
                                  proposed_power_logprobs_list[batch_idx])

        # Record the statistics of each block
        for i in remaining_prompt_idx:
          total_generated_tokens[i] += block_generated[i]
          block_details[i].append({
              "block_idx": k,
              "block_output_tokens": len(output_tokens[i]),
              "block_generated_tokens": block_generated[i],
              "cumulative_generated_tokens": total_generated_tokens[i],
          })

        # EOS detection: matches PyTorch's `eos in gen` semantics
        for i in remaining_prompt_idx[:]:
          if self.tokenizer.eos_token_id in output_tokens[i]:
            eos_idx = output_tokens[i].index(self.tokenizer.eos_token_id)
            output_tokens[i] = output_tokens[i][:eos_idx + 1]
            logprob[i] = logprob[i][:eos_idx + 1]
            power_logprob[i] = power_logprob[i][:eos_idx + 1]
            remaining_prompt_idx.remove(i)
            pbar.update(1)

        if not remaining_prompt_idx:
          break

      for i in remaining_prompt_idx:
        pbar.update(1)

    texts = [
        self.tokenizer.decode(
            output_tokens[i],
            skip_special_tokens=True,
        ) for i in range(len(prompts))
    ]

    stats_list = [
        {
            "output_tokens": len(output_tokens[i]),
            "generated_tokens": total_generated_tokens[i],
            "block_details": block_details[i],
        } for i in range(len(prompts))
    ]

    return texts, stats_list