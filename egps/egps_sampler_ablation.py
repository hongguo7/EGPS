"""
vLLM-based MH/MTM sampler (semi-global sampling + dynamic entropy trigger)
🔧 Fixed-block version: generate 128 tokens at a time, check for high entropy, then run MTM
🔭 Semi-global sampling: the resample range spans (block_start - lookback_blocks * block_size) to the end
   lookback_blocks=0 → local sampling (original version)
   lookback_blocks=9999 → global sampling
🔗 Coupled temperature: when coupled_temperature=True, τ = 1/α
   🆕 when coupled_temperature=True, τ = 1/α_t (proposal matches the target's effective temperature)
      when coupled_temperature=False, τ stays fixed (original behavior)

Fix log:
  1. proposal ratio sign fix: log_prob_ratio = sum(curr) - sum(prop)
  3. α range constraint: α_min defaults to ≥ 1.5 to keep the sharpening direction correct
  4. lookback_blocks is passed in from outside (no longer a hard-coded constant)
  5. ✅ _generate_intermediate_prompt now concatenates token IDs, avoiding decode→retokenize ambiguity
  6. ✅ added the _prompt_ids_cache cache to avoid re-encoding
  7. ✅ added token generation statistics (output tokens vs. tokens actually generated)
  8. ✅ OverflowError consistently falls back to A = 1.0 (avoids MTM's NaN issue)
  9. ✅ new coupled_temperature mode: τ_t = 1/α_t, so the proposal matches the target's effective temperature
  10. 🆕 max_model_len boundary check: avoids triggering the vLLM v1 scheduler boundary bug
"""

import copy
import math
import random

import torch
from transformers import AutoTokenizer, PreTrainedTokenizer
import tqdm

from mh_vllm import LLM, SamplingParams

_ACCEPTANCE_THRESHOLD = 1 - 1e-5

# 🆕 Safety margin for the boundary check (buffer for the vLLM scheduler, so we never hit max_model_len and trigger the bug)
_SAFETY_MARGIN = 32

# ─── Dummy tqdm ─────────────────────────────────────────────────────────────

class _dummytqdm:
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc_value, traceback):
        pass
    def update(self, n=1):
        pass
    def set_description(self, desc=None):
        pass


# ─── Main Class ─────────────────────────────────────────────────────────────

class EGPSSampler:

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
            model, trust_remote_code=trust_remote_code,
        )
        # ✅ Fix: cache prompt encode results to avoid re-encoding the same prompt
        self._prompt_ids_cache: dict[str, list[int]] = {}

        # 🆕 Grab vLLM's max_model_len for the boundary check
        try:
            self.max_model_len = self.llm.llm_engine.vllm_config.model_config.max_model_len
        except Exception:
            try:
                self.max_model_len = self.llm.llm_engine.model_config.max_model_len
            except Exception:
                self.max_model_len = 4096  # fallback
        print(f"[MHLLM] max_model_len = {self.max_model_len}, safety_margin = {_SAFETY_MARGIN}")

    def generate(self, *args, **kwargs):
        return self.llm.generate(*args, **kwargs)

    def _extract_logprobs(self, logprobs):
        return [list(logprob.values())[0].logprob for logprob in logprobs]

    def _calculate_token_entropy(self, logprobs_dict):
        logprobs = torch.tensor([lp.logprob for lp in logprobs_dict.values()])
        probs = torch.exp(logprobs)
        return float(-torch.sum(probs * logprobs).item())

    def _extract_entropies(self, logprobs):
        return [self._calculate_token_entropy(lp_dict) for lp_dict in logprobs]

    # ✅ Fix: cache the prompt token IDs
    def _get_prompt_token_ids(self, prompt: str) -> list[int]:
        """Encode the prompt into token IDs; cache the result to avoid re-encoding."""
        if prompt not in self._prompt_ids_cache:
            self._prompt_ids_cache[prompt] = self.tokenizer.encode(
                prompt,
                add_special_tokens=False,
            )
        return self._prompt_ids_cache[prompt]

    # ✅ Fix: concatenate directly at the token ID level, bypassing decode→retokenize boundary ambiguity
    def _generate_intermediate_prompt(self, prompt, proposed_tokens):
        prompt_ids = self._get_prompt_token_ids(prompt)
        return {"prompt_token_ids": prompt_ids + proposed_tokens}

    def _select_proposal(self, proposals, A_list, strategy, num_proposals):
        if strategy == 'weighted':
            total_A = sum(A_list)
            if total_A > 0 and not math.isinf(total_A):
                probs = [A / total_A for A in A_list]
            else:
                probs = [1.0 / num_proposals] * num_proposals
            selected_idx = random.choices(range(num_proposals), weights=probs)[0]
            sum_proposal = sum(A_list)
            sum_reference = sum(A_list) - A_list[selected_idx] + 1.0
            A_mtm = min(1.0, sum_proposal / sum_reference)
        elif strategy == 'best':
            selected_idx = A_list.index(max(A_list))
            sum_proposal = sum(A_list)
            sum_reference = sum(A_list) - A_list[selected_idx] + 1.0
            A_mtm = min(1.0, sum_proposal / sum_reference)
        elif strategy == 'greedy':
            selected_idx = A_list.index(max(A_list))
            A_mtm = A_list[selected_idx]
        else:
            raise ValueError(f"Unknown selection strategy: {strategy}")
        return proposals[selected_idx], A_mtm

    # ─── Core Sampling Method ───────────────────────────────────────────────

    def _mh_sample_dynamic(
            self,
            prompt: str,
            sampling_params: SamplingParams,
            block_size: int = 192,
            max_new_tokens: int = 3_072,
            num_mcmc_steps: int = 10,
            entropy_threshold: float = 0.5,
            use_mtm: bool = False,
            num_proposals: int = 5,
            selection_strategy: str = 'weighted',
            lookback_blocks: int = 0,
            coupled_temperature: bool = False,
            return_metadata: bool = False,
    ) -> dict | str:
        sampling_params = copy.deepcopy(sampling_params)
        sampling_params.logprobs = max(sampling_params.logprobs or 10, 10)

        # ─── Save the original parameters ───
        alpha = sampling_params.alpha
        original_temperature = sampling_params.temperature

        output_tokens = []
        logprob: list[float] = []
        power_logprob: list[float] = []
        token_entropies: list[float] = []

        # ✅ New: statistics
        total_generated_tokens = 0
        total_generated = 0
        attempts = 0
        acceptances = 0
        blocks_refined = 0
        block_idx = 0

        # ─── Print the sampling overview ───
        method = "Dynamic MTM" if use_mtm else "Dynamic MH"
        # ✅ New: show coupled temperature info
        if coupled_temperature:
            temp_str = f"τ=1/α={1.0/alpha:.4f}"
        else:
            temp_str = f"τ={original_temperature:.4f} (FIXED)"
        lookback_str = (f"GLOBAL" if lookback_blocks >= 9999
                        else f"lookback={lookback_blocks} blocks ({lookback_blocks * block_size} tok)")
        print(f"\n{'═' * 76}")
        print(f"🚀 {method} Sampling Start  [🔭 {lookback_str}]")
        print(f"   α={alpha:.4f}  {temp_str}  "
              f"entropy_threshold={entropy_threshold}")
        print(f"   block_size={block_size}  mcmc_steps={num_mcmc_steps}  "
              f"max_tokens={max_new_tokens}")
        if coupled_temperature:
            print(f"   🔗 Coupled temperature: τ_t = 1/α_t")
        if use_mtm:
            print(f"   K={num_proposals}  strategy={selection_strategy}")
        print(f"{'═' * 76}")

        while total_generated < max_new_tokens:
            remaining = max_new_tokens - total_generated
            gen_len = min(block_size, remaining)
            block_start = total_generated

            # 🆕 Boundary check: avoid triggering the vLLM max_model_len boundary bug
            prompt_ids_len = len(self._get_prompt_token_ids(prompt))
            total_ctx = prompt_ids_len + total_generated + gen_len + _SAFETY_MARGIN
            if total_ctx > self.max_model_len:
                print(f"\n⚠️  Context approaching max_model_len: "
                      f"prompt({prompt_ids_len}) + output({total_generated}) + "
                      f"block({gen_len}) + margin({_SAFETY_MARGIN}) = {total_ctx} > {self.max_model_len}")
                print(f"   Stopping generation early with {total_generated} tokens kept.\n")
                break

            # ─── Initial generation: use α and the matching τ ───
            sampling_params.max_tokens = gen_len
            sampling_params.n = 1
            sampling_params.alpha = alpha
            # ✅ The initial generation also uses coupled temperature (if enabled)
            sampling_params.temperature = (1.0 / alpha) if coupled_temperature else original_temperature

            # ✅ Fix: concatenate at the token ID level
            _prompt = self._generate_intermediate_prompt(prompt, output_tokens)
            output = self.llm.generate(_prompt, sampling_params=sampling_params, use_tqdm=False)
            out = output[0].outputs[0]

            new_tokens = out.token_ids
            new_logprobs = self._extract_logprobs(out.logprobs)
            new_power_logprobs = self._extract_logprobs(out.power_logprobs)
            new_entropies = self._extract_entropies(out.logprobs)

            # ✅ New: count tokens from the initial generation
            total_generated_tokens += len(new_tokens)

            output_tokens.extend(new_tokens)
            logprob.extend(new_logprobs)
            power_logprob.extend(new_power_logprobs)
            token_entropies.extend(new_entropies)

            block_end = len(output_tokens)
            total_generated = block_end

            has_high_entropy = any(e > entropy_threshold for e in new_entropies)
            max_ent = max(new_entropies) if new_entropies else 0.0
            avg_ent = sum(new_entropies) / len(new_entropies) if new_entropies else 0.0
            high_count = sum(1 for e in new_entropies if e > entropy_threshold)

            if not has_high_entropy:
                print(f"\n   ⏭️  Block {block_idx} [{block_start}:{block_end}] "
                      f"max_H={max_ent:.4f} < {entropy_threshold} → SKIP")

            if has_high_entropy:
                blocks_refined += 1

                # Compute the resample range
                lookback_start = max(0, block_start - lookback_blocks * block_size)

                print(f"\n{'─' * 76}")
                print(f"📦 Block {block_idx} | tokens [{block_start}:{block_end}] "
                      f"| len={block_end - block_start}  "
                      f"| 🔭 resample range: [{lookback_start}:{block_end}]")
                print(f"   Entropy: avg={avg_ent:.4f}  max={max_ent:.4f}  "
                      f"| {high_count}/{len(new_entropies)} tokens > {entropy_threshold}")
                print(f"{'─' * 76}")

                old_tokens_snapshot = list(output_tokens)

                if use_mtm:
                    result = self._refine_block_mtm(
                        prompt=prompt, output_tokens=output_tokens,
                        logprob=logprob, power_logprob=power_logprob,
                        token_entropies=token_entropies,
                        lookback_start=lookback_start,
                        sampling_params=sampling_params,
                        num_mcmc_steps=num_mcmc_steps,
                        num_proposals=num_proposals,
                        selection_strategy=selection_strategy,
                        original_temperature=original_temperature,
                        coupled_temperature=coupled_temperature,
                    )
                else:
                    result = self._refine_block_mh(
                        prompt=prompt, output_tokens=output_tokens,
                        logprob=logprob, power_logprob=power_logprob,
                        token_entropies=token_entropies,
                        lookback_start=lookback_start,
                        sampling_params=sampling_params,
                        num_mcmc_steps=num_mcmc_steps,
                        original_temperature=original_temperature,
                        coupled_temperature=coupled_temperature,
                    )

                output_tokens = result['output_tokens']
                logprob = result['logprob']
                power_logprob = result['power_logprob']
                token_entropies = result['token_entropies']
                attempts += num_mcmc_steps
                acceptances += result['acceptances']
                # ✅ New: accumulate tokens generated during the refinement phase
                total_generated_tokens += result['generated_tokens']

                rate = result['acceptances'] / num_mcmc_steps if num_mcmc_steps > 0 else 0.0
                changed = (old_tokens_snapshot != output_tokens)

                old_text = self.tokenizer.decode(old_tokens_snapshot[block_start:], skip_special_tokens=True)
                new_text = self.tokenizer.decode(output_tokens[block_start:], skip_special_tokens=True)
                max_show = 150
                old_show = old_text[:max_show] + ("..." if len(old_text) > max_show else "")
                new_show = new_text[:max_show] + ("..." if len(new_text) > max_show else "")

                print(f"\n   📊 Block {block_idx} Summary: "
                      f"{result['acceptances']}/{num_mcmc_steps} accepted ({rate:.1%}) "
                      f"| {'📝 CHANGED' if changed else '— UNCHANGED'}")
                if changed:
                    print(f"   ┌─ Before: {old_show}")
                    print(f"   └─ After:  {new_show}")
                print()

                total_generated = len(output_tokens)

            block_idx += 1

            if output_tokens and output_tokens[-1] == self.tokenizer.eos_token_id:
                break

        # ─── Restore the original parameters ───
        sampling_params.alpha = alpha
        sampling_params.temperature = original_temperature

        text = self.tokenizer.decode(output_tokens, skip_special_tokens=True)

        acceptance_ratio = acceptances / attempts if attempts > 0 else 0.0
        print(f"{'═' * 76}")
        print(f"🏁 Sampling Complete  [🔭 {lookback_str}]")
        print(f"   Total blocks: {block_idx}  |  Refined: {blocks_refined}")
        print(f"   MCMC steps: {attempts}  |  Accepted: {acceptances} ({acceptance_ratio:.1%})")
        print(f"   Output: {len(output_tokens)} tokens  |  Generated: {total_generated_tokens} tokens  "
              f"|  {temp_str}")
        if len(output_tokens) > 0:
            print(f"   Gen/Output ratio: {total_generated_tokens / len(output_tokens):.2f}x")
        print(f"{'═' * 76}\n")

        if return_metadata:
            return {
                'text': text, 'tokens': output_tokens,
                'total_blocks_refined': blocks_refined,
                'total_attempts': attempts, 'total_acceptances': acceptances,
                'acceptance_ratio': acceptance_ratio,
                'coupled_temperature': coupled_temperature,
                'lookback_blocks': lookback_blocks,
                # ✅ New: token statistics
                'output_tokens': len(output_tokens),
                'generated_tokens': total_generated_tokens,
            }
        else:
            return text

    # ─── MH Refinement (Semi-global) ──────────────────────────────────────

    def _refine_block_mh(
            self, prompt, output_tokens, logprob, power_logprob,
            token_entropies, lookback_start, sampling_params,
            num_mcmc_steps,
            original_temperature=0.25,
            coupled_temperature=False,
    ):
        acceptances = 0
        generated_tokens = 0  # ✅ New: count tokens generated by this refinement
        for step in range(num_mcmc_steps):
            if len(output_tokens) <= 1:
                break

            # 🆕 MCMC step boundary check: keep prompt+regen from exceeding max_model_len
            prompt_ids_len = len(self._get_prompt_token_ids(prompt))
            if prompt_ids_len + len(output_tokens) + _SAFETY_MARGIN > self.max_model_len:
                print(f"   [ MH {step + 1:2d}/{num_mcmc_steps}] "
                      f"⚠️ context would exceed max_model_len, ending refinement early")
                break

            alpha_t = sampling_params.alpha

            # ✅ Core change: coupled temperature → τ_t = 1/α_t
            if coupled_temperature:
                tau_t = 1.0 / alpha_t
                sampling_params.temperature = tau_t
            else:
                tau_t = original_temperature
                sampling_params.temperature = original_temperature

            # 🔭 Semi-global sampling: [lookback_start, len-2]
            resample_pos = random.randint(
                lookback_start, len(output_tokens) - 2
            )

            # ✅ Fix: concatenate at the token ID level
            mcmc_prompt = self._generate_intermediate_prompt(prompt, output_tokens[:resample_pos])
            sampling_params.max_tokens = len(output_tokens) - resample_pos
            sampling_params.n = 1

            mcmc_output = self.llm.generate(mcmc_prompt, sampling_params=sampling_params, use_tqdm=False)
            out = mcmc_output[0].outputs[0]

            prop_tokens = out.token_ids
            prop_logprobs = self._extract_logprobs(out.logprobs)
            prop_power_logprobs = self._extract_logprobs(out.power_logprobs)
            prop_entropies = self._extract_entropies(out.logprobs)

            # ✅ New: count generated tokens (whether accepted or not)
            generated_tokens += len(prop_tokens)

            # ✅ Fix: align to the proposal length
            prop_len = len(prop_tokens)
            curr_logprobs = logprob[resample_pos: resample_pos + prop_len]
            curr_power_logprobs = power_logprob[resample_pos: resample_pos + prop_len]

            # ─── Corrected acceptance rate formula ───
            log_prob_ratio = sum(curr_logprobs) - sum(prop_logprobs)
            current_alpha = sampling_params.alpha
            if current_alpha == float('inf'):
                log_power_prob_ratio = 0.0
            else:
                log_power_prob_ratio = (
                    sum(prop_power_logprobs) - sum(curr_power_logprobs)
                ) * current_alpha

            try:
                A = math.exp(log_power_prob_ratio + log_prob_ratio)
            except OverflowError:
                A = 1.0  # ✅ Consistently use 1.0 to avoid inf issues

            accepted = A >= _ACCEPTANCE_THRESHOLD or random.random() < A

            # ─── Print ───
            status = "✅ ACCEPT" if accepted else "❌ REJECT"
            A_show = min(A, 9999.99)
            regen_len = len(output_tokens) - resample_pos
            print(f"   [ MH {step + 1:2d}/{num_mcmc_steps}] "
                  f"α={alpha_t:.4f}  τ={tau_t:.4f}  "
                  f"resample@{resample_pos:4d} (regen {regen_len} tok)  "
                  f"A={A_show:9.4f}  {status}")

            if accepted:
                acceptances += 1
                output_tokens = output_tokens[:resample_pos] + list(prop_tokens)
                logprob = logprob[:resample_pos] + prop_logprobs
                power_logprob = power_logprob[:resample_pos] + prop_power_logprobs
                token_entropies = token_entropies[:resample_pos] + prop_entropies

        sampling_params.temperature = original_temperature

        return {
            'output_tokens': output_tokens, 'logprob': logprob,
            'power_logprob': power_logprob, 'token_entropies': token_entropies,
            'acceptances': acceptances,
            'generated_tokens': generated_tokens,  # ✅ New
        }

    # ─── MTM Refinement (Semi-global) ─────────────────────────────────────

    def _refine_block_mtm(
            self, prompt, output_tokens, logprob, power_logprob,
            token_entropies, lookback_start, sampling_params,
            num_mcmc_steps, num_proposals, selection_strategy,
            original_temperature=0.25,
            coupled_temperature=False,
    ):
        acceptances = 0
        generated_tokens = 0  # ✅ New: count tokens generated by this refinement
        for step in range(num_mcmc_steps):
            if len(output_tokens) <= 1:
                break

            # 🆕 MCMC step boundary check: keep prompt+regen from exceeding max_model_len
            prompt_ids_len = len(self._get_prompt_token_ids(prompt))
            if prompt_ids_len + len(output_tokens) + _SAFETY_MARGIN > self.max_model_len:
                print(f"   [MTM {step + 1:2d}/{num_mcmc_steps}] "
                      f"⚠️ context would exceed max_model_len, ending refinement early")
                break

            alpha_t = sampling_params.alpha

            # ✅ Core change: coupled temperature → τ_t = 1/α_t
            if coupled_temperature:
                tau_t = 1.0 / alpha_t
                sampling_params.temperature = tau_t
            else:
                tau_t = original_temperature
                sampling_params.temperature = original_temperature

            resample_pos = random.randint(
                lookback_start, max(lookback_start, len(output_tokens) - 2)
            )

            # ✅ Fix: concatenate at the token ID level
            mcmc_prompt = self._generate_intermediate_prompt(prompt, output_tokens[:resample_pos])
            sampling_params.max_tokens = len(output_tokens) - resample_pos
            sampling_params.n = num_proposals

            mcmc_output = self.llm.generate(mcmc_prompt, sampling_params=sampling_params, use_tqdm=False)

            proposals = []
            A_list = []

            # ✅ Fix: align to the proposal length
            current_alpha = sampling_params.alpha

            for output_idx in range(num_proposals):
                out = mcmc_output[0].outputs[output_idx]
                prop_logprobs = self._extract_logprobs(out.logprobs)
                prop_power_logprobs = self._extract_logprobs(out.power_logprobs)
                prop_entropies = self._extract_entropies(out.logprobs)

                # ✅ New: count the tokens of each proposal
                generated_tokens += len(out.token_ids)

                prop_len = len(out.token_ids)
                curr_logprobs = logprob[resample_pos: resample_pos + prop_len]
                curr_power_logprobs = power_logprob[resample_pos: resample_pos + prop_len]

                log_prob_ratio = sum(curr_logprobs) - sum(prop_logprobs)
                if current_alpha == float('inf'):
                    log_power_prob_ratio = 0.0
                else:
                    log_power_prob_ratio = (
                        sum(prop_power_logprobs) - sum(curr_power_logprobs)
                    ) * current_alpha

                try:
                    A = math.exp(log_power_prob_ratio + log_prob_ratio)
                except OverflowError:
                    A = 1.0  # ✅ Consistently use 1.0 to avoid NaN issues

                proposals.append({
                    'tokens': out.token_ids, 'logprobs': prop_logprobs,
                    'power_logprobs': prop_power_logprobs, 'entropies': prop_entropies,
                })
                A_list.append(A)

            selected_proposal, selected_A = self._select_proposal(
                proposals, A_list, selection_strategy, num_proposals
            )
            accepted = selected_A >= _ACCEPTANCE_THRESHOLD or random.random() < selected_A

            status = "✅ ACCEPT" if accepted else "❌ REJECT"
            A_show = min(selected_A, 9999.99)
            A_str = " ".join(f"{min(a, 999.9):6.2f}" for a in A_list)
            regen_len = len(output_tokens) - resample_pos
            print(f"   [MTM {step + 1:2d}/{num_mcmc_steps}] "
                  f"α={alpha_t:.4f}  τ={tau_t:.4f}  "
                  f"resample@{resample_pos:4d} (regen {regen_len} tok)  "
                  f"A={A_show:9.4f}  {status}")
            print(f"         proposals A: [{A_str}]")

            if accepted:
                acceptances += 1
                output_tokens = output_tokens[:resample_pos] + list(selected_proposal['tokens'])
                logprob = logprob[:resample_pos] + selected_proposal['logprobs']
                power_logprob = power_logprob[:resample_pos] + selected_proposal['power_logprobs']
                token_entropies = token_entropies[:resample_pos] + selected_proposal['entropies']

        sampling_params.temperature = original_temperature

        return {
            'output_tokens': output_tokens, 'logprob': logprob,
            'power_logprob': power_logprob, 'token_entropies': token_entropies,
            'acceptances': acceptances,
            'generated_tokens': generated_tokens,  # ✅ New
        }

    # ─── Public Interface ───────────────────────────────────────────────────

    def mh_sample_dynamic(
            self,
            prompts: str | list[str],
            sampling_params: SamplingParams,
            block_size: int = 128,
            max_new_tokens: int = 3_072,
            num_mcmc_steps: int = 10,
            entropy_threshold: float = 0.5,
            use_mtm: bool = False,
            num_proposals: int = 5,
            selection_strategy: str = 'weighted',
            lookback_blocks: int = 0,
            coupled_temperature: bool = False,
            use_tqdm: bool = True,
            return_metadata: bool = False,
    ) -> str | list[str] | dict | list[dict]:
        if isinstance(prompts, str):
            return self._mh_sample_dynamic(
                prompts, sampling_params, block_size, max_new_tokens,
                num_mcmc_steps, entropy_threshold, use_mtm, num_proposals,
                selection_strategy,
                lookback_blocks=lookback_blocks,
                coupled_temperature=coupled_temperature,
                return_metadata=return_metadata,
            )

        results = []
        _tqdm = tqdm.tqdm if use_tqdm else _dummytqdm
        coupled_tag = "+CT" if coupled_temperature else ""
        lb_tag = "GLOBAL" if lookback_blocks >= 9999 else f"LB={lookback_blocks}"
        desc = f"{'MTM' if use_mtm else 'MH'}{coupled_tag} {lb_tag}"
        with _tqdm(total=len(prompts), colour='#CBA6F8', desc=desc) as pbar:
            for prompt in prompts:
                result = self._mh_sample_dynamic(
                    prompt, sampling_params, block_size, max_new_tokens,
                    num_mcmc_steps, entropy_threshold, use_mtm, num_proposals,
                    selection_strategy,
                    lookback_blocks=lookback_blocks,
                    coupled_temperature=coupled_temperature,
                    return_metadata=return_metadata,
                )
                results.append(result)
                pbar.update(1)
        return results
