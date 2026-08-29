import copy
import math
import random

from transformers import AutoTokenizer, PreTrainedTokenizer
from vllm.logprobs import Logprob
import tqdm

from mh_vllm import LLM, SamplingParams

_ACCEPTANCE_THRESHOLD = 1 - 1e-5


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


class MHLLM_mtm:

    def __init__(
            self,
            model: str,
            trust_remote_code: bool = False,
            **vllm_kwargs,
    ):
        self.model_name = model
        self.vllm_kwargs = vllm_kwargs
        self.llm = LLM(
            model,
            trust_remote_code=trust_remote_code,
            **vllm_kwargs,
        )
        self.tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
            model,
            trust_remote_code=trust_remote_code,
        )
        self._prompt_ids_cache: dict[str, list[int]] = {}

    def generate(self, *args, **kwargs):
        return self.llm.generate(*args, **kwargs)

    def _extract_logprobs(
            self,
            logprobs: list[dict[int, Logprob]],
    ) -> list[float]:
        return [list(logprob.values())[0].logprob for logprob in logprobs]

    def _get_prompt_token_ids(self, prompt: str) -> list[int]:
        """Encode the prompt into token IDs; cache the result to avoid re-encoding."""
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
        prompt_ids = self._get_prompt_token_ids(prompt)
        return {"prompt_token_ids": prompt_ids + proposed_tokens}

    def _mh_sample_mtm(
            self,
            prompt: str,
            sampling_params: SamplingParams,
            block_size: int = 192,
            max_new_tokens: int = 3_072,
            num_mcmc_steps: int = 10,
            num_proposals: int = 5,
            selection_strategy: str = 'weighted',
    ) -> tuple[str, dict]:
        """Perform Multiple-Try Metropolis (MTM) sampling for a single prompt.

        Returns:
            tuple[str, dict]: (generated_text, stats_dict)
        """
        sampling_params = copy.deepcopy(sampling_params)
        sampling_params.logprobs = 1

        output_tokens = []
        logprob: list[float] = []
        power_logprob: list[float] = []

        # ===== Statistics =====
        total_generated_tokens = 0
        block_details = []
        # ====================

        block_steps = (int(math.ceil(max_new_tokens / block_size) + 1))
        for k in range(0, block_steps):
            block_generated = 0

            # ===== Phase 1: Generate new block =====
            sampling_params.max_tokens = block_size
            sampling_params.n = 1

            _prompt = self._generate_intermediate_prompt(
                prompt,
                output_tokens,
            )
            output = self.llm.generate(
                _prompt,
                sampling_params=sampling_params,
                use_tqdm=False,
            )
            out = output[0].outputs[0]

            block_generated += len(out.token_ids)

            output_tokens.extend(out.token_ids)
            logprob.extend(self._extract_logprobs(out.logprobs))
            power_logprob.extend(self._extract_logprobs(out.power_logprobs))

            # ===== Phase 2: MTM refinement =====
            for mcmc_step in range(num_mcmc_steps):
                idx = random.randint(0, max(0, len(output_tokens) - 2))
                mcmc_prompt = self._generate_intermediate_prompt(
                    prompt,
                    output_tokens[:idx],
                )

                sampling_params.max_tokens = len(output_tokens) - idx
                sampling_params.n = num_proposals

                mcmc_output = self.llm.generate(
                    mcmc_prompt,
                    sampling_params=sampling_params,
                    use_tqdm=False,
                )

                # Statistics: MTM generates num_proposals proposals per step
                for output_idx in range(num_proposals):
                    block_generated += len(mcmc_output[0].outputs[output_idx].token_ids)

                proposals = []
                A_list = []

                for output_idx in range(num_proposals):
                    out = mcmc_output[0].outputs[output_idx]

                    proposed_logprobs = self._extract_logprobs(out.logprobs)
                    proposed_power_logprobs = self._extract_logprobs(out.power_logprobs)

                    # Align to the proposal length to avoid a biased log ratio on length mismatch
                    prop_len = len(out.token_ids)
                    curr_logprobs = logprob[idx: idx + prop_len]
                    curr_power_logprobs = power_logprob[idx: idx + prop_len]

                    log_prob_ratio = (sum(curr_logprobs) - sum(proposed_logprobs))

                    if sampling_params.alpha == float('inf'):
                        log_power_prob_ratio = 0.0
                    else:
                        log_power_prob_ratio = (
                                sum(proposed_power_logprobs) - sum(curr_power_logprobs)
                        ) * sampling_params.alpha

                    try:
                        A = math.exp(log_power_prob_ratio + log_prob_ratio)
                    except OverflowError:
                        A = 1.0

                    proposals.append({
                        'tokens': list(out.token_ids),
                        'logprobs': proposed_logprobs,
                        'power_logprobs': proposed_power_logprobs,
                    })
                    A_list.append(A)

                selected_proposal, selected_A = self._select_proposal(
                    proposals, A_list, selection_strategy, num_proposals
                )

                if selected_A >= _ACCEPTANCE_THRESHOLD or random.random() < selected_A:
                    output_tokens = output_tokens[:idx] + selected_proposal['tokens']
                    logprob = logprob[:idx] + selected_proposal['logprobs']
                    power_logprob = power_logprob[:idx] + selected_proposal['power_logprobs']

            total_generated_tokens += block_generated
            block_details.append({
                "block_idx": k,
                "block_output_tokens": len(output_tokens),
                "block_generated_tokens": block_generated,
                "cumulative_generated_tokens": total_generated_tokens,
            })

            # if output_tokens[-1] == self.tokenizer.eos_token_id:
            #     break
            if output_tokens and output_tokens[-1] == self.tokenizer.eos_token_id:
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

    def _select_proposal(
            self,
            proposals: list[dict],
            A_list: list[float],
            strategy: str,
            num_proposals: int,
    ) -> tuple[dict, float]:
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

    def mh_sample_mtm(
            self,
            prompts: str | list[str],
            sampling_params: SamplingParams,
            block_size: int = 192,
            max_new_tokens: int = 3_072,
            num_mcmc_steps: int = 10,
            num_proposals: int = 5,
            selection_strategy: str = 'weighted',
            use_tqdm: bool = True,
    ) -> tuple:
        """Generate text using Multiple-Try Metropolis (MTM) sampling.

        When prompts is a single str, returns (text, stats_dict).
        When prompts is a list, returns (list[str], list[stats_dict]).
        """
        if isinstance(prompts, str):
            return self._mh_sample_mtm(
                prompts,
                sampling_params,
                block_size,
                max_new_tokens,
                num_mcmc_steps,
                num_proposals,
                selection_strategy,
            )

        # Batch processing: call _mh_sample_mtm one prompt at a time
        texts = []
        stats_list = []
        _tqdm = tqdm.tqdm if use_tqdm else _dummytqdm

        with _tqdm(total=len(prompts), colour='#CBA6F8', desc='MTM Sampling') as pbar:
            for prompt in prompts:
                text, stats = self._mh_sample_mtm(
                    prompt,
                    sampling_params,
                    block_size,
                    max_new_tokens,
                    num_mcmc_steps,
                    num_proposals,
                    selection_strategy,
                )
                texts.append(text)
                stats_list.append(stats)
                pbar.update(1)

        return texts, stats_list