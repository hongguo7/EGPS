"""
vLLM version of Adaptive Block-Size Power Sampling (reproduction of the paper's
algorithm)

Paper: "Uncertainty-Driven Adaptive Sampling for Resource-Efficient Language
       Model Inference" (Abdulloh)
       — an extension of the power sampling of Karan & Du (2025)
       (arXiv:2510.14901)

Core of the paper (Algorithm 1: Adaptive Block-Size Power Sampling):
  1. At each stage, first speculate B_max tokens ahead with the proposal model
     (lookahead)
  2. Aggregate the uncertainty U_t over the lookahead window [t, t+B_max]
     (Eq. 7); U_t = max_j H_j (default) / mean / p95 (ablations), where H_j is
     the conditional entropy of the base model (τ=1) distribution (paper §4.2)
  3. U_t > θ  → B_k = B_min (high-uncertainty region, fine-grained sampling)
     U_t ≤ θ  → B_k = B_max (high-confidence region, advance quickly)
  4. Candidate initialization: simply truncate the lookahead to its first B_k
     tokens (under the autoregressive factorization this is distributed
     identically to regenerating B_k tokens, and avoids a second generation
     pass; the paper computes U_t on line 3 and initializes the candidate on
     line 10, but entropies at future positions can only come from speculative
     generation, so lookahead and candidate initialization are merged into a
     single generation call)
  5. Run N_MCMC MH refinement steps on x_{0:t+B_k}:
     resample position m ~ Uniform[0, t+B_k] (the paper follows the global
     resampling of Karan & Du)
  6. Commit, t ← t+B_k; repeat until EOS or max length

Comparison with EGPS (egps_sampler):
  ┌─────────────────┬───────────────────────────┬──────────────────────────┐
  │                 │ Paper (Adaptive Block)    │ EGPS (this repo)         │
  ├─────────────────┼───────────────────────────┼──────────────────────────┤
  │ block size      │ adaptive B_min / B_max    │ fixed block_size         │
  │ MCMC trigger    │ N steps on every block    │ only if entropy > θ      │
  │ role of entropy │ sets the block size       │ refine or not + position │
  │ entropy source  │ base model (τ=1) dist.    │ proposal (τ-scaled)      │
  │ resample range  │ global [0, t+B_k]         │ local / lookback (opt.)  │
  │ MTM / EG        │ neither                   │ optional                 │
  └─────────────────┴───────────────────────────┴──────────────────────────┘

Paper defaults (§5.4): B_min=48, B_max=384, θ=1.8 (nats), N_MCMC=10,
                       α=4.0, proposal temperature τ=1/α=0.25, aggregation max

Implementation notes:
  * vLLM only returns top-k logprobs, so the entropy is a truncated entropy
    (k defaults to 20, capped by the engine's max_logprobs). Enabling
    entropy_tail_correction compensates for the underestimate under a
    "uniform tail" assumption; θ is best calibrated on a small scale within
    [1.6, 2.0], following Fig. 2 of the paper.
  * Entropy under the base convention is taken from the power_logprobs of
    mh_vllm (log_softmax before temperature scaling); the proposal convention
    uses logprobs (after temperature scaling), consistent with the accounting
    convention of this repo.
  * Lookahead tokens that are truncated and discarded still count toward
    generated_tokens (an honest cost accounting), and are recorded separately
    in lookahead_discarded_tokens.
  * The MH acceptance-rate formula is exactly the same as in
    egps_sampler_ablation (corrected sign convention):
      log A = α·[Σ log p(x') − Σ log p(x)] + [Σ log q(x) − Σ log q(x')]
    where p is the base distribution (power_logprobs) and q is the proposal
    distribution (logprobs).
"""

import copy
import math
import random
from typing import Literal

import torch
from transformers import AutoTokenizer, PreTrainedTokenizer
import tqdm

from mh_vllm import LLM, SamplingParams

_ACCEPTANCE_THRESHOLD = 1 - 1e-5

UncertaintyAggregation = Literal['max', 'mean', 'p95']
ResampleScope = Literal['global', 'block']
EntropySource = Literal['base', 'proposal']
UncertaintySource = Literal['lookahead', 'draft']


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

class MHLLM_AdaptiveBlock:
    """vLLM implementation of the paper's Algorithm 1: uncertainty-driven adaptive block-size power sampling."""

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
        self._vocab_size = len(self.tokenizer)

        # Stop-token set: tokenizer.eos plus the eos list from generation_config.
        # Models such as phi have several stop ids (e.g. <|end|>=32007), so
        # checking only tokenizer.eos would miss some.
        stop_ids = set()
        if self.tokenizer.eos_token_id is not None:
            stop_ids.add(int(self.tokenizer.eos_token_id))
        try:
            from transformers import GenerationConfig
            gen_cfg = GenerationConfig.from_pretrained(
                model, trust_remote_code=trust_remote_code)
            eos = gen_cfg.eos_token_id
            if eos is not None:
                if isinstance(eos, int):
                    stop_ids.add(eos)
                else:
                    stop_ids.update(int(e) for e in eos)
        except Exception:
            pass
        self._stop_token_ids = stop_ids

    def generate(self, *args, **kwargs):
        return self.llm.generate(*args, **kwargs)

    # ─── Logprob / Entropy Utilities ────────────────────────────────────────

    def _extract_logprobs(self, logprobs):
        return [list(logprob.values())[0].logprob for logprob in logprobs]

    def _calculate_token_entropy(self, logprobs_dict, tail_correction: bool = False):
        """Truncated top-k entropy; when tail_correction=True the remaining
        probability mass is assumed to be uniform over the rest of the
        vocabulary, giving an upper-bound correction for the truncation
        underestimate."""
        logprobs = torch.tensor([lp.logprob for lp in logprobs_dict.values()])
        probs = torch.exp(logprobs)
        entropy = float(-torch.sum(probs * logprobs).item())
        if tail_correction:
            covered = float(probs.sum().item())
            rest = max(0.0, 1.0 - covered)
            if rest > 1e-8:
                n_rest = max(1, self._vocab_size - len(logprobs_dict))
                entropy += -rest * math.log(rest / n_rest)
        return entropy

    def _extract_entropies(self, logprobs, tail_correction: bool = False):
        return [self._calculate_token_entropy(lp_dict, tail_correction)
                for lp_dict in logprobs]

    def _aggregate_uncertainty(
            self,
            entropies: list[float],
            aggregation: UncertaintyAggregation = 'max',
    ) -> float:
        """Eq. 7 of the paper: uncertainty aggregation over the lookahead window.
        max is the paper's default (conservative strategy); mean / p95 are
        ablation options.
        Note: mean is normalized by the actual window length (near the end of
        the sequence the window may be shorter than B_max)."""
        if not entropies:
            return 0.0
        if aggregation == 'max':
            return max(entropies)
        if aggregation == 'mean':
            return sum(entropies) / len(entropies)
        if aggregation == 'p95':
            s = sorted(entropies)
            idx = min(len(s) - 1, max(0, math.ceil(0.95 * len(s)) - 1))
            return s[idx]
        raise ValueError(f"Unknown aggregation: {aggregation}")

    def _generate_intermediate_prompt(self, prompt, proposed_tokens):
        return prompt + self.tokenizer.decode(proposed_tokens, skip_special_tokens=True)

    # ─── Core Sampling Method (paper Algorithm 1) ───────────────────────────

    def _adaptive_sample(
            self,
            prompt: str,
            sampling_params: SamplingParams,
            b_min: int = 48,
            b_max: int = 384,
            uncertainty_threshold: float = 1.8,
            aggregation: UncertaintyAggregation = 'max',
            max_new_tokens: int = 3_072,
            num_mcmc_steps: int = 10,
            resample_scope: ResampleScope = 'global',
            entropy_source: EntropySource = 'base',
            entropy_tail_correction: bool = False,
            num_logprobs: int = 20,
            uncertainty_source: UncertaintySource = 'lookahead',
            verbose: bool = True,
            return_metadata: bool = False,
    ) -> dict | str:
        """Adaptive block power sampling for a single prompt.

        Args:
            b_min / b_max: the paper's B_min / B_max (defaults 48 / 384)
            uncertainty_threshold: the paper's θ (in nats, default 1.8)
            aggregation: Eq. 7 aggregation mode, max / mean / p95
            resample_scope: 'global' = m ~ U[0, t+B_k] (paper / Karan-Du);
                            'block'  = m restricted to the current block
                            (matching the local ablation of this repo)
            entropy_source: 'base' = entropy of the τ=1 distribution taken from
                            power_logprobs (the paper's convention);
                            'proposal' = τ-scaled entropy taken from logprobs
                            (this repo's convention; θ then has to be
                            recalibrated, on the order of the 0.5 used by the
                            dynamic series)
            entropy_tail_correction: tail correction for the truncated entropy
            num_logprobs: number of top-k logprobs taken per position (capped by
                the engine's max_logprobs)
            uncertainty_source: two possible readings of where U_t comes from in
                the paper —
                'lookahead' (default): each stage speculatively generates B_max
                    tokens and the entropies are taken from that speculative
                    segment; when B_k=B_min the first 48 are truncated off as the
                    candidate (the surplus is discarded but still counted as
                    cost). This matches Algorithm 1 line 3 being inside the loop,
                    and the literal meaning of "extend".
                'draft': before starting, generate one complete draft with the
                    proposal model and keep only its per-position entropies as an
                    "entropy map"; each stage looks up the map window
                    [t, t+B_max] at the current position t to set B_k, then
                    generates exactly B_k tokens as the candidate (zero
                    discards). This matches the full sequence length T appearing
                    in Eq. 7, and the "<1% overhead" claim of §4.5.
                    Note: once MCMC changes the length, indexing the map by
                    absolute position drifts out of sync with the actual sequence
                    (not discussed in the paper); positions past the end of the
                    draft fall back to COARSE and are counted.
        """
        sampling_params = copy.deepcopy(sampling_params)
        sampling_params.logprobs = max(sampling_params.logprobs or num_logprobs,
                                       num_logprobs)

        alpha = sampling_params.alpha
        temperature = sampling_params.temperature

        # Sequence state (same accounting scheme as the dynamic series)
        output_tokens: list[int] = []
        logprob: list[float] = []          # proposal (τ-scaled) logprobs → q
        power_logprob: list[float] = []    # base (τ=1) logprobs → p_α/α
        token_entropies: list[float] = []  # entropy under entropy_source (stats)

        # Statistics
        generated_total = 0        # total tokens generated (incl. discards + proposals)
        lookahead_discarded = 0    # tokens discarded by lookahead truncation
        attempts = 0
        acceptances = 0
        fine_blocks = 0
        coarse_blocks = 0
        block_records: list[dict] = []
        block_idx = 0
        eos_reached = False

        if verbose:
            print(f"\n{'═' * 76}")
            print(f"🚀 Adaptive Block-Size Power Sampling (paper Algorithm 1)")
            print(f"   α={alpha:.4f}  τ={temperature:.4f}  "
                  f"B_min={b_min}  B_max={b_max}  θ={uncertainty_threshold}")
            print(f"   aggregation={aggregation}  N_MCMC={num_mcmc_steps}  "
                  f"resample={resample_scope}  entropy={entropy_source}"
                  f"{'+tail' if entropy_tail_correction else ''}  "
                  f"U_source={uncertainty_source}  max_tokens={max_new_tokens}")
            print(f"{'═' * 76}")

        # ── draft mode: pre-generate a full draft to build the entropy map
        #    (entropies only; the tokens are not reused) ──
        draft_entropies: list[float] = []
        draft_len = 0
        draft_map_misses = 0
        if uncertainty_source == 'draft':
            sampling_params.max_tokens = max_new_tokens
            sampling_params.n = 1
            d_out = self.llm.generate(prompt, sampling_params=sampling_params,
                                      use_tqdm=False)[0].outputs[0]
            d_dicts = (d_out.power_logprobs if entropy_source == 'base'
                       else d_out.logprobs)
            draft_entropies = self._extract_entropies(d_dicts, entropy_tail_correction)
            draft_len = len(list(d_out.token_ids))
            generated_total += draft_len
            if verbose:
                print(f"📜 Draft entropy map: {draft_len} tok "
                      f"(entropy only; tokens not reused, cost still counted)")

        while len(output_tokens) < max_new_tokens:
            t = len(output_tokens)          # stage start position in the paper
            remaining = max_new_tokens - t

            if uncertainty_source == 'draft':
                # ── draft mode follows the literal order: first look up the
                #    entropy map to set B_k (lines 3–9), then generate exactly
                #    B_k tokens as the candidate (line 10), zero discards ──
                window = draft_entropies[t:t + b_max]
                if window:
                    U_t = self._aggregate_uncertainty(window, aggregation)
                else:
                    U_t = 0.0            # past the draft's end → COARSE fallback
                    draft_map_misses += 1
                if U_t > uncertainty_threshold:
                    B_k = b_min
                    fine_blocks += 1
                    mode = 'FINE'
                else:
                    B_k = b_max
                    coarse_blocks += 1
                    mode = 'COARSE'
                gen_len = min(B_k, remaining)
            else:
                # ── Step 1: lookahead — speculate B_max tokens ahead ──
                gen_len = min(b_max, remaining)

            sampling_params.max_tokens = gen_len
            sampling_params.n = 1
            _prompt = self._generate_intermediate_prompt(prompt, output_tokens)
            output = self.llm.generate(_prompt, sampling_params=sampling_params,
                                       use_tqdm=False)
            out = output[0].outputs[0]

            la_tokens = list(out.token_ids)
            if not la_tokens:
                break
            la_logprobs = self._extract_logprobs(out.logprobs)
            la_power_logprobs = self._extract_logprobs(out.power_logprobs)
            unc_dicts = (out.power_logprobs if entropy_source == 'base'
                         else out.logprobs)
            la_entropies = self._extract_entropies(unc_dicts, entropy_tail_correction)
            generated_total += len(la_tokens)

            if uncertainty_source == 'lookahead':
                # ── Step 2: Eq. 7 — uncertainty aggregation over the window ──
                U_t = self._aggregate_uncertainty(la_entropies, aggregation)

                # ── Step 3: adaptive block size ──
                if U_t > uncertainty_threshold:
                    B_k = b_min
                    fine_blocks += 1
                    mode = 'FINE'
                else:
                    B_k = b_max
                    coarse_blocks += 1
                    mode = 'COARSE'

            # ── Step 4: candidate initialization ──
            # lookahead mode: take the first B_k of the speculative segment
            # (the surplus is discarded);
            # draft mode: exactly ≤B_k were generated, nothing is discarded
            commit_len = min(B_k, len(la_tokens))
            truncated = commit_len < len(la_tokens)
            lookahead_discarded += len(la_tokens) - commit_len

            output_tokens.extend(la_tokens[:commit_len])
            logprob.extend(la_logprobs[:commit_len])
            power_logprob.extend(la_power_logprobs[:commit_len])
            token_entropies.extend(la_entropies[:commit_len])

            block_start = t
            block_end = len(output_tokens)

            # lookahead not truncated and stopped naturally → the committed
            # block already contains EOS
            committed_stop = (not truncated) and (out.finish_reason == 'stop')
            # Record the tail token before refinement, to tell whether
            # refinement changed the ending
            pre_refine_tail = output_tokens[-1] if output_tokens else None

            if verbose:
                avg_ent = sum(la_entropies) / len(la_entropies)
                icon = '🔬' if mode == 'FINE' else '🚄'
                print(f"\n{'─' * 76}")
                print(f"{icon} Block {block_idx} [{block_start}:{block_end}] "
                      f"{mode} B_k={B_k} (commit {commit_len})")
                print(f"   U_t={U_t:.4f} ({aggregation}, {entropy_source}) "
                      f"{'>' if mode == 'FINE' else '≤'} θ={uncertainty_threshold}  "
                      f"| lookahead {len(la_tokens)} tok, avg_H={avg_ent:.4f}"
                      f"{f', discard {len(la_tokens) - commit_len}' if truncated else ''}")
                print(f"{'─' * 76}")

            # ── Step 5: N_MCMC MH refinement steps, m ~ U[resample_lo, end-2] ──
            old_tokens_snapshot = list(output_tokens)
            block_acceptances = 0
            block_proposal_tokens = 0

            for step in range(num_mcmc_steps):
                if len(output_tokens) <= 1:
                    break
                hi = len(output_tokens) - 2
                if hi < 0:
                    break
                lo = 0 if resample_scope == 'global' else min(block_start, hi)
                resample_pos = random.randint(lo, hi) if hi > lo else lo

                mcmc_prompt = self._generate_intermediate_prompt(
                    prompt, output_tokens[:resample_pos])
                sampling_params.max_tokens = len(output_tokens) - resample_pos
                sampling_params.n = 1

                mcmc_output = self.llm.generate(
                    mcmc_prompt, sampling_params=sampling_params, use_tqdm=False)
                prop_out = mcmc_output[0].outputs[0]

                prop_tokens = list(prop_out.token_ids)
                prop_logprobs = self._extract_logprobs(prop_out.logprobs)
                prop_power_logprobs = self._extract_logprobs(prop_out.power_logprobs)
                prop_unc_dicts = (prop_out.power_logprobs if entropy_source == 'base'
                                  else prop_out.logprobs)
                prop_entropies = self._extract_entropies(prop_unc_dicts,
                                                         entropy_tail_correction)
                generated_total += len(prop_tokens)
                block_proposal_tokens += len(prop_tokens)

                curr_logprobs = logprob[resample_pos:]
                curr_power_logprobs = power_logprob[resample_pos:]

                # ── MH acceptance rate (corrected formula, same as 1_9_1) ──
                log_prob_ratio = sum(curr_logprobs) - sum(prop_logprobs)
                if alpha == float('inf'):
                    log_power_prob_ratio = 0.0
                else:
                    log_power_prob_ratio = (
                        sum(prop_power_logprobs) - sum(curr_power_logprobs)
                    ) * alpha

                try:
                    A = math.exp(log_power_prob_ratio + log_prob_ratio)
                except OverflowError:
                    A = float('inf')

                accepted = A >= _ACCEPTANCE_THRESHOLD or random.random() < A

                if verbose:
                    status = "✅ ACCEPT" if accepted else "❌ REJECT"
                    A_show = min(A, 9999.99)
                    regen_len = len(output_tokens) - resample_pos
                    print(f"   [ MH {step + 1:2d}/{num_mcmc_steps}] "
                          f"resample@{resample_pos:4d} (regen {regen_len} tok)  "
                          f"A={A_show:9.4f}  {status}")

                if accepted:
                    acceptances += 1
                    block_acceptances += 1
                    output_tokens = output_tokens[:resample_pos] + prop_tokens
                    logprob = logprob[:resample_pos] + prop_logprobs
                    power_logprob = power_logprob[:resample_pos] + prop_power_logprobs
                    token_entropies = token_entropies[:resample_pos] + prop_entropies

                attempts += 1

            # ── Step 6: Commit ──
            changed = (old_tokens_snapshot != output_tokens)
            block_records.append({
                'block_idx': block_idx,
                'start': block_start,
                'B_k': B_k,
                'commit_len': commit_len,
                'mode': mode,
                'U_t': round(U_t, 4),
                'acceptances': block_acceptances,
                'mcmc_steps': num_mcmc_steps,
                'proposal_tokens': block_proposal_tokens,
            })

            if verbose:
                rate = block_acceptances / num_mcmc_steps if num_mcmc_steps else 0.0
                print(f"   📊 Block {block_idx} Summary: "
                      f"{block_acceptances}/{num_mcmc_steps} accepted ({rate:.1%}) "
                      f"| {'📝 CHANGED' if changed else '— UNCHANGED'}")

            block_idx += 1

            # ── EOS check (paper Algorithm 1 line 2: "while t < T_max and no
            #    EOS"; what is checked is the current sequence after refinement) ──
            # Note: an MCMC proposal regenerates under a budget of "exactly
            # len-m tokens", so it may be truncated where the budget runs out
            # (with no EOS) and still be accepted, replacing an ending that did
            # contain EOS. The sequence then ends mid-sentence, and lookahead
            # must continue so the model can close it off again — otherwise the
            # output has no \boxed{}/EOS and answer parsing fails on a large
            # scale (measured None-parse rate of 44% for phi × GPQA).
            tail_token = output_tokens[-1] if output_tokens else None
            if tail_token is not None and tail_token in self._stop_token_ids:
                # The current sequence ends with a stop token (including one
                # introduced by refinement)
                eos_reached = True
            elif committed_stop and tail_token == pre_refine_tail:
                # lookahead stopped naturally and refinement did not change the
                # ending (a fallback, so that termination still happens when a
                # particular stop token is not in _stop_token_ids)
                eos_reached = True
            if eos_reached:
                if verbose:
                    print(f"\n✓ EOS reached at position {len(output_tokens)}")
                break

        text = self.tokenizer.decode(output_tokens, skip_special_tokens=True)
        acceptance_ratio = acceptances / attempts if attempts > 0 else 0.0
        total_blocks = block_idx
        avg_block = (sum(r['commit_len'] for r in block_records) / total_blocks
                     if total_blocks else 0.0)

        if verbose:
            print(f"{'═' * 76}")
            print(f"🏁 Adaptive Sampling Complete")
            print(f"   Blocks: {total_blocks} "
                  f"(🔬 fine={fine_blocks} / 🚄 coarse={coarse_blocks})  "
                  f"avg commit={avg_block:.1f} tok")
            print(f"   MCMC: {acceptances}/{attempts} accepted ({acceptance_ratio:.1%})")
            print(f"   Output: {len(output_tokens)} tok  |  "
                  f"Generated: {generated_total} tok "
                  f"(lookahead discarded: {lookahead_discarded})")
            if len(output_tokens) > 0:
                print(f"   Cost ratio: {generated_total / len(output_tokens):.2f}x")
            print(f"{'═' * 76}\n")

        if return_metadata:
            return {
                'text': text,
                'tokens': output_tokens,
                # Same key convention as the run_egps_math500 runner
                'output_tokens': len(output_tokens),
                'generated_tokens': generated_total,
                'lookahead_discarded_tokens': lookahead_discarded,
                'total_blocks': total_blocks,
                'fine_blocks': fine_blocks,
                'coarse_blocks': coarse_blocks,
                'avg_block_size': avg_block,
                'total_attempts': attempts,
                'total_acceptances': acceptances,
                'acceptance_ratio': acceptance_ratio,
                'eos_reached': eos_reached,
                'draft_len': draft_len,
                'draft_map_misses': draft_map_misses,
                'block_records': block_records,
                'config': {
                    'b_min': b_min, 'b_max': b_max,
                    'uncertainty_threshold': uncertainty_threshold,
                    'aggregation': aggregation,
                    'num_mcmc_steps': num_mcmc_steps,
                    'resample_scope': resample_scope,
                    'entropy_source': entropy_source,
                    'entropy_tail_correction': entropy_tail_correction,
                    'uncertainty_source': uncertainty_source,
                    'alpha': alpha, 'temperature': temperature,
                },
            }
        return text

    # ─── Public Interface ───────────────────────────────────────────────────

    def adaptive_sample(
            self,
            prompts: str | list[str],
            sampling_params: SamplingParams,
            b_min: int = 48,
            b_max: int = 384,
            uncertainty_threshold: float = 1.8,
            aggregation: UncertaintyAggregation = 'max',
            max_new_tokens: int = 3_072,
            num_mcmc_steps: int = 10,
            resample_scope: ResampleScope = 'global',
            entropy_source: EntropySource = 'base',
            entropy_tail_correction: bool = False,
            num_logprobs: int = 20,
            uncertainty_source: UncertaintySource = 'lookahead',
            verbose: bool = True,
            use_tqdm: bool = True,
            return_metadata: bool = False,
    ) -> str | list[str] | dict | list[dict]:
        kwargs = dict(
            sampling_params=sampling_params,
            b_min=b_min, b_max=b_max,
            uncertainty_threshold=uncertainty_threshold,
            aggregation=aggregation,
            max_new_tokens=max_new_tokens,
            num_mcmc_steps=num_mcmc_steps,
            resample_scope=resample_scope,
            entropy_source=entropy_source,
            entropy_tail_correction=entropy_tail_correction,
            num_logprobs=num_logprobs,
            uncertainty_source=uncertainty_source,
            verbose=verbose,
            return_metadata=return_metadata,
        )
        if isinstance(prompts, str):
            return self._adaptive_sample(prompts, **kwargs)

        results = []
        _tqdm = tqdm.tqdm if use_tqdm else _dummytqdm
        desc = f"AdaptiveBlock[{b_min},{b_max}]θ{uncertainty_threshold}"
        with _tqdm(total=len(prompts), colour='#CBA6F8', desc=desc) as pbar:
            for prompt in prompts:
                results.append(self._adaptive_sample(prompt, **kwargs))
                pbar.update(1)
        return results
