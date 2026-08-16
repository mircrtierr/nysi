"""
Mathematically Correct Speculative Decoding Subsystem in pure Python + NumPy.
"""

from dataclasses import dataclass
import time
from typing import Any, Sequence
import numpy as np
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import GenerationResult, TextGenerator
from nysi.inference.sampling import sample_from_logits
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer


@dataclass
class SpeculativeMetrics:
    """Performance metrics collected during speculative decoding."""

    total_tokens_generated: int
    total_draft_tokens_proposed: int
    total_draft_tokens_accepted: int
    acceptance_rate: float
    speculative_generation_time_sec: float
    speculative_tokens_per_second: float
    normal_tokens_per_second: float
    speedup_factor: float


class SpeculativeDecoder:
    """
    Speculative Decoder using a smaller Draft Model to propose K candidate tokens
    and a larger Target Model to verify candidates in a single batched pass with mathematically correct speculative sampling.
    """

    def __init__(
        self,
        target_model: TransformerLanguageModel,
        draft_model: TransformerLanguageModel,
        tokenizer: BPETokenizer,
    ) -> None:
        self.target_model = target_model
        self.draft_model = draft_model
        self.tokenizer = tokenizer

        self.target_generator = TextGenerator(self.target_model, self.tokenizer)
        self.draft_generator = TextGenerator(self.draft_model, self.tokenizer)

    def generate_speculative(
        self,
        prompt: str | Sequence[int],
        config: GenerationConfig | None = None,
        draft_length: int = 4,
    ) -> tuple[GenerationResult, SpeculativeMetrics]:
        """
        Executes speculative decoding algorithm over prompt text or token IDs.
        """
        cfg = config if config is not None else GenerationConfig()
        rng = np.random.default_rng(cfg.seed)

        # 1. Encode prompt
        if isinstance(prompt, str):
            prompt_text = prompt
            prompt_tokens = self.tokenizer.encode(prompt)
        else:
            prompt_tokens = list(prompt)
            prompt_text = self.tokenizer.decode(prompt_tokens)

        generated_tokens = list(prompt_tokens)
        max_new = cfg.max_new_tokens
        eos_id = cfg.eos_token_id or getattr(self.tokenizer, "eos_token_id", None)

        draft_proposed = 0
        draft_accepted = 0

        t0 = time.time()

        while len(generated_tokens) - len(prompt_tokens) < max_new:
            current_prefix = list(generated_tokens)

            # A. Generate K draft tokens using draft model
            draft_tokens: list[int] = []
            draft_probs: list[np.ndarray] = []

            for _ in range(draft_length):
                if len(generated_tokens) + len(draft_tokens) - len(prompt_tokens) >= max_new:
                    break

                inp = np.array(current_prefix + draft_tokens, dtype=int)
                # Forward pass on draft model
                d_logits = self.draft_model.forward(inp)
                if d_logits.ndim == 2:
                    d_logits = d_logits[-1]
                elif d_logits.ndim == 3:
                    d_logits = d_logits[0, -1]

                # Softmax probabilities for draft
                max_l = np.max(d_logits)
                exp_l = np.exp(d_logits - max_l)
                prob_d = exp_l / np.sum(exp_l)

                if cfg.do_sample:
                    tok_id = int(rng.choice(len(prob_d), p=prob_d))
                else:
                    tok_id = int(np.argmax(d_logits))

                draft_tokens.append(tok_id)
                draft_probs.append(prob_d)
                draft_proposed += 1

                if eos_id is not None and tok_id == eos_id:
                    break

            if not draft_tokens:
                break

            # B. Verify draft candidates using Target Model in single forward pass
            eval_input = np.array(current_prefix + draft_tokens, dtype=int)
            t_logits = self.target_model.forward(eval_input)
            if t_logits.ndim == 2:
                # Shape: (len(eval_input), V)
                target_logit_seq = t_logits[-len(draft_tokens) - 1 :]
            elif t_logits.ndim == 3:
                # Shape: (1, len(eval_input), V)
                target_logit_seq = t_logits[0, -len(draft_tokens) - 1 :]
            else:
                target_logit_seq = t_logits

            # Calculate target softmax distributions for candidate verification
            max_t = np.max(target_logit_seq, axis=-1, keepdims=True)
            exp_t = np.exp(target_logit_seq - max_t)
            target_probs_seq = exp_t / np.sum(exp_t, axis=-1, keepdims=True)

            # C. Speculative Acceptance / Rejection Loop
            n_accepted = 0
            for i, draft_tok in enumerate(draft_tokens):
                p_dist = target_probs_seq[i]
                q_dist = draft_probs[i]

                p_val = float(p_dist[draft_tok])
                q_val = float(q_dist[draft_tok])

                if not cfg.do_sample:
                    # Greedy deterministic verification
                    target_best = int(np.argmax(p_dist))
                    if draft_tok == target_best:
                        generated_tokens.append(draft_tok)
                        n_accepted += 1
                        draft_accepted += 1
                        if eos_id is not None and draft_tok == eos_id:
                            break
                    else:
                        generated_tokens.append(target_best)
                        break
                else:
                    # Stochastic Speculative Verification Probability alpha = min(1, p/q)
                    alpha = min(1.0, p_val / max(q_val, 1e-12))
                    r = float(rng.uniform(0.0, 1.0))

                    if r < alpha:
                        generated_tokens.append(draft_tok)
                        n_accepted += 1
                        draft_accepted += 1
                        if eos_id is not None and draft_tok == eos_id:
                            break
                    else:
                        # Rejection: Resample from corrected distribution p'(x) = max(0, p - q) / sum(max(0, p - q))
                        diff = np.maximum(0.0, p_dist - q_dist)
                        diff_sum = np.sum(diff)
                        if diff_sum > 0:
                            p_corrected = diff / diff_sum
                        else:
                            p_corrected = p_dist

                        resampled_tok = int(rng.choice(len(p_corrected), p=p_corrected))
                        generated_tokens.append(resampled_tok)
                        break

            # D. Extra Bonus Token if all K candidates were accepted
            if n_accepted == len(draft_tokens) and len(generated_tokens) - len(prompt_tokens) < max_new:
                bonus_logits = target_logit_seq[-1]
                max_b = np.max(bonus_logits)
                exp_b = np.exp(bonus_logits - max_b)
                bonus_probs = exp_b / np.sum(exp_b)

                if cfg.do_sample:
                    bonus_tok = int(rng.choice(len(bonus_probs), p=bonus_probs))
                else:
                    bonus_tok = int(np.argmax(bonus_logits))

                generated_tokens.append(bonus_tok)

            if eos_id is not None and generated_tokens[-1] == eos_id:
                break

        elapsed_sec = max(time.time() - t0, 1e-6)

        # Baseline Autoregressive Time Comparison for Speedup calculation
        t_base_0 = time.time()
        base_res = self.target_generator.generate(prompt_text, config=cfg)
        base_elapsed = max(time.time() - t_base_0, 1e-6)

        new_token_count = len(generated_tokens) - len(prompt_tokens)
        new_token_ids = generated_tokens[len(prompt_tokens) :]
        generated_text = self.tokenizer.decode(new_token_ids)
        full_text = self.tokenizer.decode(generated_tokens)

        spec_tok_per_sec = new_token_count / elapsed_sec
        base_tok_per_sec = base_res.tokens_per_second
        acc_rate = draft_accepted / float(draft_proposed) if draft_proposed > 0 else 0.0
        speedup = spec_tok_per_sec / max(base_tok_per_sec, 1e-6)

        metrics = SpeculativeMetrics(
            total_tokens_generated=new_token_count,
            total_draft_tokens_proposed=draft_proposed,
            total_draft_tokens_accepted=draft_accepted,
            acceptance_rate=acc_rate,
            speculative_generation_time_sec=elapsed_sec,
            speculative_tokens_per_second=spec_tok_per_sec,
            normal_tokens_per_second=base_tok_per_sec,
            speedup_factor=speedup,
        )

        gen_result = GenerationResult(
            prompt_text=prompt_text,
            generated_text=generated_text,
            full_text=full_text,
            prompt_tokens=prompt_tokens,
            generated_tokens=new_token_ids,
            all_tokens=generated_tokens,
            prompt_token_count=len(prompt_tokens),
            generated_token_count=new_token_count,
            total_token_count=len(generated_tokens),
            generation_time_sec=elapsed_sec,
            tokens_per_second=spec_tok_per_sec,
            finish_reason="max_tokens" if new_token_count >= max_new else "eos",
            used_cache=cfg.use_cache,
        )

        return gen_result, metrics
