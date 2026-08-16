"""
Autoregressive Text Generator orchestrating prompt tokenization, KV-cached generation,
streaming UTF-8 decoding, and generation performance metadata collection.
"""

from dataclasses import dataclass
import time
from typing import Any, Iterator, Sequence
import numpy as np
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.kv_cache import KVCache
from nysi.inference.sampling import sample_from_logits
from nysi.nn.language_model import TransformerLanguageModel


@dataclass
class GenerationResult:
    """
    Data structure containing generation output and detailed metadata.
    """

    prompt_text: str
    generated_text: str
    full_text: str
    prompt_tokens: list[int]
    generated_tokens: list[int]
    all_tokens: list[int]
    prompt_token_count: int
    generated_token_count: int
    total_token_count: int
    generation_time_sec: float
    tokens_per_second: float
    finish_reason: str
    used_cache: bool

    @property
    def finished_reason(self) -> str:
        """Alias for finish_reason for backwards compatibility with Phase 5."""
        return self.finish_reason

    @property
    def generation_steps(self) -> int:
        """Alias for generated_token_count for backwards compatibility with Phase 5."""
        return self.generated_token_count


class TextGenerator:
    """
    Production-grade Autoregressive Text Generator for NYSI Transformer Models.
    """

    def __init__(
        self,
        model: TransformerLanguageModel,
        tokenizer: Any,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        # Set model into evaluation mode
        if hasattr(self.model, "eval"):
            self.model.eval()

    def generate(
        self,
        prompt: str | list[int],
        config: GenerationConfig | None = None,
        **kwargs: Any,
    ) -> GenerationResult:
        """
        Generates text autoregressively from input prompt string or token ID list.
        """
        if config is None:
            config = GenerationConfig(**kwargs)
        elif kwargs:
            for k, v in kwargs.items():
                if hasattr(config, k):
                    setattr(config, k, v)

        if isinstance(prompt, str):
            prompt_text = prompt
            prompt_tokens = list(self.tokenizer.encode(prompt, add_special_tokens=False))
        else:
            prompt_tokens = list(prompt)
            prompt_text = self.tokenizer.decode(prompt_tokens)

        if not prompt_tokens:
            raise ValueError("Prompt tokenization produced empty token list.")

        res_tokens, finish_reason, elapsed, tok_per_sec = self._generate_tokens_internal(prompt_tokens, config)

        all_tokens = prompt_tokens + res_tokens
        full_text = self.tokenizer.decode(all_tokens)
        generated_text = self.tokenizer.decode(res_tokens)

        return GenerationResult(
            prompt_text=prompt_text,
            generated_text=generated_text,
            full_text=full_text,
            prompt_tokens=prompt_tokens,
            generated_tokens=res_tokens,
            all_tokens=all_tokens,
            prompt_token_count=len(prompt_tokens),
            generated_token_count=len(res_tokens),
            total_token_count=len(all_tokens),
            generation_time_sec=elapsed,
            tokens_per_second=tok_per_sec,
            finish_reason=finish_reason,
            used_cache=config.use_cache,
        )

    def generate_tokens(
        self,
        prompt_tokens: list[int],
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        """Helper method generating directly from integer token IDs."""
        return self.generate(prompt=prompt_tokens, config=config)

    def _generate_tokens_internal(
        self,
        prompt_tokens: list[int],
        config: GenerationConfig,
    ) -> tuple[list[int], str, float, float]:
        """
        Internal autoregressive loop with optional KV caching.
        """
        start_time = time.time()
        rng = np.random.default_rng(config.seed)

        max_len = getattr(self.model, "max_len", 512)
        if len(prompt_tokens) >= max_len:
            raise ValueError(f"Prompt length {len(prompt_tokens)} exceeds model max_len={max_len}")

        generated_tokens: list[int] = []
        current_tokens = list(prompt_tokens)
        finish_reason = "max_new_tokens"

        if config.use_cache:
            num_layers = getattr(self.model, "num_layers", getattr(getattr(self.model, "stack", None), "num_layers", 1))
            kv_cache = KVCache(num_layers=num_layers, max_length=max_len)

            # Step 1: Initial forward pass on prompt tokens
            prompt_array = np.array(prompt_tokens, dtype=int)
            logits = self.model.forward(
                prompt_array,
                kv_cache=kv_cache,
                use_cache=True,
                start_pos=0,
            )
            next_logits = logits[-1] if logits.ndim == 2 else logits[0, -1]
            next_token = sample_from_logits(next_logits, config, rng=rng, generated_tokens=current_tokens)

            generated_tokens.append(next_token)
            current_tokens.append(next_token)

            if (
                config.eos_token_id is not None
                and next_token == config.eos_token_id
                and len(generated_tokens) >= config.min_new_tokens
            ):
                finish_reason = "eos"
            else:
                start_pos = len(prompt_tokens)
                for step_idx in range(1, config.max_new_tokens):
                    if start_pos >= max_len:
                        finish_reason = "context_limit"
                        break

                    token_input = np.array([generated_tokens[-1]], dtype=int)
                    logits = self.model.forward(
                        token_input,
                        kv_cache=kv_cache,
                        use_cache=True,
                        start_pos=start_pos,
                    )
                    start_pos += 1

                    next_logits = logits[-1] if logits.ndim == 2 else logits[0, -1]
                    next_token = sample_from_logits(next_logits, config, rng=rng, generated_tokens=current_tokens)
                    generated_tokens.append(next_token)
                    current_tokens.append(next_token)

                    if (
                        config.eos_token_id is not None
                        and next_token == config.eos_token_id
                        and len(generated_tokens) >= config.min_new_tokens
                    ):
                        finish_reason = "eos"
                        break
        else:
            # Uncached forward pass recomputing full sequence logits
            for step_idx in range(config.max_new_tokens):
                if len(current_tokens) >= max_len:
                    finish_reason = "context_limit"
                    break

                input_array = np.array(current_tokens, dtype=int)
                logits = self.model.forward(input_array, use_cache=False)
                next_logits = logits[-1] if logits.ndim == 2 else logits[0, -1]

                next_token = sample_from_logits(next_logits, config, rng=rng, generated_tokens=current_tokens)
                generated_tokens.append(next_token)
                current_tokens.append(next_token)

                if (
                    config.eos_token_id is not None
                    and next_token == config.eos_token_id
                    and len(generated_tokens) >= config.min_new_tokens
                ):
                    finish_reason = "eos"
                    break

        elapsed = time.time() - start_time
        tok_per_sec = len(generated_tokens) / max(elapsed, 1e-6)
        return generated_tokens, finish_reason, elapsed, tok_per_sec

    def stream_generate(
        self,
        prompt: str | list[int],
        config: GenerationConfig | None = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        """
        Streams generated text tokens one by one, handling UTF-8 subword byte decoding cleanly.
        """
        if config is None:
            config = GenerationConfig(**kwargs)
        elif kwargs:
            for k, v in kwargs.items():
                if hasattr(config, k):
                    setattr(config, k, v)

        if isinstance(prompt, str):
            prompt_tokens = list(self.tokenizer.encode(prompt, add_special_tokens=False))
        else:
            prompt_tokens = list(prompt)

        if not prompt_tokens:
            raise ValueError("Prompt tokenization produced empty token list.")

        rng = np.random.default_rng(config.seed)
        max_len = getattr(self.model, "max_len", 512)
        generated_tokens: list[int] = []
        current_tokens = list(prompt_tokens)

        # Track decoded text buffer for clean UTF-8 delta streaming
        prev_text = self.tokenizer.decode(prompt_tokens)

        if config.use_cache:
            num_layers = getattr(self.model, "num_layers", getattr(getattr(self.model, "stack", None), "num_layers", 1))
            kv_cache = KVCache(num_layers=num_layers, max_length=max_len)

            # Step 1
            prompt_array = np.array(prompt_tokens, dtype=int)
            logits = self.model.forward(prompt_array, kv_cache=kv_cache, use_cache=True, start_pos=0)
            next_logits = logits[-1] if logits.ndim == 2 else logits[0, -1]
            next_token = sample_from_logits(next_logits, config, rng=rng, generated_tokens=current_tokens)

            generated_tokens.append(next_token)
            current_tokens.append(next_token)

            curr_text = self.tokenizer.decode(current_tokens)
            delta = curr_text[len(prev_text):]
            prev_text = curr_text
            yield delta

            if not (
                config.eos_token_id is not None
                and next_token == config.eos_token_id
                and len(generated_tokens) >= config.min_new_tokens
            ):
                start_pos = len(prompt_tokens)
                for step_idx in range(1, config.max_new_tokens):
                    if start_pos >= max_len:
                        break

                    token_input = np.array([generated_tokens[-1]], dtype=int)
                    logits = self.model.forward(token_input, kv_cache=kv_cache, use_cache=True, start_pos=start_pos)
                    start_pos += 1

                    next_logits = logits[-1] if logits.ndim == 2 else logits[0, -1]
                    next_token = sample_from_logits(next_logits, config, rng=rng, generated_tokens=current_tokens)
                    generated_tokens.append(next_token)
                    current_tokens.append(next_token)

                    curr_text = self.tokenizer.decode(current_tokens)
                    delta = curr_text[len(prev_text):]
                    prev_text = curr_text
                    yield delta

                    if (
                        config.eos_token_id is not None
                        and next_token == config.eos_token_id
                        and len(generated_tokens) >= config.min_new_tokens
                    ):
                        break
        else:
            for step_idx in range(config.max_new_tokens):
                if len(current_tokens) >= max_len:
                    break

                input_array = np.array(current_tokens, dtype=int)
                logits = self.model.forward(input_array, use_cache=False)
                next_logits = logits[-1] if logits.ndim == 2 else logits[0, -1]

                next_token = sample_from_logits(next_logits, config, rng=rng, generated_tokens=current_tokens)
                generated_tokens.append(next_token)
                current_tokens.append(next_token)

                curr_text = self.tokenizer.decode(current_tokens)
                delta = curr_text[len(prev_text):]
                prev_text = curr_text
                yield delta

                if (
                    config.eos_token_id is not None
                    and next_token == config.eos_token_id
                    and len(generated_tokens) >= config.min_new_tokens
                ):
                    break
