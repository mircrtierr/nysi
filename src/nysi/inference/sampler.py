"""
Sampler class wrapping modular sampling functions.
"""

from typing import Sequence
import numpy as np
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.sampling import (
    apply_repetition_penalty as _apply_repetition_penalty,
    greedy_sample as _greedy_sample,
    sample_from_logits as _sample_from_logits,
    temperature_scale as _temperature_scale,
    top_k_filter as _top_k_filter,
    top_p_filter as _top_p_filter,
)


class Sampler:
    """
    Next-token Sampler implementing:
        - Greedy decoding (argmax)
        - Temperature scaling (z / T)
        - Top-K filtering
        - Top-P / Nucleus filtering
        - Repetition penalty
        - Deterministic seed reproducibility
    """

    def __init__(self, config: GenerationConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)

    def apply_repetition_penalty(
        self,
        logits: np.ndarray,
        generated_token_ids: Sequence[int] | None,
    ) -> np.ndarray:
        return _apply_repetition_penalty(logits, generated_token_ids, self.config.repetition_penalty)

    def apply_temperature(self, logits: np.ndarray, temperature: float) -> np.ndarray:
        return _temperature_scale(logits, temperature)

    def apply_top_k(self, logits: np.ndarray, top_k: int) -> np.ndarray:
        return _top_k_filter(logits, top_k)

    def apply_top_p(self, logits: np.ndarray, top_p: float) -> np.ndarray:
        return _top_p_filter(logits, top_p)

    def sample(
        self,
        logits: np.ndarray,
        generated_token_ids: Sequence[int] | None = None,
    ) -> int:
        return _sample_from_logits(logits, self.config, rng=self.rng, generated_tokens=generated_token_ids)
