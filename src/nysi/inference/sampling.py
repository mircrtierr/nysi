"""
Modular Sampling Functions implementing greedy decoding, temperature scaling, top-k filtering,
top-p / nucleus sampling, repetition penalty, and deterministic sampling.
"""

from typing import Sequence
import numpy as np
from nysi.inference.generation_config import GenerationConfig


def greedy_sample(logits: np.ndarray) -> int:
    """Returns token ID with maximum logit value (argmax)."""
    arr = np.asarray(logits, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("Cannot sample from empty logit array.")
    return int(np.argmax(arr))


def temperature_scale(logits: np.ndarray, temperature: float) -> np.ndarray:
    """
    Scales logits by temperature factor T > 0.
    Higher T -> flatter distribution, lower T -> sharper distribution.
    """
    arr = np.asarray(logits, dtype=np.float64).copy()
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if temperature == 1.0:
        return arr
    return arr / temperature


def top_k_filter(logits: np.ndarray, k: int) -> np.ndarray:
    """
    Masks out tokens outside the top-K highest logit values by setting them to -1e9.
    """
    arr = np.asarray(logits, dtype=np.float64).copy()
    vocab_size = arr.size
    if k <= 0 or k >= vocab_size:
        return arr

    # Find k-th largest logit value
    kth_val = np.sort(arr)[-k]
    arr[arr < kth_val] = -1e9
    return arr


def top_p_filter(logits: np.ndarray, p: float) -> np.ndarray:
    """
    Masks out low-probability tokens outside the smallest cumulative probability set >= p.
    Nucleus sampling preserving minimum required probability mass mass >= p.
    """
    arr = np.asarray(logits, dtype=np.float64).copy()
    if p >= 1.0:
        return arr

    sorted_indices = np.argsort(arr)[::-1]
    sorted_logits = arr[sorted_indices]

    # Numerically stable softmax
    max_logit = np.max(sorted_logits)
    probs = np.exp(sorted_logits - max_logit)
    probs_sum = np.sum(probs)

    if probs_sum <= 0 or np.isnan(probs_sum):
        return arr

    probs /= probs_sum

    cum_probs = np.cumsum(probs)
    sorted_indices_to_remove = cum_probs > p

    # Ensure at least the top 1 token is preserved
    sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].copy()
    sorted_indices_to_remove[0] = False

    indices_to_remove = sorted_indices[sorted_indices_to_remove]
    arr[indices_to_remove] = -1e9
    return arr


def apply_repetition_penalty(
    logits: np.ndarray,
    generated_tokens: Sequence[int] | None,
    penalty: float,
) -> np.ndarray:
    """
    Applies multiplicative repetition penalty to previously generated token logits.
        if logit > 0: logit /= penalty
        if logit < 0: logit *= penalty
    """
    arr = np.asarray(logits, dtype=np.float64).copy()
    if not generated_tokens or penalty <= 1.0:
        return arr

    unique_tokens = set(generated_tokens)
    vocab_size = arr.size

    for token_id in unique_tokens:
        if 0 <= token_id < vocab_size:
            val = arr[token_id]
            if val > 0:
                arr[token_id] = val / penalty
            else:
                arr[token_id] = val * penalty

    return arr


def sample_from_logits(
    logits: np.ndarray,
    config: GenerationConfig,
    rng: np.random.Generator | None = None,
    generated_tokens: Sequence[int] | None = None,
) -> int:
    """
    Executes full sampling pipeline on next-token logit vector and returns selected token ID.
    Pipeline order:
        1. Repetition Penalty
        2. Greedy check (if not do_sample, temp == 0, or top_k == 1)
        3. Temperature Scaling
        4. Top-K Filtering
        5. Top-P / Nucleus Filtering
        6. Softmax Probabilities
        7. Random Choice Sampling
    """
    arr = np.asarray(logits, dtype=np.float64).ravel().copy()

    # 1. Apply repetition penalty
    arr = apply_repetition_penalty(arr, generated_tokens, config.repetition_penalty)

    # 2. Check for greedy decoding or top_k=1
    if (
        not config.do_sample
        or config.temperature == 0.0
        or config.top_k == 1
    ):
        return greedy_sample(arr)

    # 3. Apply temperature scaling
    arr = temperature_scale(arr, config.temperature)

    # 4. Apply Top-K filtering
    arr = top_k_filter(arr, config.top_k)

    # 5. Apply Top-P / Nucleus filtering
    arr = top_p_filter(arr, config.top_p)

    # 6. Compute softmax probabilities
    max_val = np.max(arr)
    probs = np.exp(arr - max_val)
    probs_sum = np.sum(probs)

    if probs_sum <= 0 or np.isnan(probs_sum):
        return greedy_sample(arr)

    probs /= probs_sum

    # 7. Sample token ID from probability distribution
    if rng is None:
        rng = np.random.default_rng(config.seed)

    token_id = int(rng.choice(len(probs), p=probs))
    return token_id
