"""
18A — MoE Training Losses, Z-Loss, and Routing Metric Functions from first principles.
"""

from typing import Tuple
import numpy as np


def load_balance_loss(
    expert_frequencies: np.ndarray,
    router_probabilities: np.ndarray,
    num_experts: int,
) -> float:
    """
    Computes auxiliary expert load balancing loss:
        L_aux = E * sum_{i=1}^E (f_i * P_i)
    """
    f = np.asarray(expert_frequencies, dtype=np.float64)
    P = np.asarray(router_probabilities, dtype=np.float64)
    return float(num_experts * np.sum(f * P))


def router_z_loss(router_logits: np.ndarray, eps: float = 1e-12) -> float:
    """
    Computes Router Z-Loss for logit magnitude regularization:
        L_z = (1 / N) * sum( (log sum exp(z_i))^2 )
    """
    z = np.asarray(router_logits, dtype=np.float64)
    # LogSumExp
    z_max = np.max(z, axis=-1, keepdims=True)
    lse = z_max + np.log(np.sum(np.exp(z - z_max), axis=-1, keepdims=True) + eps)
    return float(np.mean(lse ** 2))


def expert_utilization(indices: np.ndarray, num_experts: int) -> np.ndarray:
    """Calculates fraction of tokens assigned to each expert."""
    idx_flat = np.asarray(indices).ravel()
    total = max(1, len(idx_flat))
    counts = np.zeros(num_experts, dtype=np.float64)
    for idx in idx_flat:
        if 0 <= idx < num_experts:
            counts[idx] += 1.0
    return counts / float(total)


def routing_entropy(probs: np.ndarray, eps: float = 1e-12) -> float:
    """Calculates mean routing entropy H = -sum(P log P)."""
    p = np.asarray(probs, dtype=np.float64)
    p_safe = np.maximum(p, eps)
    entropy_per_tok = -np.sum(p_safe * np.log(p_safe), axis=-1)
    return float(np.mean(entropy_per_tok))


def token_drop_rate(total_tokens: int, dropped_tokens: int) -> float:
    """Calculates fraction of dropped tokens due to capacity overflow."""
    if total_tokens <= 0:
        return 0.0
    return float(dropped_tokens) / float(total_tokens)


def capacity_overflow_rate(expert_counts: np.ndarray, capacity: int) -> float:
    """Calculates fraction of experts exceeding token capacity limit."""
    counts = np.asarray(expert_counts, dtype=int)
    overflows = np.sum(counts > capacity)
    return float(overflows) / float(max(1, len(counts)))
