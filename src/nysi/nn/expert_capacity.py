"""
18B — Expert Capacity Manager & Token Dropping accounting.
"""

from dataclasses import dataclass
import math
from typing import List, Tuple
import numpy as np


@dataclass
class CapacityStats:
    total_tokens: int
    capacity_per_expert: int
    assigned_tokens: int
    dropped_tokens: int
    overflow_experts_count: int


class ExpertCapacityManager:
    """
    Enforces per-expert token capacity limits and token dropping.
    """

    def __init__(
        self,
        num_experts: int,
        top_k: int = 2,
        capacity_factor: float = 1.25,
        min_capacity: int = 4,
        max_capacity: int | None = None,
    ) -> None:
        self.num_experts = num_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor
        self.min_capacity = min_capacity
        self.max_capacity = max_capacity

    def calculate_capacity(self, seq_len: int) -> int:
        """Calculates token capacity limit per expert."""
        cap = int(math.ceil(self.capacity_factor * (seq_len * self.top_k / float(self.num_experts))))
        cap = max(self.min_capacity, cap)
        if self.max_capacity is not None:
            cap = min(self.max_capacity, cap)
        return cap

    def enforce_capacity(
        self,
        indices: np.ndarray,
        weights: np.ndarray,
        seq_len: int,
    ) -> tuple[np.ndarray, np.ndarray, CapacityStats]:
        """
        Enforces expert capacity limits by dropping overflow tokens deterministically.
        indices shape: (B, S, K) or (S, K)
        weights shape: (B, S, K) or (S, K)
        """
        ind = np.asarray(indices, dtype=int).copy()
        w = np.asarray(weights, dtype=np.float64).copy()

        cap = self.calculate_capacity(seq_len)
        expert_counts = np.zeros(self.num_experts, dtype=int)

        total_tokens = ind.size
        assigned_tokens = 0
        dropped_tokens = 0

        flat_ind = ind.ravel()
        flat_w = w.ravel()

        for idx in range(len(flat_ind)):
            exp_id = flat_ind[idx]
            if expert_counts[exp_id] < cap:
                expert_counts[exp_id] += 1
                assigned_tokens += 1
            else:
                # Capacity exceeded: drop token by setting weight to 0
                flat_w[idx] = 0.0
                dropped_tokens += 1

        overflow_experts = int(np.sum(expert_counts >= cap))

        stats = CapacityStats(
            total_tokens=total_tokens,
            capacity_per_expert=cap,
            assigned_tokens=assigned_tokens,
            dropped_tokens=dropped_tokens,
            overflow_experts_count=overflow_experts,
        )

        return ind, w.reshape(weights.shape), stats
