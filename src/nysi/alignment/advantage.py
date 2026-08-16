"""
17O — Generalized Advantage Estimation (GAE) for PPO research subsystem.
"""

from typing import Tuple
import numpy as np


class GAE:
    """
    Generalized Advantage Estimation (Schulman et al., 2015):
        delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
        A_t = sum_{l=0}^inf (gamma * lambda)^l * delta_{t+l}
    """

    @classmethod
    def compute_advantages(
        cls,
        rewards: np.ndarray,
        values: np.ndarray,
        gamma: float = 0.99,
        lam: float = 0.95,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes GAE returns and advantages.
        rewards shape: (T,)
        values shape: (T + 1,)
        """
        r = np.asarray(rewards, dtype=np.float64)
        v = np.asarray(values, dtype=np.float64)

        T = len(r)
        advantages = np.zeros(T, dtype=np.float64)
        last_gae_lam = 0.0

        for t in reversed(range(T)):
            next_val = v[t + 1] if t + 1 < len(v) else 0.0
            delta = r[t] + gamma * next_val - v[t]
            advantages[t] = last_gae_lam = delta + gamma * lam * last_gae_lam

        returns = advantages + v[:T]
        return returns, advantages

    @classmethod
    def normalize(cls, advantages: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        """Normalizes advantages to zero mean and unit variance."""
        adv = np.asarray(advantages, dtype=np.float64)
        return (adv - np.mean(adv)) / (np.std(adv) + eps)
