"""
17N — Proximal Policy Optimization (PPO) Clipped Surrogate Objective.
"""

from dataclasses import asdict, dataclass
import json
from typing import Tuple
import numpy as np


@dataclass
class PPOConfig:
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    entropy_coef: float = 0.01
    lr: float = 1e-4

    def to_dict(self) -> dict:
        return asdict(self)


class PPOTrainer:
    """
    Proximal Policy Optimization (PPO; Schulman et al., 2017) Clipped Surrogate Objective:
        L_CLIP(theta) = E [ min(r_t(theta) * A_t, clip(r_t(theta), 1-eps, 1+eps) * A_t) ]
    """

    def __init__(self, config: PPOConfig | None = None) -> None:
        self.config = config if config is not None else PPOConfig()

    def compute_policy_loss(
        self,
        old_logps: np.ndarray,
        new_logps: np.ndarray,
        advantages: np.ndarray,
    ) -> tuple[float, float, float]:
        """
        Computes PPO clipped policy loss, clip fraction, and approximate KL divergence.
        """
        old_log = np.asarray(old_logps, dtype=np.float64)
        new_log = np.asarray(new_logps, dtype=np.float64)
        adv = np.asarray(advantages, dtype=np.float64)

        # Probability ratio r_t(theta) = exp(new_log - old_log)
        ratios = np.exp(new_log - old_log)

        surr1 = ratios * adv
        surr2 = np.clip(ratios, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps) * adv

        policy_loss = -float(np.mean(np.minimum(surr1, surr2)))

        # Clip fraction metric
        clipped = np.abs(ratios - 1.0) > self.config.clip_eps
        clip_frac = float(np.mean(clipped))

        # Approx KL divergence = E [ old_log - new_log ]
        approx_kl = float(np.mean(old_log - new_log))

        return policy_loss, clip_frac, approx_kl
