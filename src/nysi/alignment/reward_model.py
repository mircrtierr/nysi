"""
17K — Reward Model producing scalar reward scores for response alignment.
"""

from typing import Tuple
import numpy as np
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.layers import Layer, Linear
from nysi.nn.tensor import Tensor


class RewardModel(Layer):
    """
    Scalar Reward Model mapping Transformer sequence representations to scalar scores r(x, y).
    """

    def __init__(self, model: TransformerLanguageModel, seed: int | None = None) -> None:
        super().__init__()
        self.model = model
        self.d_model = model.d_model
        self.score_head = Linear(self.d_model, 1, seed=seed)

    def parameter_count(self) -> int:
        """Returns parameter count of score head and backbone model."""
        return sum(p.data.size for p in self.parameters())

    def forward(self, input_ids: np.ndarray) -> np.ndarray:
        """
        Computes scalar reward for sequence token IDs.
        Input shape: (B, N) -> Output shape: (B,)
        """
        token_ids = np.asarray(input_ids, dtype=int)
        was_1d = (token_ids.ndim == 1)
        if was_1d:
            token_ids = token_ids[np.newaxis, :]

        # 1. Forward pass through Transformer stack (without LM head)
        e = self.model.embedding.forward(token_ids)
        p = self.model.positional.forward(e)
        h = self.model.stack.forward(p)  # (B, N, d_model)

        # 2. Extract final token representation (sequence pooling)
        h_last = h[:, -1, :]  # (B, d_model)

        # 3. Project to scalar reward score
        score = self.score_head.forward(h_last)  # (B, 1)
        rewards = score.ravel()

        return rewards[0] if was_1d else rewards

    def forward_pair(
        self,
        chosen_ids: np.ndarray,
        rejected_ids: np.ndarray,
    ) -> tuple[float, float, float]:
        """
        Computes chosen reward, rejected reward, and reward margin r_chosen - r_rejected.
        """
        r_chosen = float(self.forward(chosen_ids))
        r_rejected = float(self.forward(rejected_ids))
        margin = r_chosen - r_rejected
        return r_chosen, r_rejected, margin

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass through score head."""
        return self.score_head.backward(grad_output)

    def parameters(self) -> list[Tensor]:
        return self.model.parameters() + self.score_head.parameters()
