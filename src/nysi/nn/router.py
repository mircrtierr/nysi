"""
17C & 17E — Top-K Router with Load Balancing Loss for Sparse MoE.
"""

from dataclasses import dataclass
from typing import Tuple
import numpy as np
from nysi.nn.layers import Layer, Linear
from nysi.nn.moe_config import MoEConfig
from nysi.nn.tensor import Tensor


@dataclass
class RoutingOutput:
    indices: np.ndarray  # Shape: (B, S, top_k)
    weights: np.ndarray  # Shape: (B, S, top_k)
    probabilities: np.ndarray  # Shape: (B, S, num_experts)
    auxiliary_loss: float
    expert_utilization: np.ndarray  # Shape: (num_experts,)
    routing_entropy: float


class TopKRouter(Layer):
    """
    Top-K Router for Sparse Mixture-of-Experts:
        1. Router Logits: Z = X @ W_router
        2. Probabilities: P = Softmax(Z)
        3. Top-K Selection: Indices & Weights
        4. Auxiliary Loss: L_aux = E * sum(f_i * P_i)
    """

    def __init__(self, config: MoEConfig, seed: int | None = None) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.normalize = config.normalize_router_weights

        self.gate = Linear(self.d_model, self.num_experts, seed=seed)
        self.last_input: np.ndarray | None = None
        self.last_routing: RoutingOutput | None = None

    def parameter_count(self) -> int:
        """Returns router parameter count."""
        return sum(p.data.size for p in self.parameters())

    def forward(self, input_data: np.ndarray) -> RoutingOutput:
        """
        Routes tokens to top-K experts.
        Input X shape: (B, S, d_model) or (S, d_model)
        """
        x = np.asarray(input_data, dtype=np.float64)
        self.last_input = x
        was_2d = (x.ndim == 2)
        if was_2d:
            x = x[np.newaxis, :, :]

        B, S, _ = x.shape

        # Router logits
        logits = self.gate.forward(x)  # (B, S, num_experts)

        # Softmax probabilities
        logits_shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exp_logits = np.exp(logits_shifted)
        probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)  # (B, S, E)

        # Select Top-K experts per token
        # Get top_k indices along last axis
        top_k_indices = np.argsort(probs, axis=-1)[:, :, -self.top_k:][:, :, ::-1]  # (B, S, K)
        top_k_weights = np.take_along_axis(probs, top_k_indices, axis=-1)  # (B, S, K)

        if self.normalize:
            weight_sum = np.sum(top_k_weights, axis=-1, keepdims=True)
            top_k_weights = top_k_weights / np.maximum(weight_sum, 1e-12)

        # Calculate Auxiliary Load Balancing Loss
        # f_i = fraction of tokens routed to expert i
        # P_i = average router probability assigned to expert i
        total_tokens = B * S
        expert_counts = np.zeros(self.num_experts, dtype=np.float64)
        for idx in top_k_indices.ravel():
            expert_counts[idx] += 1.0

        f_i = expert_counts / float(total_tokens * self.top_k)
        P_i = np.mean(probs.reshape(-1, self.num_experts), axis=0)

        aux_loss = float(self.num_experts * np.sum(f_i * P_i))

        # Routing Entropy: H = -sum(P log P)
        eps = 1e-12
        entropy = float(-np.mean(np.sum(probs * np.log(probs + eps), axis=-1)))

        routing_res = RoutingOutput(
            indices=top_k_indices[0] if was_2d else top_k_indices,
            weights=top_k_weights[0] if was_2d else top_k_weights,
            probabilities=probs[0] if was_2d else probs,
            auxiliary_loss=aux_loss,
            expert_utilization=f_i,
            routing_entropy=entropy,
        )
        self.last_routing = routing_res
        return routing_res

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass for router projection."""
        if self.last_input is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")
        return self.gate.backward(self.last_input)

    def parameters(self) -> list[Tensor]:
        return self.gate.parameters()
