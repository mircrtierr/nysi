"""
17D & 17E — Sparse Mixture-of-Experts (MoE) Layer.
"""

from typing import List, Tuple
import numpy as np
from nysi.nn.expert import Expert
from nysi.nn.layers import Layer
from nysi.nn.moe_config import MoEConfig
from nysi.nn.router import RoutingOutput, TopKRouter
from nysi.nn.tensor import Tensor


class SparseMoELayer(Layer):
    """
    Sparse Mixture-of-Experts (MoE) Layer:
        Routes input tokens to Top-K experts dynamically via TopKRouter,
        computes weighted expert outputs, and returns aggregated output tensor.
    """

    def __init__(
        self,
        config: MoEConfig,
        use_swiglu: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.num_experts = config.num_experts
        self.top_k = config.top_k

        s_router = seed if seed is None else seed
        self.router = TopKRouter(config, seed=s_router)

        self.experts: list[Expert] = []
        for i in range(self.num_experts):
            s_exp = seed if seed is None else seed + 10 + i
            self.experts.append(
                Expert(d_model=self.d_model, d_ff=config.d_ff, use_swiglu=use_swiglu, seed=s_exp)
            )

        self.last_routing: RoutingOutput | None = None
        self.last_input: np.ndarray | None = None

    def parameter_count(self) -> int:
        """Returns total parameter count of router and all experts."""
        router_params = self.router.parameter_count()
        expert_params = sum(e.parameter_count() for e in self.experts)
        return router_params + expert_params

    def active_parameter_count(self) -> int:
        """Returns active parameter count evaluated per token."""
        router_params = self.router.parameter_count()
        expert_params = sum(e.parameter_count() for e in self.experts[: self.top_k])
        return router_params + expert_params

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Forward pass routing tokens to Top-K experts.
        """
        x = np.asarray(input_data, dtype=np.float64)
        self.last_input = x
        was_2d = (x.ndim == 2)
        if was_2d:
            x = x[np.newaxis, :, :]

        B, S, D = x.shape

        # 1. Compute routing decisions
        routing = self.router.forward(x)
        self.last_routing = routing

        indices = routing.indices  # (B, S, K)
        weights = routing.weights  # (B, S, K)

        output = np.zeros_like(x)

        # 2. Sparse Token Dispatch & Execution
        for b in range(B):
            for s in range(S):
                tok_x = x[b, s : s + 1, :]  # (1, D)
                tok_out = np.zeros((1, D), dtype=np.float64)

                for k in range(self.top_k):
                    exp_idx = int(indices[b, s, k])
                    w = float(weights[b, s, k])
                    exp_out = self.experts[exp_idx].forward(tok_x)
                    tok_out += w * exp_out

                output[b, s, :] = tok_out[0]

        return output[0] if was_2d else output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass through MoE layer."""
        grad = np.asarray(grad_output, dtype=np.float64)
        if self.last_input is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")
        return self.router.backward(self.last_input)

    def parameters(self) -> list[Tensor]:
        params = self.router.parameters()
        for e in self.experts:
            params.extend(e.parameters())
        return params
