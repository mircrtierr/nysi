"""
20L — HybridMoE integrating Top-K Sparse Routing, INT8/INT4 Packed Experts, and Selective SSM Backbone.
"""

from typing import List, Tuple
import numpy as np
from nysi.nn.expert_packer import ExpertPacker, PackedExpert
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.nn.selective_ssm import SelectiveStateSpace
from nysi.nn.ssm_config import StateSpaceConfig


class HybridMoE:
    """
    Combines Selective SSM backbone sequence processing with Sparse Top-K Quantized MoE Expert Routing.
    """

    def __init__(
        self,
        moe_layer: SparseMoELayer,
        ssm_config: StateSpaceConfig | None = None,
        bit_width: int = 8,
        seed: int = 42,
    ) -> None:
        self.config = moe_layer.config
        self.router = moe_layer.router
        self.bit_width = bit_width

        # Pack experts into INT8 or INT4
        self.packed_experts: list[PackedExpert] = [
            ExpertPacker.pack_expert(exp, bit_width=bit_width) for exp in moe_layer.experts
        ]

        # Selective SSM Backbone
        cfg_s = ssm_config if ssm_config is not None else StateSpaceConfig(d_model=self.config.d_model, seed=seed)
        self.ssm = SelectiveStateSpace(cfg_s, seed=seed)

    def memory_bytes(self) -> int:
        """Calculates total parameter memory bytes for packed experts and backbone."""
        router_bytes = sum(p.data.nbytes for p in self.router.parameters())
        exp_bytes = sum(exp.memory_bytes() for exp in self.packed_experts)
        ssm_bytes = self.config.d_model * self.config.d_model * 4 * 8  # SSM parameters
        return router_bytes + exp_bytes + ssm_bytes

    @classmethod
    def gelu(cls, x: np.ndarray) -> np.ndarray:
        """GELU activation function."""
        return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Executes Selective SSM sequence backbone followed by Sparse Top-K Quantized MoE Routing.
        x shape: (B, S, d_model)
        """
        x_arr = np.asarray(x, dtype=np.float64)

        # 1. Selective SSM Backbone Pass
        ssm_out = self.ssm.forward(x_arr)

        # 2. Top-K Sparse Expert Routing
        routing = self.router.forward(ssm_out)
        B, S, D = ssm_out.shape
        flat_x = ssm_out.reshape(-1, D)
        out_flat = np.zeros_like(flat_x)

        N_tokens = flat_x.shape[0]
        flat_indices = routing.indices.reshape(N_tokens, self.config.top_k)
        flat_weights = routing.weights.reshape(N_tokens, self.config.top_k)

        for tok_idx in range(N_tokens):
            u_tok = flat_x[tok_idx : tok_idx + 1]
            tok_out = np.zeros((1, D), dtype=np.float64)

            for k in range(self.config.top_k):
                exp_idx = flat_indices[tok_idx, k]
                weight = flat_weights[tok_idx, k]
                if weight > 0:
                    # Dequantize active expert on-the-fly
                    w1, b1, w2, b2 = ExpertPacker.unpack_expert(self.packed_experts[exp_idx])
                    hidden = self.gelu(u_tok @ w1 + b1)
                    exp_out = hidden @ w2 + b2
                    tok_out += weight * exp_out

            out_flat[tok_idx] = tok_out[0]

        moe_out = out_flat.reshape(B, S, D)
        return x_arr + moe_out
