"""
19L — Quantized Mixture-of-Experts (QuantizedMoE & QuantizedExpert) Layer.
"""

from typing import List, Tuple
import numpy as np
from nysi.nn.expert import Expert
from nysi.nn.expert_quantization import QuantizedTensor, SymmetricQuantizer
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.nn.router import TopKRouter


class QuantizedExpert:
    """
    Expert FFN storing compact INT8 / INT4 quantized weight matrices.
    Dequantizes weights on-the-fly during active token execution.
    """

    def __init__(self, dense_expert: Expert, bit_width: int = 8) -> None:
        self.bit_width = bit_width
        params = dense_expert.parameters()
        w1_data = params[0].data
        b1_data = params[1].data
        w2_data = params[2].data
        b2_data = params[3].data

        self.qw1 = SymmetricQuantizer.quantize(w1_data, bit_width=bit_width)
        self.qw2 = SymmetricQuantizer.quantize(w2_data, bit_width=bit_width)
        self.b1 = b1_data.copy()
        self.b2 = b2_data.copy()

    def memory_bytes(self) -> int:
        """Calculates memory bytes stored for quantized expert weights."""
        return self.qw1.memory_bytes() + self.qw2.memory_bytes() + self.b1.nbytes + self.b2.nbytes

    @classmethod
    def gelu(cls, x: np.ndarray) -> np.ndarray:
        """GELU activation function approximation."""
        return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Dequantizes weights on-the-fly and executes FFN forward pass."""
        w1 = SymmetricQuantizer.dequantize(self.qw1)
        w2 = SymmetricQuantizer.dequantize(self.qw2)

        hidden = self.gelu(x @ w1 + self.b1)
        out = hidden @ w2 + self.b2
        return out


class QuantizedMoE:
    """
    Quantized Sparse Mixture-of-Experts Layer storing compact INT8 / INT4 experts.
    """

    def __init__(self, moe_layer: SparseMoELayer, bit_width: int = 8) -> None:
        self.config = moe_layer.config
        self.router = moe_layer.router
        self.bit_width = bit_width
        self.experts = [QuantizedExpert(exp, bit_width=bit_width) for exp in moe_layer.experts]

    def memory_bytes(self) -> int:
        """Calculates total parameter storage bytes for quantized MoE layer."""
        router_bytes = sum(p.data.nbytes for p in self.router.parameters())
        exp_bytes = sum(exp.memory_bytes() for exp in self.experts)
        return router_bytes + exp_bytes

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Routes tokens and executes quantized expert projections.
        x shape: (B, S, d_model)
        """
        routing = self.router.forward(x)
        B, S, D = x.shape
        flat_x = x.reshape(-1, D)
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
                    tok_out += weight * self.experts[exp_idx].forward(u_tok)

            out_flat[tok_idx] = tok_out[0]

        return out_flat.reshape(B, S, D)
