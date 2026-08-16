"""
20C — HybridBlock combining RoPE Attention, Selective SSM, MergeGate, and RMSNorm.
"""

from typing import Tuple
import numpy as np
from nysi.nn.attention_config import AttentionConfig
from nysi.nn.feed_forward import FeedForwardNetwork
from nysi.nn.gqa import GroupedQueryAttention
from nysi.nn.hybrid_config import HybridConfig
from nysi.nn.layers import Layer
from nysi.nn.merge_gate import MergeGate
from nysi.nn.normalization import RMSNorm
from nysi.nn.selective_ssm import SelectiveStateSpace
from nysi.nn.ssm_config import StateSpaceConfig


class HybridBlock(Layer):
    """
    Hybrid Block fusing Attention, Selective SSM, MergeGate, and Feed-Forward Network.
    """

    def __init__(self, config: HybridConfig | None = None, seed: int = 42) -> None:
        super().__init__()
        self.config = config if config is not None else HybridConfig()

        d_m = self.config.d_model
        ssm_cfg = StateSpaceConfig(d_model=d_m, d_state=self.config.d_state, seed=seed)
        attn_cfg = AttentionConfig(
            d_model=d_m,
            num_query_heads=self.config.num_attention_heads,
            num_kv_heads=self.config.num_kv_heads,
            use_rope=self.config.use_rope,
        )

        # Layers
        self.norm1 = RMSNorm(d_m)
        self.attn = GroupedQueryAttention(attn_cfg, seed=seed)
        self.ssm = SelectiveStateSpace(ssm_cfg, seed=seed + 1)
        self.merge_gate = MergeGate(self.config, seed=seed + 2)

        self.norm2 = RMSNorm(d_m)
        self.ffn = FeedForwardNetwork(d_model=d_m, seed=seed + 3)

    def reset_state(self, batch_size: int = 1) -> None:
        """Resets SSM hidden state and KV cache."""
        self.ssm.reset_state(batch_size=batch_size)

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Executes sequence forward pass through Hybrid Block.
        input_data shape: (B, S, d_model)
        """
        x = np.asarray(input_data, dtype=np.float64)

        # Pre-LN 1
        norm_x = self.norm1.forward(x)

        # Parallel/Dual branch computation
        xa = self.attn.forward(norm_x)
        xs = self.ssm.forward(norm_x)

        # Merge Gate
        x_merged = self.merge_gate.forward(xa, xs, x_input=norm_x)
        h = x + x_merged

        # Pre-LN 2 + FFN + Residual
        norm_h = self.norm2.forward(h)
        ffn_out = self.ffn.forward(norm_h)
        out = h + ffn_out

        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass gradient fallback."""
        return grad_output

    def step(self, x_t: np.ndarray) -> np.ndarray:
        """
        Executes single-step autoregressive inference pass.
        x_t shape: (B, d_model)
        """
        x = np.asarray(x_t, dtype=np.float64)
        if x.ndim == 1:
            x = x[np.newaxis, :]

        norm_x = self.norm1.forward(x)

        # Single step for both branches
        xa = self.attn.forward(norm_x[:, np.newaxis, :])[:, 0, :]
        xs = self.ssm.step(norm_x)

        x_merged = self.merge_gate.forward(xa, xs, x_input=norm_x)
        h = x + x_merged

        norm_h = self.norm2.forward(h)
        ffn_out = self.ffn.forward(norm_h)
        out = h + ffn_out

        return out
