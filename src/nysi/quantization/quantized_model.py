"""
QuantizedModel wrapper converting FP32 Transformer models into INT8/INT4 Quantized models.
"""

from dataclasses import dataclass
import copy
from typing import Any
import numpy as np
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.layers import Layer
from nysi.quantization.config import QuantizationConfig
from nysi.quantization.quantized_linear import QuantizedLinear


@dataclass
class QuantizationStats:
    """Statistics comparing unquantized FP32 vs quantized model memory and numerical error."""

    fp32_memory_bytes: int
    quantized_memory_bytes: int
    compression_ratio: float
    weight_mse_error: float
    weight_max_abs_error: float


class QuantizedModel(Layer):
    """
    Quantized Transformer Language Model executing INT8 or INT4 linear operations.
    """

    def __init__(
        self,
        base_model: TransformerLanguageModel,
        config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else QuantizationConfig()
        self.base_model = copy.deepcopy(base_model)
        self.base_model.eval()

        self.vocab_size = base_model.vocab_size
        self.d_model = base_model.d_model
        self.num_heads = base_model.num_heads
        self.num_layers = base_model.num_layers
        self.d_ff = base_model.d_ff
        self.max_len = base_model.max_len
        self.causal = base_model.causal
        self.tie_embeddings = base_model.tie_embeddings

        self.quantized_layers: dict[str, QuantizedLinear] = {}
        self.stats = self._apply_quantization()

    def _apply_quantization(self) -> QuantizationStats:
        """
        Quantizes all Linear layers within TransformerStack and LanguageModelHead.
        """
        fp32_bytes = 0
        quant_bytes = 0
        mse_errors: list[float] = []
        max_errors: list[float] = []

        # Quantize TransformerStack blocks
        for block_idx, block in enumerate(self.base_model.stack.blocks):
            # Attention linear projections
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                linear_layer = getattr(block.attention, proj_name)
                w_orig = linear_layer.weights.data
                b_orig = linear_layer.bias.data if linear_layer.bias is not None else None

                q_linear = QuantizedLinear(w_orig, b_orig, mode=self.config.mode)
                key = f"stack.blocks.{block_idx}.attention.{proj_name}"
                self.quantized_layers[key] = q_linear

                # Replace layer in block
                setattr(block.attention, proj_name, q_linear)

                # Track stats
                fp32_bytes += q_linear.fp32_memory_bytes()
                quant_bytes += q_linear.memory_bytes()
                w_hat = q_linear.dequantize_weight()
                mse_errors.append(float(np.mean((w_orig - w_hat) ** 2)))
                max_errors.append(float(np.max(np.abs(w_orig - w_hat))))

            # FeedForward linear projections
            for ffn_name in ("linear1", "linear2"):
                linear_layer = getattr(block.ffn, ffn_name)
                w_orig = linear_layer.weights.data
                b_orig = linear_layer.bias.data if linear_layer.bias is not None else None

                q_linear = QuantizedLinear(w_orig, b_orig, mode=self.config.mode)
                key = f"stack.blocks.{block_idx}.ffn.{ffn_name}"
                self.quantized_layers[key] = q_linear

                # Replace layer in block
                setattr(block.ffn, ffn_name, q_linear)

                # Track stats
                fp32_bytes += q_linear.fp32_memory_bytes()
                quant_bytes += q_linear.memory_bytes()
                w_hat = q_linear.dequantize_weight()
                mse_errors.append(float(np.mean((w_orig - w_hat) ** 2)))
                max_errors.append(float(np.max(np.abs(w_orig - w_hat))))

        # Quantize LM Head if enabled
        if self.config.quantize_lm_head and not self.tie_embeddings:
            linear_layer = self.base_model.lm_head.proj
            w_orig = linear_layer.weights.data
            b_orig = linear_layer.bias.data if linear_layer.bias is not None else None

            q_linear = QuantizedLinear(w_orig, b_orig, mode=self.config.mode)
            self.quantized_layers["lm_head.proj"] = q_linear
            self.base_model.lm_head.proj = q_linear

            fp32_bytes += q_linear.fp32_memory_bytes()
            quant_bytes += q_linear.memory_bytes()
            w_hat = q_linear.dequantize_weight()
            mse_errors.append(float(np.mean((w_orig - w_hat) ** 2)))
            max_errors.append(float(np.max(np.abs(w_orig - w_hat))))

        comp_ratio = fp32_bytes / max(quant_bytes, 1)
        mean_mse = float(np.mean(mse_errors)) if mse_errors else 0.0
        max_abs = float(np.max(max_errors)) if max_errors else 0.0

        return QuantizationStats(
            fp32_memory_bytes=fp32_bytes,
            quantized_memory_bytes=quant_bytes,
            compression_ratio=comp_ratio,
            weight_mse_error=mean_mse,
            weight_max_abs_error=max_abs,
        )

    def forward(
        self,
        input_data: np.ndarray,
        kv_cache: Any = None,
        use_cache: bool = False,
        start_pos: int = 0,
    ) -> np.ndarray:
        """
        Delegates forward pass execution to base_model with quantized linear sub-layers.
        """
        return self.base_model.forward(
            input_data=input_data,
            kv_cache=kv_cache,
            use_cache=use_cache,
            start_pos=start_pos,
        )

    def backward(self, grad_output: Any) -> Any:
        """QuantizedModel is for inference only."""
        raise NotImplementedError("QuantizedModel layers are intended for inference only.")

    def parameter_count(self) -> int:
        """Returns parameter count of base model."""
        return self.base_model.parameter_count()


def quantize_model(
    model: TransformerLanguageModel,
    config: QuantizationConfig | None = None,
) -> QuantizedModel:
    """Factory function converting Transformer model into QuantizedModel."""
    return QuantizedModel(base_model=model, config=config)
